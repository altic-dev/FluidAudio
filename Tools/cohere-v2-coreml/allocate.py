"""Per-tensor 4-bit allocation scan: starts from the 2B encoder fully at 4-bit k-means per 16 rows (subsampler, block 0
and depthwise convolutions kept at 8-bit/fp16) and measures the KL(p_fp32 || p_quant) and top-1 flip reduction of
promoting one op role at a time across blocks 1..47 to 6 and 8 bits, then promoting individual tensors for selected
roles.

allocate.py --model 2b --clips quick1000.jsonl --ref 2b/quick-ref/summary.jsonl --out <file.jsonl>
    [--per-set 25] [--max-seconds 20] [--batch 12] [--device mps] [--roles ...] [--per-tensor-roles ...]
"""
import argparse
import json
import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import reference  # noqa: E402
import sensitivity  # noqa: E402

ROLES = {
    "ff1_gate": "feed_forward1.gate_proj",
    "ff1_up": "feed_forward1.up_proj",
    "ff1_down": "feed_forward1.down_proj",
    "ff2_gate": "feed_forward2.gate_proj",
    "ff2_up": "feed_forward2.up_proj",
    "ff2_down": "feed_forward2.down_proj",
    "q": "self_attn.q_proj",
    "k": "self_attn.k_proj",
    "v": "self_attn.v_proj",
    "o": "self_attn.o_proj",
    "pw1": "conv.pointwise_conv1",
    "pw2": "conv.pointwise_conv2",
}

ROLE_TO_MIL = {
    "ff1_gate": "ff1_gate_weight",
    "ff1_up": "ff1_up_weight",
    "ff1_down": "ff1_down_weight",
    "ff2_gate": "ff2_gate_weight",
    "ff2_up": "ff2_up_weight",
    "ff2_down": "ff2_down_weight",
    "q": "q_weight",
    "k": "k_weight",
    "v": "v_weight",
    "o": "o_weight",
    "pw1": "pw1_weight",
    "pw2": "pw2_weight",
}


def encoder_role_names(model, roles, start_block=1):
    count = len(model.model.encoder.layers)
    return {role: [f"model.encoder.layers.{i}.{ROLES[role]}" for i in range(start_block, count)] for role in roles}


def keep8_names(model):
    names = []
    for name, mod in model.model.encoder.subsampler.named_modules():
        if sensitivity.compressible(mod):
            names.append(f"model.encoder.subsampler.{name}")
    for name, mod in model.model.encoder.layers[0].named_modules():
        if sensitivity.compressible(mod):
            names.append(f"model.encoder.layers.0.{name}")
    return names


@torch.inference_mode()
def capture_fp32_logprobs(model, prepared):
    ref_logps = []
    tokens = 0
    for p in prepared:
        logits = model(input_features=p["input_features"], attention_mask=p["attention_mask"],
                       decoder_input_ids=p["decoder_input_ids"]).logits.float()
        logp = torch.log_softmax(logits, dim=-1)
        batch_steps = []
        for i, (length, prompt) in enumerate(zip(p["lengths"], p["prompts"])):
            batch_steps.append(logp[i, prompt - 1:length - 1].half().cpu())
            tokens += length - prompt
        ref_logps.append(batch_steps)
    return ref_logps, tokens


@torch.inference_mode()
def eval_kl(model, prepared, ref_logps):
    kl_sum, nll_sum, flips, tokens = 0.0, 0.0, 0, 0
    for p, batch_ref in zip(prepared, ref_logps):
        logits = model(input_features=p["input_features"], attention_mask=p["attention_mask"],
                       decoder_input_ids=p["decoder_input_ids"]).logits.float()
        logp = torch.log_softmax(logits, dim=-1)
        for i, (length, prompt) in enumerate(zip(p["lengths"], p["prompts"])):
            target = p["decoder_input_ids"][i, prompt:length]
            step = logp[i, prompt - 1:length - 1]
            ref_lp = batch_ref[i].to(step.device, dtype=torch.float32)
            kl_sum += (ref_lp.exp() * (ref_lp - step)).sum().item()
            nll_sum += -step.gather(1, target[:, None]).sum().item()
            flips += (step.argmax(dim=1) != target).sum().item()
            tokens += len(target)
    return {"kl": round(kl_sum, 4), "kl_per_tok": round(kl_sum / max(tokens, 1), 6),
            "nll": round(nll_sum, 3), "flips": flips, "tokens": tokens}


def quantize_cache(model, names, bits_list, device):
    quantized = {b: {} for b in bits_list}
    for n in names:
        w = model.get_submodule(n).weight.data.to(device)
        for b in bits_list:
            quantized[b][n] = sensitivity.kmeans_table(w, b).cpu()
    return quantized




def extra_bytes(numel, from_bits, to_bits):
    return numel * (to_bits - from_bits) / 8.0


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="2b")
    parser.add_argument("--clips", required=True)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--per-set", type=int, default=25)
    parser.add_argument("--max-seconds", type=float, default=20.0)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--roles", nargs="+", default=list(ROLES.keys()))
    parser.add_argument("--per-tensor-roles", nargs="*", default=[])
    parser.add_argument("--per-tensor-top", type=int, default=0)
    parser.add_argument("--per-tensor-bits", type=int, nargs="+", default=[6, 8])
    parser.add_argument("--exclude-sets", nargs="*", default=["quick-earnings22_cleaned_aa_chunked"])
    parser.add_argument("--skip-role-scan", action="store_true")
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def select_clips(args):
    ref = {}
    for line in open(args.ref):
        r = json.loads(line)
        if not r.get("capped"):
            ref[r["id"]] = r
    clips, per_set = [], {}
    exclude = set(args.exclude_sets)
    for line in open(args.clips):
        c = json.loads(line)
        if c["set"] in exclude or c["id"] not in ref:
            continue
        if (c["end_sample"] - c["start_sample"]) / 16000 > args.max_seconds:
            continue
        if per_set.get(c["set"], 0) < args.per_set:
            per_set[c["set"]] = per_set.get(c["set"], 0) + 1
            clips.append(c)
    return clips, per_set, ref


def set_weights(model, weight_map, device):
    for n, w in weight_map.items():
        model.get_submodule(n).weight.data.copy_(w.to(device))


def main():
    args = parse_args()
    clips, per_set, ref = select_clips(args)
    processor, model = reference.load(args.model, device=args.device)
    prepared = [sensitivity.prepare(processor, model, b, ref, args.device)
                for b in sensitivity.batches(clips, ref, args.batch)]

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = open(out_path, "w")

    t0 = time.time()
    ref_logps, total_tokens = capture_fp32_logprobs(model, prepared)
    fp32_res = eval_kl(model, prepared, ref_logps)
    out.write(json.dumps({"phase": "fp32", "clips": len(clips), "sets": per_set, **fp32_res}) + "\n")
    out.flush()
    print(f"fp32 baseline: {len(clips)} clips, {total_tokens} tok, nll={fp32_res['nll']}, "
          f"flips={fp32_res['flips']} in {time.time() - t0:.1f}s", flush=True)

    k8 = keep8_names(model)
    role_map = encoder_role_names(model, list(ROLES.keys()), start_block=1)
    all_role_layers = [n for role in ROLES for n in role_map[role]]

    t0 = time.time()
    k8_q = quantize_cache(model, k8, [8], args.device)
    q_cache = quantize_cache(model, all_role_layers, [4, 6, 8], args.device)
    print(f"quantized {len(k8)} keep8 + {len(all_role_layers)} role tensors in {time.time() - t0:.1f}s", flush=True)

    set_weights(model, k8_q[8], args.device)
    set_weights(model, q_cache[4], args.device)

    t0 = time.time()
    base4 = eval_kl(model, prepared, ref_logps)
    out.write(json.dumps({"phase": "all4_base", **base4}) + "\n")
    out.flush()
    print(f"all4 base: kl={base4['kl']:.3f} ({base4['kl_per_tok']:.5f}/tok), flips={base4['flips']} "
          f"in {time.time() - t0:.1f}s", flush=True)

    role_gains = {}
    if not args.skip_role_scan:
        for role in args.roles:
            layers = role_map[role]
            numel = sum(q_cache[4][n].numel() for n in layers)
            for bits in (6, 8):
                t0 = time.time()
                set_weights(model, {n: q_cache[bits][n] for n in layers}, args.device)
                res = eval_kl(model, prepared, ref_logps)
                set_weights(model, {n: q_cache[4][n] for n in layers}, args.device)
                kl_gain = base4["kl"] - res["kl"]
                flip_gain = base4["flips"] - res["flips"]
                mb = extra_bytes(numel, 4, bits) / 1e6
                gain_per_mb = kl_gain / mb if mb > 0 else 0.0
                rec = {"phase": "role", "role": role, "mil_suffix": ROLE_TO_MIL[role], "bits": bits,
                       "numel": numel, "extra_mb": round(mb, 2), "kl_gain": round(kl_gain, 4),
                       "gain_per_mb": round(gain_per_mb, 4), "flip_gain": flip_gain, **res}
                out.write(json.dumps(rec) + "\n")
                out.flush()
                if bits == 8:
                    role_gains[role] = gain_per_mb
                print(f"role {role:10s} -> {bits}b (+{mb:5.1f} MB): kl={res['kl']:7.2f} (gain {kl_gain:+7.2f}, "
                      f"{gain_per_mb:+.3f}/MB), flips={res['flips']:4d} ({flip_gain:+4d}) {time.time() - t0:.1f}s",
                      flush=True)

    pt_roles = list(args.per_tensor_roles)
    if args.per_tensor_top > 0:
        ranked = sorted(role_gains.items(), key=lambda kv: kv[1], reverse=True)
        for r, _ in ranked[:args.per_tensor_top]:
            if r not in pt_roles:
                pt_roles.append(r)

    for role in pt_roles:
        for block_idx, n in enumerate(role_map[role], start=1):
            numel = q_cache[4][n].numel()
            for bits in args.per_tensor_bits:
                t0 = time.time()
                set_weights(model, {n: q_cache[bits][n]}, args.device)
                res = eval_kl(model, prepared, ref_logps)
                set_weights(model, {n: q_cache[4][n]}, args.device)
                kl_gain = base4["kl"] - res["kl"]
                flip_gain = base4["flips"] - res["flips"]
                mb = extra_bytes(numel, 4, bits) / 1e6
                gain_per_mb = kl_gain / mb if mb > 0 else 0.0
                rec = {"phase": "tensor", "role": role, "block": block_idx, "name": n,
                       "mil": f"^blocks_{block_idx}_{ROLE_TO_MIL[role]}", "bits": bits,
                       "numel": numel, "extra_mb": round(mb, 3), "kl_gain": round(kl_gain, 4),
                       "gain_per_mb": round(gain_per_mb, 4), "flip_gain": flip_gain, **res}
                out.write(json.dumps(rec) + "\n")
                out.flush()
                print(f"tensor b{block_idx:02d}.{role:10s} -> {bits}b (+{mb:.2f} MB): "
                      f"gain={kl_gain:+6.3f} ({gain_per_mb:+6.3f}/MB), flips={flip_gain:+3d} "
                      f"{time.time() - t0:.1f}s", flush=True)
    out.close()


if __name__ == "__main__":
    main()

