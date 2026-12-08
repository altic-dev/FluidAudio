"""Which layers break when their weights get fewer bits: the Transformers model in fp32 with one block's weights
replaced by a k-means lookup table per 16 output rows (the converter's palN), scored teacher-forced on the reference
transcripts.

sensitivity.py --model 2b --clips quick1000.jsonl --ref 2b/quick-ref/summary.jsonl --bits 6 4 --out <file.jsonl>

Per block and bit width it writes the clips' summed negative log-likelihood of the reference tokens and the number of
positions where the top token is no longer the reference token (flips), next to the fp32 baseline. Depthwise
convolutions and the token embedding stay as they are, like in the converter.
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import reference  # noqa: E402


def kmeans_table(weight, bits, rows=16, iterations=24):
    shape = weight.shape
    flat = weight.reshape(shape[0], -1)
    groups = flat.reshape(shape[0] // rows, -1)
    sorted_values, _ = groups.sort(dim=1)
    count = 2 ** bits
    picks = ((torch.arange(count, device=weight.device) + 0.5) / count * sorted_values.shape[1]).long()
    centers = sorted_values[:, picks].contiguous()
    for _ in range(iterations):
        centers, _ = centers.sort(dim=1)
        edges = ((centers[:, 1:] + centers[:, :-1]) / 2).contiguous()
        index = torch.searchsorted(edges, groups.contiguous())
        sums = torch.zeros_like(centers).scatter_add_(1, index, groups)
        sizes = torch.zeros_like(centers).scatter_add_(1, index, torch.ones_like(groups))
        centers = torch.where(sizes > 0, sums / sizes.clamp(min=1), centers)
    centers, _ = centers.sort(dim=1)
    edges = ((centers[:, 1:] + centers[:, :-1]) / 2).contiguous()
    index = torch.searchsorted(edges, groups.contiguous())
    return centers.gather(1, index).reshape(shape)


def compressible(module):
    if isinstance(module, torch.nn.Linear):
        return module.weight.shape[0] % 16 == 0
    if isinstance(module, torch.nn.Conv1d):
        return module.groups == 1 and module.weight.shape[0] % 16 == 0
    return False


def blocks(model):
    found = []
    for prefix, count in (("model.encoder.layers", len(model.model.encoder.layers)),
                          ("model.decoder.layers", len(model.model.decoder.layers))):
        for i in range(count):
            block = model.get_submodule(f"{prefix}.{i}")
            names = [f"{prefix}.{i}.{n}" for n, m in block.named_modules() if compressible(m)]
            found.append((f"{prefix.split('.')[1]}.{i}", names))
    found.append(("decoder.proj", ["model.decoder.proj"]))
    return found


def batches(clips, ref, size):
    rows = [c for c in clips if c["id"] in ref]
    rows.sort(key=lambda c: c["end_sample"] - c["start_sample"])
    return [rows[i:i + size] for i in range(0, len(rows), size)]


def prepare(processor, model, batch, ref, device):
    audios = [reference.read_pcm(c["audio"])[c["start_sample"]:c["end_sample"]] for c in batch]
    inputs = processor.apply_transcription_request(audios, language=[c["language"] for c in batch])
    targets = [ref[c["id"]]["prompt"] + ref[c["id"]]["tokens"] + [model.generation_config.eos_token_id]
               for c in batch]
    width = max(len(t) for t in targets)
    pad = model.generation_config.pad_token_id
    ids = torch.full((len(batch), width), pad, dtype=torch.long)
    for i, t in enumerate(targets):
        ids[i, :len(t)] = torch.tensor(t)
    prompts = [len(ref[c["id"]]["prompt"]) for c in batch]
    return {"input_features": inputs["input_features"].to(device), "attention_mask": inputs["attention_mask"].to(device),
            "decoder_input_ids": ids.to(device), "lengths": [len(t) for t in targets], "prompts": prompts}


@torch.inference_mode()
def score(model, prepared):
    nll, flips, tokens = 0.0, 0, 0
    for p in prepared:
        logits = model(input_features=p["input_features"], attention_mask=p["attention_mask"],
                       decoder_input_ids=p["decoder_input_ids"]).logits.float()
        logp = torch.log_softmax(logits, dim=-1)
        for i, (length, prompt) in enumerate(zip(p["lengths"], p["prompts"])):
            target = p["decoder_input_ids"][i, prompt:length]
            step = logp[i, prompt - 1:length - 1]
            nll += -step.gather(1, target[:, None]).sum().item()
            flips += (step.argmax(dim=1) != target).sum().item()
            tokens += len(target)
    return {"nll": round(nll, 3), "flips": flips, "tokens": tokens}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="2b")
    parser.add_argument("--clips", required=True)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--bits", type=int, nargs="+", default=[6, 4])
    parser.add_argument("--per-set", type=int, default=12)
    parser.add_argument("--max-seconds", type=float, default=20)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    ref = {}
    for line in open(args.ref):
        r = json.loads(line)
        if not r.get("capped"):
            ref[r["id"]] = r
    clips, per_set = [], {}
    for line in open(args.clips):
        c = json.loads(line)
        if c["id"] not in ref or (c["end_sample"] - c["start_sample"]) / 16000 > args.max_seconds:
            continue
        if per_set.get(c["set"], 0) < args.per_set:
            per_set[c["set"]] = per_set.get(c["set"], 0) + 1
            clips.append(c)

    processor, model = reference.load(args.model, device=args.device)
    prepared = [prepare(processor, model, b, ref, args.device) for b in batches(clips, ref, args.batch)]
    out = open(args.out, "a")
    t0 = time.time()
    base = score(model, prepared)
    out.write(json.dumps({"block": "baseline", "bits": 32, "clips": len(clips), **base}) + "\n")
    out.flush()
    print(f"baseline {base} {len(clips)} clips {time.time() - t0:.1f}s", flush=True)

    for name, layers in blocks(model):
        originals = {n: model.get_submodule(n).weight.data.clone() for n in layers}
        for bits in args.bits:
            t0 = time.time()
            for n in layers:
                model.get_submodule(n).weight.data = kmeans_table(originals[n], bits)
            result = score(model, prepared)
            record = {"block": name, "bits": bits, "d_nll": round(result["nll"] - base["nll"], 3),
                      "d_flips": result["flips"] - base["flips"], **result}
            out.write(json.dumps(record) + "\n")
            out.flush()
            print(f"{name} {bits}-bit d_nll {record['d_nll']:+.2f} d_flips {record['d_flips']:+d} "
                  f"{time.time() - t0:.1f}s", flush=True)
        for n in layers:
            model.get_submodule(n).weight.data = originals[n]


if __name__ == "__main__":
    main()
