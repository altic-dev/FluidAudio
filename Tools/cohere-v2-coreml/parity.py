"""Core ML pieces against the fp32 PyTorch reference (`reference.py dump`), clip by clip.

parity.py --model nano|2b --coreml <folder> [--ref <dump folder>] [--out <folder>] [--units gpu|ane|cpu|all]
          [--encoder-units U] [--heads-units U] [--decoder-units U] [--only set ...] [--limit N]

For every clip, from the reference features:
- encoder output and the two tapped blocks, CTC logits, boundary logits: max and mean absolute difference;
- greedy decoding with the Core ML decoder: tokens, and each step's logits against the reference while the tokens
  agree;
- text, word times with the boundary head and with the CTC head (Transformers' aligner on the Core ML logits).
Writes <out>/results.jsonl and prints the per-set table.
"""
import argparse
import json
import pathlib
import sys
import time

import coremltools as ct
import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import reference  # noqa: E402
import score  # noqa: E402

UNITS = {"gpu": ct.ComputeUnit.CPU_AND_GPU, "ane": ct.ComputeUnit.CPU_AND_NE, "cpu": ct.ComputeUnit.CPU_ONLY,
         "all": ct.ComputeUnit.ALL}


def stats(a, b):
    d = np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))
    return [float(d.max()) if d.size else 0.0, float(d.mean()) if d.size else 0.0]


class Pieces:
    def __init__(self, folder, units, encoder_units=None, heads_units=None, decoder_units=None, piece_units=None):
        folder = pathlib.Path(folder)
        self.manifest = json.loads((folder / "cohere_v2.json").read_text())
        files = self.manifest["files"]
        load_file = lambda name, u: ct.models.CompiledMLModel(str(folder / name), compute_units=u or units)  # noqa: E731
        load = lambda key, u: load_file(files[key]["file"], u)  # noqa: E731
        if "encoder_pieces" in files:
            self.encoder_pieces = [load_file(p["file"], (piece_units or {}).get(i, encoder_units))
                                   for i, p in enumerate(files["encoder_pieces"])]
        else:
            self.encoder_pieces = [load("encoder", encoder_units)]
        self.windows = self.manifest.get("windows") or [{"mel_frames": self.manifest["mel_frames"],
                                                          "encoder_frames": self.manifest["encoder_frames"]}]
        self.heads = load("timing_heads", heads_units)
        self.cross = load("cross_kv", decoder_units)
        self.step = load("decoder_step", decoder_units)
        self.act = np.float16 if self.manifest["precision"]["decoder"] == "fp16" else np.float32
        self.timings = {"encoder": [], "heads": [], "cross_kv": [], "decoder_step": []}

    def window_for(self, valid_mel_frames):
        return next(w for w in self.windows if w["mel_frames"] >= valid_mel_frames)

    def encode(self, features, mask, frame_mask):
        start = time.perf_counter()
        out = self.encoder_pieces[0].predict({"features": features, "feature_mask": mask})
        taps = {k: v for k, v in out.items() if k != "hidden_out"}
        for piece in self.encoder_pieces[1:]:
            out = piece.predict({"hidden_in": out["hidden_out"], "frame_mask": frame_mask})
            taps.update({k: v for k, v in out.items() if k != "hidden_out"})
        self.timings["encoder"].append(time.perf_counter() - start)
        return taps

    def timed(self, name, model, inputs):
        start = time.perf_counter()
        out = model.predict(inputs)
        self.timings[name].append(time.perf_counter() - start)
        return out


def run_clip(pieces, npz, eos, max_steps):
    m = pieces.manifest
    frames = m["encoder_frames"]
    dec = m["decoder"]
    valid = int(npz["valid_mel_frames"])
    valid_frames = -(-valid // m["subsampling_factor"])
    window = pieces.window_for(npz["features"].shape[0])
    mel_frames, window_frames = window["mel_frames"], window["encoder_frames"]
    features = np.zeros((1, mel_frames, npz["features"].shape[-1]), dtype=np.float32)
    features[0, : npz["features"].shape[0]] = npz["features"]
    mask = np.zeros((1, mel_frames), dtype=np.float32)
    mask[0, :valid] = 1
    frame_mask = np.zeros((1, window_frames), dtype=np.float32)
    frame_mask[0, :valid_frames] = 1
    enc = pieces.encode(features, mask, frame_mask)
    heads = pieces.timed("heads", pieces.heads, {"timestamp_hidden": enc["timestamp_hidden"],
                                                 "boundary_hidden": enc["boundary_hidden"], "features": features,
                                                 "feature_mask": mask})
    cross = pieces.timed("cross_kv", pieces.cross, {"encoder_hidden": enc["encoder_hidden"]})
    if window_frames < frames:
        keys_padded = np.zeros(cross["cross_keys"].shape[:3] + (frames,), dtype=cross["cross_keys"].dtype)
        keys_padded[..., :window_frames] = cross["cross_keys"]
        values_padded = np.zeros(cross["cross_values"].shape[:2] + (frames,) + cross["cross_values"].shape[3:],
                                 dtype=cross["cross_values"].dtype)
        values_padded[:, :, :window_frames] = cross["cross_values"]
        cross = {"cross_keys": keys_padded, "cross_values": values_padded}
    cross_mask = np.zeros((1, frames), dtype=np.float32)
    cross_mask[0, :valid_frames] = 1
    cache_shape = (dec["layers"], dec["kv_heads"], dec["cache_length"], dec["head_dim"])
    keys = np.zeros(cache_shape, dtype=pieces.act)
    values = np.zeros(cache_shape, dtype=pieces.act)
    prompt = npz["prompt"].tolist()
    ref_tokens = npz["tokens"].tolist()
    ref_logits = npz["step_logits"]
    sequence = list(prompt)
    logit_diffs, agree_prefix = [], True
    capped = True
    for position in range(dec["cache_length"]):
        out = pieces.timed("decoder_step", pieces.step, {
            "token": np.array([sequence[position]], dtype=np.int32),
            "position": np.array([position], dtype=np.int32), "self_keys": keys, "self_values": values,
            "cross_keys": cross["cross_keys"], "cross_values": cross["cross_values"], "cross_mask": cross_mask})
        keys[:, :, position] = out["new_keys"][:, :, 0]
        values[:, :, position] = out["new_values"][:, :, 0]
        if position < len(prompt) - 1:
            continue
        logits = out["logits"][0]
        step = position - len(prompt) + 1
        if agree_prefix and step < len(ref_logits):
            logit_diffs.append(stats(logits, ref_logits[step]))
        token = int(np.argmax(logits))
        if agree_prefix and (step >= len(ref_tokens) or token != ref_tokens[step]):
            agree_prefix = False
        sequence.append(token)
        if token == eos:
            capped = False
            break
        if len(sequence) - len(prompt) >= max_steps:
            break
    new = sequence[len(prompt):]
    if not capped:
        new = new[:-1]
    return {
        "tokens": new,
        "capped": capped,
        "encoder_hidden": stats(enc["encoder_hidden"][0, :valid_frames], npz["encoder_hidden"]),
        "timestamp_hidden": stats(enc["timestamp_hidden"][0, :valid_frames], npz[f"block_{m['timing']['timestamp_layer']}"]),
        "boundary_hidden": stats(enc["boundary_hidden"][0, :valid_frames], npz[f"block_{m['timing']['boundary_layer']}"]),
        "ctc_logits": stats(heads["ctc_logits"][0, :valid_frames], npz["ctc_logits"]),
        "boundary_logits": stats(heads["boundary_logits"][0, :valid], npz["boundary_logits"]),
        "step_logits": [max(d[0] for d in logit_diffs), float(np.mean([d[1] for d in logit_diffs]))] if logit_diffs else None,
        "logit_steps_compared": len(logit_diffs),
        "_ctc": heads["ctc_logits"][:, : valid_frames],
        "_boundary": heads["boundary_logits"][:, :valid],
        "_valid": valid,
    }


def word_time_diffs(ref_words, words):
    if [w[0] for w in ref_words] != [w[0] for w in words]:
        return None
    diffs = [max(abs(a[1] - b[1]), abs(a[2] - b[2])) * 1000 for a, b in zip(ref_words, words)]
    return max(diffs) if diffs else 0.0


def word_errors(ref_words, words):
    """Per word, the larger of the start and end differences in ms, for clips whose words match the reference."""
    if [w[0] for w in ref_words] != [w[0] for w in words]:
        return None
    return [max(abs(a[1] - b[1]), abs(a[2] - b[2])) * 1000 for a, b in zip(ref_words, words)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--coreml", required=True)
    parser.add_argument("--ref", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--units", default="gpu", choices=UNITS)
    parser.add_argument("--encoder-units", default=None, choices=UNITS)
    parser.add_argument("--heads-units", default=None, choices=UNITS)
    parser.add_argument("--decoder-units", default=None, choices=UNITS)
    parser.add_argument("--piece-units", nargs="*", default=[], help="encoder piece index=units, e.g. 0=gpu")
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    root = reference.REPO / "Datasets" / "cohere-v2-coreml" / args.model
    ref_dir = pathlib.Path(args.ref) if args.ref else root / "ref"
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(reference.MODELS[args.model])
    start = time.perf_counter()
    piece_units = {k: UNITS[v] if v else None for k, v in
                   (("encoder_units", args.encoder_units), ("heads_units", args.heads_units),
                    ("decoder_units", args.decoder_units))}
    per_piece = {int(k): UNITS[v] for k, v in (pair.split("=") for pair in args.piece_units)}
    pieces = Pieces(args.coreml, UNITS[args.units], piece_units=per_piece, **piece_units)
    load_seconds = time.perf_counter() - start
    eos = pieces.manifest["tokens"]["eos"]
    rows = [json.loads(line) for line in open(ref_dir / "summary.jsonl")]
    if args.only:
        rows = [r for r in rows if any(r["set"].startswith(o) or r["id"] == o for o in args.only)]
    if args.limit:
        rows = rows[: args.limit]
    results = []
    with open(out_dir / "results.jsonl", "w") as f:
        for row in rows:
            npz = np.load(ref_dir / f"{row['id']}.npz")
            r = run_clip(pieces, npz, eos, max_steps=len(npz["tokens"]) + 8)
            lang = row["language"]
            text = processor.decode([r["tokens"]], skip_special_tokens=True)[0]
            mask = torch.ones(1, r["_valid"], dtype=torch.long)
            ctc = torch.from_numpy(np.ascontiguousarray(r.pop("_ctc"))).float()
            boundary = torch.from_numpy(np.ascontiguousarray(r.pop("_boundary"))).float()
            r.pop("_valid")
            timed = processor.align_word_timestamps(text, ctc, mask, language=lang, word_boundary_logits=boundary)
            ctc_timed = processor.align_word_timestamps(text, ctc, mask, language=lang, timestamp_mode="ctc")
            word_times = [[c["text"], *c["timestamp"]] for c in timed["chunks"]]
            ctc_word_times = [[c["text"], *c["timestamp"]] for c in ctc_timed["chunks"]]
            r.update({
                "id": row["id"], "set": row["set"], "language": lang, "reference": row.get("reference"),
                "ref_text": row["text"], "text": text, "ref_tokens": row["tokens"],
                "tokens_identical": r["tokens"] == row["tokens"] and r["capped"] == row["capped"],
                "text_identical": text == row["text"],
                "word_ms": word_time_diffs(row["word_times"], word_times),
                "word_errors_ms": word_errors(row["word_times"], word_times),
                "ctc_word_ms": word_time_diffs(row["ctc_word_times"], ctc_word_times),
                "word_times": word_times,
                "words": reference.window_words(processor, text, lang, timed["chunks"]),
                "alignment_error": timed["alignment_error"],
            })
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            results.append(r)
            flag = "" if r["tokens_identical"] else "  TOKENS DIFFER"
            print(f"{row['id']}: enc {r['encoder_hidden'][0]:.2e} ctc {r['ctc_logits'][0]:.2e} "
                  f"wb {r['boundary_logits'][0]:.2e} step {r['step_logits'][0] if r['step_logits'] else 0:.2e} "
                  f"word {r['word_ms']} ms{flag}", flush=True)
    timings = {k: round(float(np.median(v)) * 1000, 2) for k, v in pieces.timings.items() if v}
    summary = score.summarize(results)
    summary["load_seconds"] = round(load_seconds, 1)
    summary["median_ms"] = timings
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    score.print_summary(summary)


if __name__ == "__main__":
    main()
