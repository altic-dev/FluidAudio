"""A fixed subset of the speech quick set (`quick1000.jsonl`: 110 clips per set, spread evenly over each set's clip
lengths): the Core ML run against the fp32 PyTorch reference.

Run with the quick set's venv:
  quick_subset_check.py --ref <reference summary.jsonl> --swift <cohere-v2-parity results.jsonl> [--out FILE]

Per set and per clip length: token and text match, WER of PyTorch and Core ML against the truth with the board's
normalizer and WER code, and the difference. Earnings-22 chunks carry the whole recording's text, so a subset cannot
be scored against the truth; for it the table shows the WER of Core ML against PyTorch instead.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

QUICK = os.path.expanduser("~/Documents/mac_apps/FluidSpeechTraining/Tools/speech-quick-set")
DATA = os.path.expanduser("~/Documents/mac_apps/FluidSpeechTraining/artifacts/speech-quick-set/v1")
sys.path.insert(0, QUICK)
sys.path.insert(0, os.path.join(QUICK, "board"))
import score as board  # noqa: E402
from normalizer import eval_utils  # noqa: E402

EARNINGS = "earnings22_cleaned_aa_chunked"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", required=True)
    parser.add_argument("--swift", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    manifest = {f"quick-{c['set']}-{c['id']}": c for c in map(json.loads, open(f"{DATA}/manifest.jsonl"))}
    ref = {r["id"]: r for r in map(json.loads, open(args.ref))}
    ours = {r["id"]: r for r in map(json.loads, open(args.swift))}
    counts = defaultdict(lambda: [0, 0, 0])
    rows = {"pytorch": defaultdict(list), "coreml": defaultdict(list)}
    cross = []
    differing = []
    for clip_id, row in sorted(ours.items()):
        clip, r, window = manifest[clip_id], ref.get(clip_id), row.get("window")
        if r is None or window is None:
            continue
        if window["capped"]:
            same = r["tokens"][: len(window["tokens"])] == window["tokens"]
        else:
            same = window["tokens"] == r["tokens"] and not r["capped"]
        for key in (clip["set"], board.bucket_of(clip["duration"]), "all"):
            counts[key][0] += 1
            counts[key][1] += same
            counts[key][2] += window["text"] == r["text"]
        if not same:
            differing.append({"id": clip_id, "ref": r["text"], "port": window["text"]})
        if clip["set"] == EARNINGS:
            cross.append({"audio_filepath": clip_id, "duration": clip["duration"], "time": None, "text": r["text"],
                          "pred_text": window["text"]})
            continue
        for name, text in (("pytorch", r["text"]), ("coreml", window["text"])):
            rows[name][clip["set"]].append({"audio_filepath": clip_id, "duration": clip["duration"], "time": None,
                                            "text": clip["text"], "pred_text": text})
    sets = sorted(rows["pytorch"])
    wer = {name: dict(zip(sets, (m["wer"] for m in eval_utils.score_manifests([rows[name][s] for s in sets]))))
           for name in rows}
    cross_wer = eval_utils.score_manifests([cross])[0]["wer"] if cross else None
    print(f"{'set / length':32s} {'clips':>6s} {'tokens=':>8s} {'text=':>6s} {'WER pt':>7s} {'WER cm':>7s} {'diff':>6s}")
    table = {}
    for key, (n, tok, txt) in sorted(counts.items(), key=lambda kv: (kv[0] == "all", kv[0])):
        line = f"{key:32s} {n:>6d} {tok:>8d} {txt:>6d}"
        entry = {"clips": n, "tokens_identical": tok, "text_identical": txt}
        if key in wer["pytorch"]:
            a, b = wer["pytorch"][key], wer["coreml"][key]
            line += f" {a:>7.2f} {b:>7.2f} {b - a:>+6.2f}"
            entry.update(wer_pytorch=a, wer_coreml=b, difference=round(b - a, 3))
        elif key == EARNINGS:
            line += f"   Core ML vs PyTorch WER {cross_wer:.2f}"
            entry.update(coreml_vs_pytorch_wer=cross_wer)
        print(line)
        table[key] = entry
    mean_pt = sum(wer["pytorch"].values()) / len(sets)
    mean_cm = sum(wer["coreml"].values()) / len(sets)
    print(f"mean WER over {len(sets)} sets: PyTorch {mean_pt:.3f}, Core ML {mean_cm:.3f}, difference {mean_cm - mean_pt:+.3f}")
    for d in differing[:15]:
        print(f"  {d['id']}\n    ref:  {d['ref'][:160]}\n    port: {d['port'][:160]}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"table": table, "mean": {"pytorch": mean_pt, "coreml": mean_cm}, "differing": differing}, f,
                      indent=1)


if __name__ == "__main__":
    main()
