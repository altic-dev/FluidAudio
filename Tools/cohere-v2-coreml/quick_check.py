"""The speech quick set (FluidSpeechTraining/Tools/speech-quick-set): the Swift Core ML run against the fp32 PyTorch
reference, clip by clip, and both scored by the board's scorer.

Run with the quick set's own venv (it has the board normalizer's dependencies):
  quick_check.py --ref <reference summary.jsonl> --swift <cohere-v2-parity results.jsonl> --tag NAME
                 [--quick <speech-quick-set tool folder>] [--data <quick set audio folder>] [--out FILE]

Prints token and text match per set and per clip length, and the quick score (mean of the 9 set WERs) of both.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

HOME = os.path.expanduser("~/Documents/mac_apps/FluidSpeechTraining")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", required=True)
    parser.add_argument("--swift", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--quick", default=f"{HOME}/Tools/speech-quick-set")
    parser.add_argument("--data", default=f"{HOME}/artifacts/speech-quick-set/v1")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    sys.path.insert(0, args.quick)
    import score as board

    manifest = {f"quick-{c['set']}-{c['id']}": c for c in map(json.loads, open(f"{args.data}/manifest.jsonl"))}
    ref = {r["id"]: r for r in map(json.loads, open(args.ref))}
    ours = {r["id"]: r for r in map(json.loads, open(args.swift))}
    counts = defaultdict(lambda: [0, 0, 0])
    differing = []
    capped = []
    for clip_id, row in ours.items():
        r = ref.get(clip_id)
        clip = manifest[clip_id]
        window = row.get("window")
        if r is None or window is None:
            continue
        if window["capped"]:
            same_tokens = r["tokens"][: len(window["tokens"])] == window["tokens"]
            capped.append(clip_id)
        else:
            same_tokens = window["tokens"] == r["tokens"] and not r["capped"]
        same_text = window["text"] == r["text"]
        for key in (clip["set"], board.bucket_of(clip["duration"]), "all"):
            counts[key][0] += 1
            counts[key][1] += same_tokens
            counts[key][2] += same_text
        if not same_tokens:
            differing.append({"id": clip_id, "ref": r["text"], "port": window["text"]})
    print(f"capped windows (Core ML stops at the cache, PyTorch at 506 new tokens; compared on the prefix): {capped}")
    print(f"{'set / length':32s} {'clips':>6s} {'tokens=':>8s} {'text=':>6s}")
    for key, (n, tok, txt) in sorted(counts.items(), key=lambda kv: (kv[0] == "all", kv[0])):
        print(f"{key:32s} {n:>6d} {tok:>8d} {txt:>6d}  ({100 * tok / n:.2f}% token-identical)")
    results = {}
    for name, source in (("pytorch", "ref"), ("coreml", "swift")):
        hyps_path = f"/tmp/quick_hyps_{args.tag}_{name}.jsonl"
        with open(hyps_path, "w") as f:
            for clip_id, clip in manifest.items():
                row = ref.get(clip_id) if source == "ref" else ours.get(clip_id)
                if row is None and source == "ref":
                    row = ours.get(clip_id)
                text = row["text"] if row else ""
                f.write(json.dumps({"set": clip["set"], "id": clip["id"], "text": text}) + "\n")
        result = board.score(board.rows_from_hyps(hyps_path, args.data), f"{args.tag} {name}")
        board.print_table(result)
        results[name] = result
    diff = {s: round(results["coreml"]["sets"][s] - results["pytorch"]["sets"][s], 3) for s in results["coreml"]["sets"]}
    print("Core ML - PyTorch per set:", diff, "mean", round(results["coreml"]["mean"] - results["pytorch"]["mean"], 3))
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"counts": counts, "differing": differing, "scores": results, "difference": diff}, f, indent=1)


if __name__ == "__main__":
    main()
