"""The Swift pipeline (`fluidaudiocli cohere-v2-parity`) against the fp32 PyTorch reference.

swift_check.py --ref <reference dump folder> --swift <results.jsonl> [--features <dir>] [--out summary.json]

Per clip: Swift features against the reference features, tokens and text, word times of the boundary head (and the
merge words), WER/CER against the clips' truth. Prints the per-set table of `score.py`.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import score  # noqa: E402


def word_ms(ref_words, words):
    if [w[0] for w in ref_words] != [w[0] for w in words]:
        return None
    return max((max(abs(a[1] - b[1]), abs(a[2] - b[2])) * 1000 for a, b in zip(ref_words, words)), default=0.0)


def word_errors(ref_words, words):
    if [w[0] for w in ref_words] != [w[0] for w in words]:
        return None
    return [max(abs(a[1] - b[1]), abs(a[2] - b[2])) * 1000 for a, b in zip(ref_words, words)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", required=True)
    parser.add_argument("--swift", required=True)
    parser.add_argument("--features", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    ref_dir = pathlib.Path(args.ref)
    refs = {json.loads(line)["id"]: json.loads(line) for line in open(ref_dir / "summary.jsonl")}
    results = []
    feature_diffs = []
    merge_word_mismatch = []
    for line in open(args.swift):
        row = json.loads(line)
        ref = refs.get(row["id"])
        if ref is None:
            continue
        window = row.get("window")
        if window is None:
            continue
        times = [[w["text"], w["start"], w["end"]] for w in window["wordTimes"]]
        r = {
            "id": row["id"], "set": row["set"], "language": row["language"], "reference": row.get("reference"),
            "ref_text": ref["text"], "text": window["text"], "tokens": window["tokens"],
            "tokens_identical": window["tokens"] == ref["tokens"] and window["capped"] == ref["capped"],
            "text_identical": window["text"] == ref["text"],
            "word_ms": word_ms(ref["word_times"], times),
            "word_errors_ms": word_errors(ref["word_times"], times),
            "encoder_hidden": [0, 0], "ctc_logits": [0, 0], "boundary_logits": [0, 0], "step_logits": None,
        }
        ref_words = [(w["text"], w["start"], w["end"], w["space"]) for w in ref["words"]]
        swift_words = [(w["text"], w["start"], w["end"], w["space"]) for w in window["words"]]
        if r["tokens_identical"] and ref_words != swift_words:
            merge_word_mismatch.append(row["id"])
        if args.features:
            path = pathlib.Path(args.features) / f"{row['id']}.f32"
            if path.exists():
                ours = np.fromfile(path, dtype="<f4").reshape(-1, 128)
                theirs = np.load(ref_dir / f"{row['id']}.npz")["features"]
                d = np.abs(ours.astype(np.float64) - theirs)
                feature_diffs.append((float(d.max()), float(d.mean()), row["id"]))
        results.append(r)
    summary = score.summarize(results)
    if feature_diffs:
        worst = max(feature_diffs)
        summary["features"] = {"clips": len(feature_diffs), "max": worst[0], "worst_clip": worst[2],
                               "mean": float(np.mean([d[1] for d in feature_diffs]))}
    summary["merge_word_mismatch"] = merge_word_mismatch
    score.print_summary(summary)
    if "features" in summary:
        print(f"features: {summary['features']}")
    print(f"merge words differ on token-identical clips: {len(merge_word_mismatch)} {merge_word_mismatch[:5]}")
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
