"""Two Swift runs of `swift_suite.sh` against each other (e.g. a phone build against the Mac fp16 build).

compare_runs.py --a <run folder> --b <run folder> [--out summary.json]

Per set: clips with identical tokens, and words whose times differ by at most 40 ms (clips with the same words).
Long files: merged text identical.
"""
import argparse
import json
import pathlib


def rows(path):
    path = pathlib.Path(path)
    if not path.exists():
        return {}
    return {r["id"]: r for r in map(json.loads, open(path)) if r.get("window")}


def compare(a, b):
    same, words, within, clips = 0, 0, 0, 0
    for clip_id, ra in a.items():
        rb = b.get(clip_id)
        if rb is None:
            continue
        clips += 1
        wa, wb = ra["window"], rb["window"]
        same += wa["tokens"] == wb["tokens"]
        ta, tb = wa["wordTimes"], wb["wordTimes"]
        if [w["text"] for w in ta] != [w["text"] for w in tb]:
            continue
        for x, y in zip(ta, tb):
            words += 1
            within += max(abs(x["start"] - y["start"]), abs(x["end"] - y["end"])) <= 0.040 + 1e-9
    return {"clips": clips, "tokens_identical": same, "words_compared": words,
            "words_within_40ms": round(within / words, 4) if words else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", required=True)
    parser.add_argument("--b", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    a, b = pathlib.Path(args.a), pathlib.Path(args.b)
    summary = {}
    for name in ("quick", "parity"):
        summary[name] = compare(rows(a / f"{name}.jsonl"), rows(b / f"{name}.jsonl"))
    long_same, long_total = 0, 0
    for path in sorted((a / "long").glob("*.json")):
        other = b / "long" / path.name
        if not other.exists():
            continue
        long_total += 1
        long_same += json.loads(path.read_text())["text"] == json.loads(other.read_text())["text"]
    summary["long"] = {"files": long_total, "text_identical": long_same}
    for name, entry in summary.items():
        print(f"{args.b} vs {args.a} {name}: {entry}")
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
