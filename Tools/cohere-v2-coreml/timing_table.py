"""Per-window-shape median stage times and RTFx from `cohere-v2-parity` results (Swift timings per window).

timing_table.py --model <model folder> --results <results.jsonl> [...]
"""
import argparse
import json
import pathlib
import statistics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--results", nargs="+", required=True)
    args = parser.parse_args()
    manifest = json.loads((pathlib.Path(args.model) / "cohere_v2.json").read_text())
    windows = sorted(manifest.get("windows") or [{"seconds": manifest["window_seconds"],
                                                   "mel_frames": manifest["mel_frames"]}],
                     key=lambda w: w["mel_frames"])
    by_shape, audio, elapsed = {}, 0.0, 0.0
    for path in args.results:
        for row in map(json.loads, open(path)):
            audio += row["seconds"]
            elapsed += row["elapsed"]
            window = row.get("window")
            if not window:
                continue
            frames = int(round(row["seconds"] * 16000)) // 160 + 1
            shape = next(w["seconds"] for w in windows if w["mel_frames"] >= frames)
            by_shape.setdefault(shape, []).append(window["timings"])
    print(f"audio {audio:.0f} s in {elapsed:.1f} s: RTFx {audio / elapsed:.1f}")
    for shape, rows in sorted(by_shape.items()):
        median = lambda key: statistics.median(r[key] for r in rows) * 1000  # noqa: E731
        per_token = statistics.median(r["decoder"] / max(1, r["decoderSteps"]) for r in rows) * 1000
        print(f"{shape:>5.0f} s window ({len(rows):4d}): features {median('features'):5.1f} ms, encoder "
              f"{median('encoder'):5.1f}, timing heads {median('timingHeads'):5.1f}, cross KV {median('crossKV'):4.1f}, "
              f"decoder {per_token:.2f} ms/token, aligner {median('alignment'):5.1f}")


if __name__ == "__main__":
    main()
