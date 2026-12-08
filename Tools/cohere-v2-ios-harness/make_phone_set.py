"""The clips the phone runs: every Cohere parity clip (14 languages), a few clips per FLEURS and long-window set, a
length-spread slice of the quick-set subset, and two long files. Each clip is cut into its own 16 kHz WAV so the
phone reads only what it needs.

make_phone_set.py [--out Datasets/cohere-v2-coreml/phone-set] [--per-set 6] [--quick 60]

Writes <out>/clips/<id>.wav, <out>/phone_clips.jsonl (audio relative to the app's Documents folder: clips/<id>.wav)
and <out>/long/<file>.wav + .json. Run with the reference venv (soundfile).
"""
import argparse
import json
import pathlib
import shutil

import numpy as np
import soundfile as sf

REPO = pathlib.Path(__file__).resolve().parent.parent.parent
DATA = REPO / "Datasets" / "cohere-v2-coreml"
LONG = REPO / "Datasets" / "cohere-v2-longaudio" / "files"
LONG_FILES = ["long12_ja", "longB_en"]


def spread(rows, count):
    rows = sorted(rows, key=lambda r: r["end_sample"] - r["start_sample"])
    if len(rows) <= count:
        return rows
    return [rows[round(i * (len(rows) - 1) / (count - 1))] for i in range(count)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(DATA / "phone-set"))
    parser.add_argument("--per-set", type=int, default=6)
    parser.add_argument("--quick", type=int, default=60)
    args = parser.parse_args()
    out = pathlib.Path(args.out)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    (out / "long").mkdir(parents=True, exist_ok=True)
    parity = [json.loads(line) for line in open(DATA / "clips.jsonl")]
    quick = [json.loads(line) for line in open(DATA / "quick1000.jsonl")]
    chosen = [r for r in parity if r["set"] == "hf-parity"]
    for name in sorted({r["set"] for r in parity} - {"hf-parity"}):
        chosen += spread([r for r in parity if r["set"] == name], args.per_set)
    chosen += spread(quick, args.quick)
    cache = {}
    with open(out / "phone_clips.jsonl", "w") as f:
        for row in chosen:
            if row["audio"] not in cache:
                audio, rate = sf.read(row["audio"], dtype="float32")
                assert rate == 16000, row["audio"]
                cache = {row["audio"]: audio}
            samples = cache[row["audio"]][row["start_sample"] : row["end_sample"]]
            sf.write(out / "clips" / f"{row['id']}.wav", samples.astype(np.float32), 16000, subtype="FLOAT")
            f.write(json.dumps({**row, "audio": f"clips/{row['id']}.wav", "start_sample": 0,
                                "end_sample": len(samples)}, ensure_ascii=False) + "\n")
    for name in LONG_FILES:
        for suffix in (".wav", ".json"):
            shutil.copyfile(LONG / f"{name}{suffix}", out / "long" / f"{name}{suffix}")
    print(f"{len(chosen)} clips, {sum(r['end_sample'] - r['start_sample'] for r in chosen) / 16000:.0f} s, "
          f"long files {LONG_FILES} -> {out}")


if __name__ == "__main__":
    main()
