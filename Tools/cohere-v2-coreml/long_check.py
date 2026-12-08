"""Long files: the Swift manager (`cohere-v2-parity --long`) against the fp32 PyTorch long reference
(`reference.py long`), both through the time merge with retry windows.

long_check.py --ref <ref-long dir> --swift <swift long dir> [--files <long-audio files dir>]

Per file: windows and retries with identical tokens, merged text identical, largest merged word-time difference, and
the error against the truth (FLEURS transcripts joined, or the Earnings-22 transcript) for both.
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import reference  # noqa: E402
import score  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", required=True)
    parser.add_argument("--swift", required=True)
    parser.add_argument("--files", default=str(reference.LONG / "files"))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    rows = []
    print(f"{'file':22s} {'win=':>6s} {'retry=':>7s} {'text=':>5s} {'word ms':>8s} {'err ref':>8s} {'err swift':>9s} {'diff':>6s}")
    for ref_path in sorted(pathlib.Path(args.ref).glob("*.json")):
        ref = json.loads(ref_path.read_text())
        swift_path = pathlib.Path(args.swift) / ref_path.name
        if not swift_path.exists():
            continue
        ours = json.loads(swift_path.read_text())
        lang = ref["language"]
        meta = json.loads((pathlib.Path(args.files) / ref_path.name).read_text())
        sep = "" if lang in score.CHARS else " "
        truth = sep.join(c["raw"] for c in meta["clips"]) if "clips" in meta else meta["reference"]
        truth_units = score.units(truth, lang)
        windows_same = sum(a["tokens"] == b["tokens"] for a, b in zip(ref["windows"], ours["windows"]))
        retries_same = (len(ref["retries"]) == len(ours["retries"])
                        and all(a["tokens"] == b["tokens"] for a, b in zip(ref["retries"], ours["retries"])))
        text_same = ref["merged"]["text"] == ours["text"]
        ref_words = [(w["text"], w["start"], w["end"]) for w in ref["merged"]["words"]]
        our_words = [(w["text"], w["start"], w["end"]) for w in ours["words"]]
        word_ms = None
        if [w[0] for w in ref_words] == [w[0] for w in our_words]:
            word_ms = max((max(abs(a[1] - b[1]), abs(a[2] - b[2])) * 1000 for a, b in zip(ref_words, our_words)),
                          default=0.0)
        err_ref = 100 * score.edits(score.units(ref["merged"]["text"], lang), truth_units) / len(truth_units)
        err_swift = 100 * score.edits(score.units(ours["text"], lang), truth_units) / len(truth_units)
        row = {"id": ref["id"], "windows": len(ref["windows"]), "windows_identical": windows_same,
               "retries_ref": len(ref["retries"]), "retries_swift": len(ours["retries"]),
               "retries_identical": retries_same, "text_identical": text_same, "word_ms": word_ms,
               "error_ref": round(err_ref, 3), "error_swift": round(err_swift, 3), "elapsed": ours.get("elapsed")}
        rows.append(row)
        print(f"{ref['id']:22s} {windows_same:>3d}/{len(ref['windows']):<2d} "
              f"{len(ours['retries']):>3d}/{len(ref['retries']):<3d} {str(text_same):>5s} "
              f"{word_ms if word_ms is not None else '-':>8} {err_ref:>8.2f} {err_swift:>9.2f} {err_swift - err_ref:>6.2f}")
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
