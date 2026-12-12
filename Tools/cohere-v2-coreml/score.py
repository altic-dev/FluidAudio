"""Parity scoring shared by parity.py and the Swift run's checker: token and text match, WER/CER against the clips'
truth for the reference and the port, word-time differences.

CER for ja and zh, WER otherwise, after the long-audio normalisation (NFKC, lowercase, punctuation, symbols,
separators and control characters removed; fillers dropped from word units)."""
import json
import sys
import unicodedata
from collections import defaultdict

CHARS = {"ja", "zh"}
FILLERS = {"uh", "um", "uhm", "mm", "hmm", "inaudible"}


def units(text, lang):
    text = unicodedata.normalize("NFKC", text or "").lower()
    if lang in CHARS:
        return [c for c in text if unicodedata.category(c)[0] not in "PSZC"]
    cleaned = "".join(" " if unicodedata.category(c)[0] in "PSZC" and c != "'" else c for c in text)
    return [w.strip("'") for w in cleaned.split() if w.strip("'") and w.strip("'") not in FILLERS]


def edits(hyp, ref):
    previous = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        current = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (r != h))
        previous = current
    return previous[-1]


def summarize(results):
    by_set = defaultdict(list)
    for r in results:
        by_set[r["set"]].append(r)
    table = {}
    every = []
    for name, rows in sorted(by_set.items()) + [("all", results)]:
        scored = [r for r in rows if r.get("reference")]
        n = sum(len(units(r["reference"], r["language"])) for r in scored)
        ref_err = sum(edits(units(r["ref_text"], r["language"]), units(r["reference"], r["language"])) for r in scored)
        port_err = sum(edits(units(r["text"], r["language"]), units(r["reference"], r["language"])) for r in scored)
        word_ms = [r["word_ms"] for r in rows if r.get("word_ms") is not None]
        word_errors = [e for r in rows for e in (r.get("word_errors_ms") or [])]
        table[name] = {
            "clips": len(rows),
            "tokens_identical": sum(r["tokens_identical"] for r in rows),
            "text_identical": sum(r["text_identical"] for r in rows),
            "error_reference": round(100 * ref_err / n, 3) if n else None,
            "error_port": round(100 * port_err / n, 3) if n else None,
            "error_difference": round(100 * (port_err - ref_err) / n, 3) if n else None,
            "word_ms_max": round(max(word_ms), 1) if word_ms else None,
            "word_ms_clips_over_20": sum(w > 20 for w in word_ms),
            "word_times_compared": len(word_ms),
            "words_compared": len(word_errors),
            "words_within_40ms": round(sum(e <= 40 for e in word_errors) / len(word_errors), 4) if word_errors else None,
            "encoder_hidden_max": max(r["encoder_hidden"][0] for r in rows),
            "ctc_logits_max": max(r["ctc_logits"][0] for r in rows),
            "boundary_logits_max": max(r["boundary_logits"][0] for r in rows),
            "step_logits_max": max((r["step_logits"][0] for r in rows if r["step_logits"]), default=None),
        }
    differing = [{"id": r["id"], "ref": r["ref_text"], "port": r["text"]} for r in results if not r["tokens_identical"]]
    return {"sets": table, "token_differences": differing}


def print_summary(summary):
    print(f"{'set':18s} {'clips':>5s} {'tok=':>5s} {'txt=':>5s} {'err ref':>8s} {'err port':>8s} {'diff':>7s} "
          f"{'word ms':>8s} {'>20ms':>5s} {'<=40ms':>7s} {'enc max':>8s} {'ctc max':>8s} {'wb max':>8s} {'step max':>8s}")
    for name, t in summary["sets"].items():
        fmt = lambda v, w=8, p=3: f"{v:>{w}.{p}f}" if isinstance(v, (int, float)) else f"{'-':>{w}s}"  # noqa: E731
        print(f"{name:18s} {t['clips']:>5d} {t['tokens_identical']:>5d} {t['text_identical']:>5d} "
              f"{fmt(t['error_reference'])} {fmt(t['error_port'])} {fmt(t['error_difference'], 7)} "
              f"{fmt(t['word_ms_max'], 8, 1)} {t['word_ms_clips_over_20']:>5d} {fmt(t.get('words_within_40ms'), 7, 4)} {fmt(t['encoder_hidden_max'], 8, 4)} "
              f"{fmt(t['ctc_logits_max'], 8, 4)} {fmt(t['boundary_logits_max'], 8, 4)} {fmt(t['step_logits_max'], 8, 4)}")
    for d in summary["token_differences"][:20]:
        print(f"  {d['id']}\n    ref:  {d['ref']}\n    port: {d['port']}")
    for k in ("load_seconds", "median_ms"):
        if k in summary:
            print(f"{k}: {summary[k]}")


if __name__ == "__main__":
    results = [json.loads(line) for line in open(sys.argv[1])]
    print_summary(summarize(results))
