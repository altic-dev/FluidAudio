"""Test cases for the Swift word-time aligner from real reference clips (`reference.py dump`).

aligner_cases.py --model 2b|nano --ref <dump dir> --ids <clip id> ... --out <cases.json>

Each case holds what the aligner reads after tokenization (each word's pieces, text and CTC labels), the CTC head's
log-probabilities for only the labels used (columns renumbered, blank last), the boundary head's logits (both
little-endian float32 in base64), and the
PyTorch results: word times with the boundary head and with the CTC head, and the merge words.
"""
import argparse
import base64
import json
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import reference  # noqa: E402
from transformers.models.cohere_asr_v2.processing_cohere_asr_v2 import _group_word_pieces  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--ids", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(reference.MODELS[args.model])
    vocab = processor._get_word_timestamp_vocab()
    blank = len(vocab)
    ref_dir = pathlib.Path(args.ref)
    rows = {json.loads(line)["id"]: json.loads(line) for line in open(ref_dir / "summary.jsonl")}
    cases = []
    for clip_id in args.ids:
        row = rows[clip_id]
        npz = np.load(ref_dir / f"{clip_id}.npz")
        lang, text = row["language"], row["text"]
        groups = _group_word_pieces(processor.tokenizer.tokenize(text), lang)
        labelled, error = processor._map_to_ctc_labels(text, lang, vocab)
        assert error is None and len(groups) == len(labelled)
        used = sorted({label for _, labels in labelled for label in labels})
        column = {label: i for i, label in enumerate(used)}
        valid = int(npz["valid_mel_frames"])
        frames = -(-valid // processor.subsampling_factor)
        log_probs = torch.from_numpy(npz["ctc_logits"][:frames]).float().log_softmax(-1).numpy()
        compact = log_probs[:, used + [blank]]
        cases.append({
            "id": clip_id, "language": lang, "text": text, "valid_mel_frames": valid,
            "words": [{"pieces": pieces, "text": word, "labels": [column[label] for label in labels]}
                      for pieces, (word, labels) in zip(groups, labelled)],
            "classes": len(used) + 1,
            "log_probabilities": base64.b64encode(compact.astype("<f4").tobytes()).decode(),
            "boundary_logits": base64.b64encode(npz["boundary_logits"][:valid].astype("<f4").tobytes()).decode(),
            "expected_boundary": row["word_times"],
            "expected_ctc": row["ctc_word_times"],
            "expected_words": row["words"],
            "settings": {"subsampling_factor": processor.subsampling_factor,
                         "hop_seconds": processor.feature_extractor.hop_length / 16000,
                         "window_frames": processor.word_boundary_window_frames,
                         "penalty": processor.word_boundary_penalty,
                         "min_duration_frames": processor.word_boundary_min_duration_frames},
        })
    pathlib.Path(args.out).write_text(json.dumps({"model": args.model, "cases": cases}, ensure_ascii=False))
    print(f"{len(cases)} cases -> {args.out}")


if __name__ == "__main__":
    main()
