"""Per-block drift of a Core ML encoder exported with `convert.py --all-taps`, against the Transformers model in fp32.

layers.py --model 2b|nano --taps <folder> --clips clips.jsonl --ids <clip id> ... [--units gpu]

Prints, per block: max and mean absolute difference, the reference's largest magnitude, and the difference relative
to it, so the block where fp16 starts to drift stands out.
"""
import argparse
import json
import pathlib
import sys

import coremltools as ct
import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import parity  # noqa: E402
import reference  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--taps", required=True)
    parser.add_argument("--clips", required=True)
    parser.add_argument("--ids", nargs="+", required=True)
    parser.add_argument("--units", default="gpu", choices=parity.UNITS)
    args = parser.parse_args()
    folder = pathlib.Path(args.taps)
    manifest = json.loads((folder / "cohere_v2.json").read_text())
    model_ml = ct.models.CompiledMLModel(str(folder / manifest["files"]["encoder"]["file"]),
                                         compute_units=parity.UNITS[args.units])
    processor, model = reference.load(args.model)
    rows = {json.loads(line)["id"]: json.loads(line) for line in open(args.clips)}
    mel_frames = manifest["mel_frames"]
    for clip_id in args.ids:
        row = rows[clip_id]
        audio = reference.read_pcm(row["audio"])[row["start_sample"] : row["end_sample"]]
        inputs = processor.apply_transcription_request(audio, language=row["language"])
        features, mask = inputs["input_features"], inputs["attention_mask"]
        valid = int(mask.sum())
        frames = -(-valid // 8)
        padded = np.zeros((1, mel_frames, features.shape[-1]), dtype=np.float32)
        padded[0, : features.shape[1]] = features[0].numpy()
        padded_mask = np.zeros((1, mel_frames), dtype=np.float32)
        padded_mask[0, :valid] = 1
        with torch.inference_mode():
            enc = model.model.encoder(features, attention_mask=mask, output_hidden_states=True)
        out = model_ml.predict({"features": padded, "feature_mask": padded_mask})
        print(f"{clip_id} ({valid} mel frames)")
        print(f"  {'block':>6s} {'max diff':>10s} {'mean diff':>10s} {'ref max':>10s} {'rel':>9s} {'at frame,ch':>12s}")
        blocks = sorted(int(k.split("_")[1]) for k in out if k.startswith("block_"))
        for b in blocks:
            ours = out[f"block_{b}"][0, :frames].astype(np.float64)
            ref = enc.hidden_states[b + 1][0, :frames].double().numpy()
            d = np.abs(ours - ref)
            at = np.unravel_index(np.argmax(d), d.shape)
            print(f"  {b:>6d} {d.max():>10.3e} {d.mean():>10.3e} {np.abs(ref).max():>10.3e} "
                  f"{d.max() / np.abs(ref).max():>9.2e} {str(tuple(int(x) for x in at)):>12s}")
        ours = out["encoder_hidden"][0, :frames].astype(np.float64)
        ref = enc.last_hidden_state[0, :frames].double().numpy()
        d = np.abs(ours - ref)
        print(f"  {'final':>6s} {d.max():>10.3e} {d.mean():>10.3e} {np.abs(ref).max():>10.3e} "
              f"{d.max() / np.abs(ref).max():>9.2e}", flush=True)


if __name__ == "__main__":
    main()
