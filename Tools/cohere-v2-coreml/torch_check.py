"""Check modules.py (fixed 35 s shapes, masks) against the Transformers model in fp32 on real clips.

torch_check.py --model nano|2b --clips clips.jsonl --ids <clip id> ...
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import modules  # noqa: E402
import reference  # noqa: E402


def diff(name, a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    d = np.abs(a - b)
    print(f"  {name:22s} max {d.max():.3e} mean {d.mean():.3e} (ref max {np.abs(b).max():.3e})", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--clips", required=True)
    parser.add_argument("--ids", nargs="+", required=True)
    args = parser.parse_args()
    root = reference.REPO / "Datasets" / "cohere-v2-coreml" / args.model
    ckpt = modules.Checkpoint(root / "torch")
    processor, model = reference.load(args.model)
    mel_frames = ckpt.window_mel_frames()
    frames = ckpt.encoder_frames(mel_frames)
    taps = [ckpt.config["word_timestamp_layer"], ckpt.config["word_boundary_layer"]]
    encoder = modules.Encoder(ckpt, mel_frames, taps).eval()
    heads = modules.TimingHeads(ckpt, mel_frames).eval()
    cross = modules.CrossKV(ckpt, frames).eval()
    cache_length = 352
    step = modules.DecoderStep(ckpt, cache_length, frames).eval()
    rows = {json.loads(line)["id"]: json.loads(line) for line in open(args.clips)}
    for clip_id in args.ids:
        row = rows[clip_id]
        audio = reference.read_pcm(row["audio"])[row["start_sample"] : row["end_sample"]]
        inputs = processor.apply_transcription_request(audio, language=row["language"])
        features, mask = inputs["input_features"], inputs["attention_mask"]
        valid = int(mask.sum())
        valid_frames = -(-valid // 8)
        padded = torch.zeros(1, mel_frames, features.shape[-1])
        padded[:, : features.shape[1]] = features
        padded_mask = torch.zeros(1, mel_frames)
        padded_mask[:, :valid] = 1
        print(f"{clip_id}: {valid} mel frames", flush=True)
        with torch.inference_mode():
            enc = model.model.encoder(features, attention_mask=mask, output_hidden_states=True)
            ref_ctc = model._word_timestamp_logits(enc.hidden_states)
            ref_boundary = model._word_boundary_logits(enc, features, mask)
            hidden, ts_hidden, wb_hidden = encoder(padded, padded_mask)
            diff("encoder_hidden", hidden[0, :valid_frames], enc.last_hidden_state[0, :valid_frames])
            diff(f"block_{taps[0]}", ts_hidden[0, :valid_frames], enc.hidden_states[taps[0] + 1][0, :valid_frames])
            diff(f"block_{taps[1]}", wb_hidden[0, :valid_frames], enc.hidden_states[taps[1] + 1][0, :valid_frames])
            ctc, boundary = heads(ts_hidden, wb_hidden, padded, padded_mask)
            diff("ctc_logits", ctc[0, :valid_frames], ref_ctc[0, :valid_frames])
            diff("boundary_logits", boundary[0, :valid], ref_boundary[0, :valid])
            gen = model.generate(**inputs, output_logits=True, return_dict_in_generate=True, max_new_tokens=300)
            prompt = inputs["decoder_input_ids"][0].tolist()
            tokens = gen.sequences[0].tolist()
            keys, values = cross(hidden)
            cross_mask = torch.zeros(1, frames)
            cross_mask[:, :valid_frames] = 1
            layers = ckpt.decoder_config["num_hidden_layers"]
            kv, dim = ckpt.decoder_config["num_key_value_heads"], ckpt.decoder_config["head_dim"]
            cache_k = torch.zeros(layers, kv, cache_length, dim)
            cache_v = torch.zeros(layers, kv, cache_length, dim)
            worst = 0.0
            agree = 0
            for position in range(len(tokens) - 1):
                logits, nk, nv = step(torch.tensor([tokens[position]], dtype=torch.int32),
                                      torch.tensor([position], dtype=torch.int32), cache_k, cache_v, keys, values,
                                      cross_mask)
                cache_k[:, :, position] = nk[:, :, 0]
                cache_v[:, :, position] = nv[:, :, 0]
                if position >= len(prompt) - 1:
                    ref = gen.logits[position - len(prompt) + 1][0]
                    worst = max(worst, (logits[0] - ref).abs().max().item())
                    agree += int(logits[0].argmax() == ref.argmax())
            steps = len(tokens) - len(prompt)
            print(f"  decoder steps {steps}: argmax agree {agree}/{steps}, max logit diff {worst:.3e}", flush=True)


if __name__ == "__main__":
    main()
