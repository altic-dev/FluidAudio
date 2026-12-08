"""Where the Neural Engine drifts inside one encoder block: each sublayer from the same fp32 input, Core ML fp16 on the
chosen compute units against the fp32 PyTorch module.

ane_drift.py --model nano --clip <reference dump id> --blocks 0 1 8 [--units ane gpu] [--rescale] [--precise]

The input of every block is the fp32 PyTorch encoder's own residual stream, so the numbers are each block's local
error, not the error carried in from earlier blocks. Prints max / mean absolute difference and the reference's
largest magnitude per tap. `--rescale` exports the blocks with `modules.rescale_small_weights` applied, `--precise` with
`modules.Activations.precise`.
"""
import argparse
import copy
import pathlib
import shutil
import sys
import tempfile

import coremltools as ct
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import modules  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parent.parent.parent
UNITS = {"gpu": ct.ComputeUnit.CPU_AND_GPU, "ane": ct.ComputeUnit.CPU_AND_NE, "cpu": ct.ComputeUnit.CPU_ONLY}
TAPS = ["norm_ff1", "ff1", "after_ff1", "norm_att", "q_lin", "q_normed", "q", "k", "scores", "probs", "attn", "after_att", "norm_conv",
        "glu", "dw", "bn_silu", "conv", "after_conv", "norm_ff2", "ff2", "out"]


class BlockTaps(torch.nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x, attn_bias, keep, cos, sin):
        b = self.block
        heads, dim, frames = b.heads, b.head_dim, b.frames
        out = {}
        out["norm_ff1"] = b.norm_ff1(x)
        out["ff1"] = b.ff1(out["norm_ff1"])
        x = x + 0.5 * out["ff1"]
        out["after_ff1"] = x
        h = b.norm_att(x)
        out["norm_att"] = h
        out["q_lin"] = b.q(h)
        out["q_normed"] = b.q_norm(out["q_lin"].view(1, frames, heads, dim))
        q = out["q_normed"].transpose(1, 2)
        k = b.k_norm(b.k(h).view(1, frames, heads, dim)).transpose(1, 2)
        v = b.v(h).view(1, frames, heads, dim).transpose(1, 2)
        q = q * cos + modules.rotate_half(q) * sin
        k = k * cos + modules.rotate_half(k) * sin
        out["q"], out["k"] = q, k
        scores = torch.matmul(q, k.transpose(2, 3)) * (dim**-0.5) + attn_bias
        out["scores"] = scores
        probs = torch.softmax(scores, dim=-1)
        out["probs"] = probs
        attn = torch.matmul(probs, v).transpose(1, 2).reshape(1, frames, heads * dim)
        out["attn"] = b.o(attn)
        x = x + out["attn"]
        out["after_att"] = x
        c = b.norm_conv(x).transpose(1, 2)
        out["norm_conv"] = c
        c = modules.glu(b.pw1(c), dim=1) * keep
        out["glu"] = c
        c = b.dw(c)
        out["dw"] = c
        c = modules.silu(b.bn(c))
        out["bn_silu"] = c
        c = b.pw2(c)
        out["conv"] = c
        x = x + c.transpose(1, 2)
        out["after_conv"] = x
        out["norm_ff2"] = b.norm_ff2(x)
        out["ff2"] = b.ff2(out["norm_ff2"])
        out["out"] = x + 0.5 * out["ff2"]
        return tuple(out[t] for t in TAPS)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="nano")
    parser.add_argument("--clip", default="hf-ja_jp-1744__row_000641")
    parser.add_argument("--blocks", type=int, nargs="+", default=[0, 1, 8])
    parser.add_argument("--units", nargs="+", default=["ane", "gpu"])
    parser.add_argument("--precision", default="fp16", choices=["fp16", "fp32"])
    parser.add_argument("--rescale", action="store_true")
    parser.add_argument("--precise", action="store_true", help="modules.Activations.precise")
    parser.add_argument("--target", type=float, default=16.0, help="rescale target for the largest weight")
    args = parser.parse_args()
    root = REPO / "Datasets" / "cohere-v2-coreml" / args.model
    ckpt = modules.Checkpoint(root / "torch")
    mel_frames = ckpt.window_mel_frames()
    encoder = modules.Encoder(ckpt, mel_frames, []).eval()
    npz = np.load(root / "ref" / f"{args.clip}.npz")
    valid = int(npz["valid_mel_frames"])
    features = torch.zeros(1, mel_frames, npz["features"].shape[-1])
    features[0, : npz["features"].shape[0]] = torch.from_numpy(npz["features"])
    mask = torch.zeros(1, mel_frames)
    mask[0, :valid] = 1
    frames = encoder.frames
    valid_frames = -(-valid // 8)
    with torch.no_grad():
        x, frame_mask = encoder.subsample(features, mask)
        attn_bias = ((1.0 - frame_mask) * modules.MASK_NEG).reshape(1, 1, 1, frames)
        keep = frame_mask.reshape(1, 1, frames)
        inputs = {}
        for index, block in enumerate(encoder.blocks):
            if index in args.blocks:
                inputs[index] = x.clone()
            x = block(x, attn_bias, keep, encoder.cos, encoder.sin)
            if index >= max(args.blocks):
                break
    precision = ct.precision.FLOAT16 if args.precision == "fp16" else ct.precision.FLOAT32
    modules.Activations.precise = args.precise
    work = pathlib.Path(tempfile.mkdtemp(prefix="ane_drift_"))
    try:
        for index in args.blocks:
            module = BlockTaps(encoder.blocks[index]).eval()
            if args.rescale:
                module = copy.deepcopy(module)
                modules.rescale_small_weights(module, target=args.target)
            example = (inputs[index], attn_bias, keep, encoder.cos, encoder.sin)
            with torch.no_grad():
                ref = [t.double().numpy() for t in module(*example)]
                traced = torch.jit.trace(module, example, check_trace=False)
            names = ["x", "attn_bias", "keep", "cos", "sin"]
            mlmodel = ct.convert(
                traced, inputs=[ct.TensorType(n, shape=t.shape, dtype=np.float32) for n, t in zip(names, example)],
                outputs=[ct.TensorType(t) for t in TAPS], convert_to="mlprogram", compute_precision=precision,
                minimum_deployment_target=ct.target.iOS18, skip_model_load=True)
            package = work / f"block{index}.mlpackage"
            mlmodel.save(str(package))
            feed = {n: t.numpy().astype(np.float32) for n, t in zip(names, example)}
            print(f"block {index}: input max {inputs[index].abs().max():.1f}")
            print(f"  {'tap':12s} {'ref max':>9s}" + "".join(f" {u + ' max':>10s} {u + ' mean':>10s}" for u in args.units))
            results = {}
            for unit in args.units:
                model = ct.models.MLModel(str(package), compute_units=UNITS[unit])
                results[unit] = model.predict(feed)
            for tap, r in zip(TAPS, ref):
                line = f"  {tap:12s} {np.abs(r).max():>9.2f}"
                for unit in args.units:
                    ours = np.asarray(results[unit][tap], dtype=np.float64)
                    if tap == "q_normed":
                        d = np.abs(ours[:, :valid_frames] - r[:, :valid_frames])
                    elif tap in ("scores", "probs"):
                        d = np.abs(ours[..., :valid_frames, :valid_frames] - r[..., :valid_frames, :valid_frames])
                    elif ours.ndim == 3 and ours.shape[1] == frames:
                        d = np.abs(ours[:, :valid_frames] - r[:, :valid_frames])
                    elif ours.ndim == 3:
                        d = np.abs(ours[:, :, :valid_frames] - r[:, :, :valid_frames])
                    else:
                        d = np.abs(ours[..., :valid_frames, :] - r[..., :valid_frames, :])
                    line += f" {d.max():>10.3e} {d.mean():>10.3e}"
                print(line, flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
