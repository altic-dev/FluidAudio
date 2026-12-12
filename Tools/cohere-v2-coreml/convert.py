"""Cohere ASR v2 -> Core ML packages for one fixed window (both sizes; everything is read from the exported model).

convert.py --model nano|2b [--encoder fp32|fp16] [--decoder fp16|fp32] [--pieces encoder heads crosskv decoder]

Phone build (Neural Engine), e.g.:
convert.py --model nano --encoder fp16 --decoder fp16 --cuts 6 12 18 --windows 15 35 --rescale --precise \
    --encoder-weights pal6 --runtime-units encoder=ane timing_heads=cpu decoder=ane --out <folder>

- --cuts: the encoder ships as pieces (CohereEncoder1..N) that compile and load one at a time;
- --windows: window lengths the encoder, timing heads and cross KV take as enumerated shapes (one weight copy);
- --rescale / --precise: the two fixes that make the fp16 encoder hold on the Neural Engine (modules.py);
- --encoder-weights / --decoder-weights: int8, int4, palN (k-means table per 16 rows) or palNt (per tensor);
- --runtime-units: the compute units the Swift runtime uses when the caller passes none.

Reads Datasets/cohere-v2-coreml/<model>/torch (from `reference.py export`), writes
Datasets/cohere-v2-coreml/<model>/coreml-e<encoder>-d<decoder>/ with:

- CohereEncoder: features [1, M, mels], feature_mask [1, M] -> encoder_hidden, timestamp_hidden, boundary_hidden
- CohereTimingHeads (always fp32, as in the reference): -> ctc_logits [1, F, classes], boundary_logits [1, M, 2]
- CohereCrossKV: encoder_hidden -> cross_keys [L, H, D, F], cross_values [L, H, F, D]
- CohereDecoderStep: token, position, self_keys/self_values [L, KV, C, D], cross_keys, cross_values, cross_mask
  -> logits [1, vocab] (fp32), new_keys/new_values [L, KV, 1, D]
- cohere_v2.json (the manifest the Swift runtime reads), tokenizer.json, ctc_vocab.json, mel_filters.bin

M = mel frames of a 35 s window, F = encoder frames, C = decoder cache length from the decoder-room rule in
Documentation/ASR/LongAudioMerge.md (prompt + ceil(35 s * 6.5 tokens/s * 1.5), rounded up to 16).
"""
import argparse
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time

import coremltools as ct
import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import modules  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parent.parent.parent
XCODE_ENV = {**os.environ}
if pathlib.Path("/Applications/Xcode-beta6.app").exists():
    XCODE_ENV["DEVELOPER_DIR"] = "/Applications/Xcode-beta6.app/Contents/Developer"
PEAK_TOKENS_PER_SECOND = 6.5
DECODER_HEADROOM = 1.5
MINIMUM_CACHE = 256


def decoder_cache_length(window_seconds, prompt_tokens):
    needed = prompt_tokens + math.ceil(window_seconds * PEAK_TOKENS_PER_SECOND * DECODER_HEADROOM)
    return max(MINIMUM_CACHE, -(-needed // 16) * 16)


def precision_for(precision, fp32_ops):
    if precision == "fp32":
        return ct.precision.FLOAT32
    if not fp32_ops:
        return ct.precision.FLOAT16
    keep = set(fp32_ops)
    return ct.transform.FP16ComputePrecision(op_selector=lambda op: op.op_type not in keep)


def kept_constants(mlmodel, patterns):
    """Names of the weight constants left uncompressed: those matching any of `patterns` (regular expressions), and
    every constant read by an op of type T for a pattern `op:T` (e.g. `op:conv`)."""
    patterns = [p for p in patterns if "=" not in p]
    op_types = {p[3:] for p in patterns if p.startswith("op:")}
    expressions = [re.compile(p) for p in patterns if not p.startswith("op:")]
    kept = set()
    for function in mlmodel._mil_program.functions.values():
        for op in function.operations:
            if op.op_type == "const" and any(e.search(op.name) for e in expressions):
                kept.add(op.name)
            if op.op_type in op_types:
                kept.update(v.op.name for v in op.inputs.values()
                            if hasattr(v, "op") and v.op is not None and v.op.op_type == "const")
    return kept


def bit_overrides(mlmodel, patterns):
    """Weight constants matching a `regex=N` pattern get an N-bit table instead of the global width (16 = fp16)."""
    rules = [(re.compile(p.rsplit("=", 1)[0]), int(p.rsplit("=", 1)[1])) for p in patterns if "=" in p]
    chosen = {}
    for function in mlmodel._mil_program.functions.values():
        for op in function.operations:
            if op.op_type != "const" or op.val.val is None or getattr(op.val.val, "ndim", 0) < 2:
                continue
            for expression, bits in rules:
                if expression.search(op.name):
                    chosen[op.name] = bits
                    break
    return chosen


def small_group_tables(mlmodel, bits, group_size):
    """Weights whose groups of `group_size` rows hold fewer values than a 2^bits table (depthwise convolutions): the
    k-means palettizer gets these wrong at 8 bits (a depthwise conv came out 11% off, against 0.6% at 6 bits)."""
    names = set()
    for function in mlmodel._mil_program.functions.values():
        for op in function.operations:
            if op.op_type != "const" or op.val.val is None or getattr(op.val.val, "ndim", 0) < 2:
                continue
            values = op.val.val
            if values.size >= 2048 and values.size // values.shape[0] * group_size < 2**bits:
                names.add(op.name)
    return names


def gathered_tables(mlmodel):
    """Names of the constants a `gather` reads (the token embedding, which also feeds the tied output projection)."""
    names = set()
    for function in mlmodel._mil_program.functions.values():
        for op in function.operations:
            if op.op_type == "gather" and op.x.op is not None and op.x.op.op_type == "const":
                names.add(op.x.op.name)
    return names


def keep_kmeans_pool_open():
    from coremltools.optimize.coreml._quantization_passes import palettize_weights
    palettize_weights.__del__ = lambda self: None


def compress(mlmodel, weights, keep_patterns=()):
    """fp16 (as converted), int8 (linear, per output channel), int8bN (linear, blocks of N inputs), int4 or int4bN
    (linear, blocks of 32 or N inputs; `regex=8` overrides matching tensors to int8 per-block), palN (k-means
    lookup table of 2^N values per output channel group of 16) or palNt (one table per tensor). Tables read by
    `gather` (the decoder's token embedding) stay fp16: a row lookup from a compressed table unpacks the whole table
    on iPhone."""
    if weights in (None, "fp16", "fp32"):
        return mlmodel
    opt = ct.optimize.coreml
    keep = {name: None for name in gathered_tables(mlmodel) | kept_constants(mlmodel, keep_patterns)}
    if weights.startswith("int8b"):
        config = opt.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_block",
                                             block_size=int(weights[5:]))
        return opt.linear_quantize_weights(mlmodel, opt.OptimizationConfig(global_config=config,
                                                                            op_name_configs=keep))
    if weights == "int8":
        config = opt.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_channel")
        return opt.linear_quantize_weights(mlmodel, opt.OptimizationConfig(global_config=config,
                                                                            op_name_configs=keep))
    if weights == "int4" or weights.startswith("int4b"):
        block_size = 32 if weights == "int4" else int(weights[5:])
        config = opt.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int4", granularity="per_block",
                                             block_size=block_size)
        for name, override in bit_overrides(mlmodel, keep_patterns).items():
            if name in keep:
                continue
            if override >= 16:
                keep[name] = None
            elif override == 8:
                keep[name] = opt.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8",
                                                         granularity="per_block", block_size=block_size)
            elif override == 4:
                keep[name] = config
            else:
                raise ValueError(f"unsupported linear override {override} bits for {name}")
        return opt.linear_quantize_weights(mlmodel, opt.OptimizationConfig(global_config=config,
                                                                            op_name_configs=keep))
    if weights.startswith("pal"):
        spec = re.fullmatch(r"pal(\d+)(t|g(\d+))?", weights)
        per_tensor = spec.group(2) == "t"
        bits = int(spec.group(1))
        group = int(spec.group(3) or 16)
        if not per_tensor:
            keep |= {name: None for name in small_group_tables(mlmodel, bits, group)}
        config = opt.OpPalettizerConfig(mode="kmeans", nbits=bits,
                                        granularity="per_tensor" if per_tensor else "per_grouped_channel",
                                        group_size=0 if per_tensor else group, num_kmeans_workers=os.cpu_count())
        for name, override in bit_overrides(mlmodel, keep_patterns).items():
            if name in keep:
                continue
            if override >= 16 or name in small_group_tables(mlmodel, override, group):
                keep[name] = None
            else:
                keep[name] = opt.OpPalettizerConfig(mode="kmeans", nbits=override, granularity="per_grouped_channel",
                                                    group_size=group, num_kmeans_workers=os.cpu_count())
        keep_kmeans_pool_open()
        return opt.palettize_weights(mlmodel, opt.OptimizationConfig(global_config=config, op_name_configs=keep))
    raise ValueError(f"unknown weight format {weights}")


def export(out, name, module, example, inputs, outputs, precision, keep_package, weights=None, keep_patterns=()):
    start = time.time()
    with torch.no_grad():
        traced = torch.jit.trace(module.eval(), example, check_trace=False)
    mlmodel = ct.convert(traced, inputs=inputs, outputs=outputs, convert_to="mlprogram", compute_precision=precision,
                         minimum_deployment_target=ct.target.iOS18, compute_units=ct.ComputeUnit.CPU_ONLY,
                         skip_model_load=True)
    mlmodel = compress(mlmodel, weights, keep_patterns)
    package = out / f"{name}.mlpackage"
    compiled = out / f"{name}.mlmodelc"
    for path in (package, compiled):
        shutil.rmtree(path, ignore_errors=True)
    mlmodel.save(str(package))
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(package), str(out)], check=True, env=XCODE_ENV,
                   capture_output=True)
    if not keep_package:
        shutil.rmtree(package)
    megabytes = sum(f.stat().st_size for f in compiled.rglob("*") if f.is_file()) / 1e6
    print(f"{name}: {megabytes:.0f} MB in {time.time() - start:.0f} s", flush=True)
    entry = {"file": f"{name}.mlmodelc", "megabytes": round(megabytes, 1)}
    if weights not in (None, "fp16", "fp32"):
        entry["weights"] = weights
    return entry


def calibration_peaks(module, root, mel_frames, count):
    """fp32 output peaks of `module` (an Encoder) over the `count` longest reference clips plus the shortest."""
    rows = [json.loads(line) for line in open(root / "ref" / "summary.jsonl")]
    rows.sort(key=lambda r: r.get("seconds", 0))
    chosen = rows[-count:] + rows[:1] if count else []

    def run():
        for row in chosen:
            npz = np.load(root / "ref" / f"{row['id']}.npz")
            features = torch.zeros(1, mel_frames, npz["features"].shape[-1])
            features[0, : npz["features"].shape[0]] = torch.from_numpy(npz["features"])
            mask = torch.zeros(1, mel_frames)
            mask[0, : int(npz["valid_mel_frames"])] = 1
            module(features, mask)

    return modules.output_peaks(module, run)


def decoder_calibration_peaks(cross_kv, step, root, frames, cache_length, count):
    """fp32 output peaks of the cross KV and decoder step modules, decoding the reference tokens of the `count`
    longest reference clips."""
    rows = [json.loads(line) for line in open(root / "ref" / "summary.jsonl")]
    rows.sort(key=lambda r: len(r.get("tokens", [])))

    def run():
        for row in rows[-count:]:
            npz = np.load(root / "ref" / f"{row['id']}.npz")
            hidden = torch.zeros(1, frames, npz["encoder_hidden"].shape[-1])
            hidden[0, : npz["encoder_hidden"].shape[0]] = torch.from_numpy(npz["encoder_hidden"])
            mask = torch.zeros(1, frames)
            mask[0, : npz["encoder_hidden"].shape[0]] = 1
            keys, values = cross_kv(hidden)
            shape = (len(step.layers), step.kv_heads, cache_length, step.head_dim)
            self_keys, self_values = torch.zeros(shape), torch.zeros(shape)
            sequence = list(npz["prompt"]) + list(npz["tokens"])
            for position, token in enumerate(sequence[: cache_length]):
                _, new_keys, new_values = step(torch.tensor([int(token)], dtype=torch.int32),
                                               torch.tensor([position], dtype=torch.int32), self_keys, self_values,
                                               keys, values, mask)
                self_keys[:, :, position] = new_keys[:, :, 0]
                self_values[:, :, position] = new_values[:, :, 0]

    return modules.output_peaks(torch.nn.ModuleList([cross_kv, step]), run)


def window_shape(seconds, ckpt):
    fe = ckpt.feature_extractor
    mel_frames = round(seconds * fe["sampling_rate"]) // fe["hop_length"] + 1
    return {"seconds": seconds, "mel_frames": mel_frames, "encoder_frames": ckpt.encoder_frames(mel_frames)}


def shape_type(name, shapes, dtype):
    """A fixed input for one window shape, enumerated shapes (largest as default) for several."""
    if len(shapes) == 1:
        return ct.TensorType(name, shape=shapes[0], dtype=dtype)
    return ct.TensorType(name, shape=ct.EnumeratedShapes(shapes=shapes, default=shapes[-1]), dtype=dtype)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--encoder", default="fp32", choices=["fp16", "fp32"], help="encoder precision")
    parser.add_argument("--decoder", default="fp16", choices=["fp16", "fp32"], help="cross KV and decoder precision")
    parser.add_argument("--pieces", nargs="+", default=["encoder", "heads", "crosskv", "decoder"])
    parser.add_argument("--encoder-fp32-ops", nargs="*", default=[])
    parser.add_argument("--decoder-fp32-ops", nargs="*", default=[])
    parser.add_argument("--layers", type=int, default=None, help="encoder blocks to export (per-layer checks only)")
    parser.add_argument("--all-taps", action="store_true", help="encoder with every block's output (drift checks)")
    parser.add_argument("--out", default=None)
    parser.add_argument("--keep-package", action="store_true")
    parser.add_argument("--rescale", action="store_true",
                        help="multiply small weights by a power of two and divide the output again (Neural Engine)")
    parser.add_argument("--decoder-rescale", action="store_true", help="--rescale for the cross KV and decoder step")
    parser.add_argument("--reuse", default=None,
                        help="model folder to copy the pieces not built this time from (files and manifest entries)")
    parser.add_argument("--precise", action="store_true",
                        help="SiLU and sigmoid as x / (1 + exp(-x)) (the Neural Engine's own are coarse)")
    parser.add_argument("--calibration", type=int, default=6,
                        help="reference clips whose fp32 output peaks bound the --rescale scales")
    parser.add_argument("--cuts", type=int, nargs="*", default=None,
                        help="ship the encoder as pieces cut before these blocks (e.g. 6 12 18)")
    parser.add_argument("--windows", type=float, nargs="*", default=None,
                        help="window lengths in seconds the encoder, heads and cross KV take (enumerated shapes)")
    parser.add_argument("--encoder-weights", default=None, help="fp16, int8, int8bN, int4, palN (groups of 16 rows), palNgG (groups of G rows) or palNt")
    parser.add_argument("--encoder-keep", nargs="*", default=[],
                        help="encoder weights left uncompressed: name regular expressions, or op:<type> (e.g. op:conv); "
                             "`regex=N` gives matching weights N-bit tables (16 = fp16)")
    parser.add_argument("--verify-block", type=int, default=16,
                        help="tokens the decoder verify piece checks per call (`--pieces ... verify`)")
    parser.add_argument("--decoder-keep", nargs="*", default=[],
                        help="like --encoder-keep for the cross KV and decoder step; `regex=N` sets N bits there")
    parser.add_argument("--decoder-weights", default=None, help="cross KV and decoder step: fp16, int8, int4, palN")
    parser.add_argument("--heads-weights", default=None, help="timing heads (fp32 compute): int8 or palN")
    parser.add_argument("--heads-precision", default="fp32", choices=["fp16", "fp32"])
    parser.add_argument("--front-chunk", type=int, default=None,
                        help="with --cuts: ship the subsampler as its own fixed-shape model (CohereSubsampler) that "
                             "makes this many encoder frames per call from 8 x (N + 2) feature frames (one frame of "
                             "context each side); the first piece then takes hidden_in like the others")
    parser.add_argument("--omit", nargs="*", default=[], choices=["decoder_step", "decoder_verify", "timing_heads"],
                        help="manifest entries not carried over from --reuse")
    parser.add_argument("--front-precision", default=None, choices=["fp16", "fp32"],
                        help="precision of a subsampler-only first piece (--cuts 0 ...), default --encoder")
    parser.add_argument("--runtime-units", nargs="*", default=[],
                        help="piece=units defaults written to the manifest, e.g. encoder=ane timing_heads=cpu")
    args = parser.parse_args()

    root = REPO / "Datasets" / "cohere-v2-coreml" / args.model
    out = pathlib.Path(args.out) if args.out else root / f"coreml-e{args.encoder}-d{args.decoder}"
    out.mkdir(parents=True, exist_ok=True)
    ckpt = modules.Checkpoint(root / "torch")
    cfg, enc_cfg, dec_cfg = ckpt.config, ckpt.encoder_config, ckpt.decoder_config
    fe = ckpt.feature_extractor
    mel_frames = ckpt.window_mel_frames()
    frames = ckpt.encoder_frames(mel_frames)
    mels = enc_cfg["num_mel_bins"]
    hidden = enc_cfg["hidden_size"]
    taps = [cfg["word_timestamp_layer"], cfg["word_boundary_layer"]]
    prompt_template = ckpt.processor["prompt_template"]
    cache_length = decoder_cache_length(fe["max_audio_clip_s"], len(prompt_template))
    layers, heads = dec_cfg["num_hidden_layers"], dec_cfg["num_attention_heads"]
    kv_heads, head_dim = dec_cfg["num_key_value_heads"], dec_cfg["head_dim"]
    dtypes = {"fp16": np.float16, "fp32": np.float32}
    activation = dtypes[args.encoder]
    decoder_activation = dtypes[args.decoder]
    manifest_path = out / "cohere_v2.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"files": {}}
    print(f"{args.model}: {mel_frames} mel frames -> {frames} encoder frames, cache {cache_length}", flush=True)

    windows = [window_shape(w, ckpt) for w in sorted(args.windows or [fe["max_audio_clip_s"]])]
    assert windows[-1]["mel_frames"] == mel_frames, "the largest window must be the model's own"
    mel_shapes = [(1, w["mel_frames"], mels) for w in windows]
    mask_shapes = [(1, w["mel_frames"]) for w in windows]
    hidden_shapes = [(1, w["encoder_frames"], hidden) for w in windows]
    frame_mask_shapes = [(1, w["encoder_frames"]) for w in windows]

    modules.Activations.precise = args.precise
    modules.Shapes.enumerated = len(windows) > 1
    if "encoder" in args.pieces and args.cuts is not None:
        encoder = modules.Encoder(ckpt, mel_frames, taps)
        if args.rescale:
            modules.rescale_small_weights(encoder, peaks=calibration_peaks(encoder, root, mel_frames, args.calibration))
        bounds = [0] + sorted(args.cuts) + [enc_cfg["num_hidden_layers"]]
        names = dict(zip(taps, ("timestamp_hidden", "boundary_hidden")))
        manifest["files"].pop("encoder", None)
        manifest["files"]["encoder_pieces"] = []
        chunk = args.front_chunk
        if chunk:
            chunk_mel = 8 * (chunk + 2)
            subsampler = modules.EncoderPiece(encoder, 0, 0, [], subsample=True)
            entry = export(out, "CohereSubsampler", subsampler,
                           (torch.randn(1, chunk_mel, mels), torch.ones(1, chunk_mel)),
                           [ct.TensorType("features", shape=(1, chunk_mel, mels), dtype=np.float32),
                            ct.TensorType("feature_mask", shape=(1, chunk_mel), dtype=np.float32)],
                           [ct.TensorType("hidden_out", dtype=activation)],
                           precision_for(args.encoder, args.encoder_fp32_ops), args.keep_package, args.encoder_weights,
                           args.encoder_keep)
            entry["frames"] = chunk
            entry["context"] = 1
            manifest["files"]["subsampler"] = entry
        for index, (first, last) in enumerate(zip(bounds, bounds[1:]), start=1):
            subsamples = index == 1 and not chunk
            piece = modules.EncoderPiece(encoder, first, last, taps, subsample=subsamples)
            is_last = last == bounds[-1]
            outputs = [ct.TensorType("encoder_hidden" if is_last else "hidden_out", dtype=activation)]
            outputs += [ct.TensorType(names[t], dtype=activation) for t in piece.tap_layers]
            if subsamples:
                inputs = [shape_type("features", mel_shapes, np.float32),
                          shape_type("feature_mask", mask_shapes, np.float32)]
                example = (torch.randn(1, mel_frames, mels), torch.ones(1, mel_frames))
            else:
                inputs = [shape_type("hidden_in", hidden_shapes, activation),
                          shape_type("frame_mask", frame_mask_shapes, np.float32)]
                example = (torch.randn(1, frames, hidden), torch.ones(1, frames))
            front_only = index == 1 and last == 0
            precision = args.front_precision if front_only and args.front_precision else args.encoder
            entry = export(out, f"CohereEncoder{index}", piece, example, inputs, outputs,
                           precision_for(precision, args.encoder_fp32_ops), args.keep_package, args.encoder_weights,
                           args.encoder_keep)
            if precision != args.encoder:
                entry["precision"] = precision
            entry["blocks"] = [first, last]
            manifest["files"]["encoder_pieces"].append(entry)
    elif "encoder" in args.pieces:
        count = args.layers or enc_cfg["num_hidden_layers"]
        if args.all_taps:
            encoder = modules.Encoder(ckpt, mel_frames, range(count), layers=count)
            outputs = [ct.TensorType("encoder_hidden", dtype=activation)]
            outputs += [ct.TensorType(f"block_{i}", dtype=activation) for i in range(count)]
        else:
            encoder = modules.Encoder(ckpt, mel_frames, taps, layers=args.layers)
            outputs = [ct.TensorType("encoder_hidden", dtype=activation)]
            outputs += [ct.TensorType(name, dtype=activation)
                        for name, layer in zip(("timestamp_hidden", "boundary_hidden"), taps) if layer < count]
        if args.rescale:
            modules.rescale_small_weights(encoder, peaks=calibration_peaks(encoder, root, mel_frames, args.calibration))
        manifest["files"]["encoder"] = export(
            out, "CohereEncoderTaps" if args.all_taps else "CohereEncoder", encoder, (torch.randn(1, mel_frames, mels), torch.ones(1, mel_frames)),
            [ct.TensorType("features", shape=(1, mel_frames, mels), dtype=np.float32),
             ct.TensorType("feature_mask", shape=(1, mel_frames), dtype=np.float32)],
            outputs, precision_for(args.encoder, args.encoder_fp32_ops), args.keep_package, args.encoder_weights,
            args.encoder_keep)
    if "heads" in args.pieces:
        heads_module = modules.TimingHeads(ckpt, mel_frames)
        manifest["files"]["timing_heads"] = export(
            out, "CohereTimingHeads", heads_module,
            (torch.randn(1, frames, hidden), torch.randn(1, frames, hidden), torch.randn(1, mel_frames, mels),
             torch.ones(1, mel_frames)),
            [shape_type("timestamp_hidden", hidden_shapes, activation),
             shape_type("boundary_hidden", hidden_shapes, activation),
             shape_type("features", mel_shapes, np.float32),
             shape_type("feature_mask", mask_shapes, np.float32)],
            [ct.TensorType("ctc_logits", dtype=np.float32), ct.TensorType("boundary_logits", dtype=np.float32)],
            precision_for(args.heads_precision, []), args.keep_package, args.heads_weights)
    cross_module = modules.CrossKV(ckpt, frames)
    step_module = modules.DecoderStep(ckpt, cache_length, frames)
    verify_module = modules.DecoderVerify(ckpt, cache_length, frames, args.verify_block)
    if args.decoder_rescale and ("crosskv" in args.pieces or "decoder" in args.pieces or "verify" in args.pieces):
        peaks = decoder_calibration_peaks(cross_module, step_module, root, frames, cache_length, args.calibration)
        modules.rescale_small_weights(cross_module, peaks=peaks)
        modules.rescale_small_weights(step_module, peaks=peaks)
        modules.rescale_small_weights(verify_module, peaks=peaks)
        manifest["decoder_rescaled"] = True
    if "crosskv" in args.pieces:
        manifest["files"]["cross_kv"] = export(
            out, "CohereCrossKV", cross_module, (torch.randn(1, frames, hidden),),
            [shape_type("encoder_hidden", hidden_shapes, activation)],
            [ct.TensorType("cross_keys", dtype=decoder_activation),
             ct.TensorType("cross_values", dtype=decoder_activation)],
            precision_for(args.decoder, args.decoder_fp32_ops), args.keep_package, args.decoder_weights,
            args.decoder_keep)
    if "decoder" in args.pieces:
        cache = (layers, kv_heads, cache_length, head_dim)
        example = (torch.tensor([5], dtype=torch.int32), torch.tensor([3], dtype=torch.int32), torch.randn(cache),
                   torch.randn(cache), torch.randn(layers, heads, head_dim, frames),
                   torch.randn(layers, heads, frames, head_dim), torch.ones(1, frames))
        manifest["files"]["decoder_step"] = export(
            out, "CohereDecoderStep", step_module, example,
            [ct.TensorType("token", shape=(1,), dtype=np.int32), ct.TensorType("position", shape=(1,), dtype=np.int32),
             ct.TensorType("self_keys", shape=cache, dtype=decoder_activation),
             ct.TensorType("self_values", shape=cache, dtype=decoder_activation),
             ct.TensorType("cross_keys", shape=(layers, heads, head_dim, frames), dtype=decoder_activation),
             ct.TensorType("cross_values", shape=(layers, heads, frames, head_dim), dtype=decoder_activation),
             ct.TensorType("cross_mask", shape=(1, frames), dtype=np.float32)],
            [ct.TensorType("logits", dtype=np.float32), ct.TensorType("new_keys", dtype=decoder_activation),
             ct.TensorType("new_values", dtype=decoder_activation)],
            precision_for(args.decoder, args.decoder_fp32_ops), args.keep_package, args.decoder_weights,
            args.decoder_keep)
    if "verify" in args.pieces:
        cache = (layers, kv_heads, cache_length, head_dim)
        block = args.verify_block
        example = (torch.arange(block, dtype=torch.int32) + 5, torch.tensor([3], dtype=torch.int32),
                   torch.randn(cache), torch.randn(cache), torch.randn(layers, heads, head_dim, frames),
                   torch.randn(layers, heads, frames, head_dim), torch.ones(1, frames))
        entry = export(
            out, "CohereDecoderVerify", verify_module, example,
            [ct.TensorType("tokens", shape=(block,), dtype=np.int32),
             ct.TensorType("position", shape=(1,), dtype=np.int32),
             ct.TensorType("self_keys", shape=cache, dtype=decoder_activation),
             ct.TensorType("self_values", shape=cache, dtype=decoder_activation),
             ct.TensorType("cross_keys", shape=(layers, heads, head_dim, frames), dtype=decoder_activation),
             ct.TensorType("cross_values", shape=(layers, heads, frames, head_dim), dtype=decoder_activation),
             ct.TensorType("cross_mask", shape=(1, frames), dtype=np.float32)],
            [ct.TensorType("logits", dtype=np.float32), ct.TensorType("new_keys", dtype=decoder_activation),
             ct.TensorType("new_values", dtype=decoder_activation)],
            precision_for(args.decoder, args.decoder_fp32_ops), args.keep_package, args.decoder_weights,
            args.decoder_keep)
        entry["block"] = block
        manifest["files"]["decoder_verify"] = entry

    if args.reuse:
        reuse = pathlib.Path(args.reuse)
        reused = json.loads((reuse / "cohere_v2.json").read_text())["files"]
        if "encoder" not in args.pieces:
            for key in ("encoder", "encoder_pieces", "subsampler"):
                if key not in reused:
                    continue
                manifest["files"][key] = reused[key]
                for entry in reused[key] if key == "encoder_pieces" else [reused[key]]:
                    target = out / entry["file"]
                    shutil.rmtree(target, ignore_errors=True)
                    shutil.copytree(reuse / entry["file"], target)
        for key, piece in (("timing_heads", "heads"), ("cross_kv", "crosskv"), ("decoder_step", "decoder"),
                           ("decoder_verify", "verify")):
            if piece in args.pieces or key not in reused or key in args.omit:
                continue
            manifest["files"][key] = reused[key]
            target = out / reused[key]["file"]
            shutil.rmtree(target, ignore_errors=True)
            shutil.copytree(reuse / reused[key]["file"], target)
    torch_dir = root / "torch"
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "ctc_vocab.json",
                 "mel_filters.bin"):
        shutil.copyfile(torch_dir / name, out / name)
    tokenizer = json.loads((torch_dir / "tokenizer.json").read_text())
    vocab = tokenizer["model"]["vocab"]
    added = {t["content"]: t["id"] for t in tokenizer.get("added_tokens", [])}
    token_id = lambda piece: added.get(piece, vocab.get(piece))  # noqa: E731
    slots = ckpt.processor["prompt_slots"]
    manifest.update({
        "format": 1,
        "model_id": json.loads((torch_dir / "config.json").read_text()).get("_name_or_path") or args.model,
        "size": args.model,
        "precision": {"encoder": args.encoder, "timing_heads": args.heads_precision, "decoder": args.decoder},
        "encoder_fp32_ops": args.encoder_fp32_ops,
        "decoder_fp32_ops": args.decoder_fp32_ops,
        "sample_rate": fe["sampling_rate"],
        "window_seconds": fe["max_audio_clip_s"],
        "mel": {"n_fft": fe["n_fft"], "win_length": fe["win_length"], "hop_length": fe["hop_length"],
                "mels": fe["feature_size"], "preemphasis": fe["preemphasis"], "dither": fe["dither"],
                "log_guard": 2.0**-24, "normalize_epsilon": 1e-5, "filters": "mel_filters.bin"},
        "mel_frames": mel_frames,
        "encoder_frames": frames,
        "windows": windows,
        "subsampling_factor": enc_cfg["subsampling_factor"],
        "decoder": {"layers": layers, "heads": heads, "kv_heads": kv_heads, "head_dim": head_dim,
                    "cache_length": cache_length, "vocab_size": dec_cfg["vocab_size"]},
        "tokens": {"eos": cfg["eos_token_id"], "pad": cfg["pad_token_id"], "bos": cfg["bos_token_id"],
                   "prompt_template": [token_id(p) if "{" not in p else p for p in prompt_template],
                   "languages": {lang: token_id(f"<|{lang}|>") for lang in slots["language"]["values"]}
                   | {"auto": token_id(f"<|{slots['language']['auto']}|>")},
                   "transcript_modes": {mode: token_id(f"<|{mode}|>") for mode in slots["transcript_mode"]["values"]}},
        "timing": {"timestamp_layer": taps[0], "boundary_layer": taps[1],
                   "ctc_classes": cfg["word_timestamp_vocab_size"], "blank": cfg["word_timestamp_vocab_size"] - 1,
                   "ctc_vocab": "ctc_vocab.json",
                   "boundary_window_frames": ckpt.processor["word_boundary_window_frames"],
                   "boundary_penalty": ckpt.processor["word_boundary_penalty"],
                   "boundary_min_duration_frames": ckpt.processor["word_boundary_min_duration_frames"]},
        "tokenizer": "tokenizer.json",
    })
    if args.runtime_units:
        manifest["compute_units"] = dict(pair.split("=", 1) for pair in args.runtime_units)
    if args.rescale:
        manifest["encoder_rescaled"] = True
    if args.precise:
        manifest["precise_activations"] = True
    manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(f"manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
