import argparse, json, re, struct
from pathlib import Path

import numpy as np
from coremltools.libmilstoragepython import _BlobStorageReader

MAGIC = 0x42555350
SILU = 1
LAYERS = ["encoder_convs_0", "encoder_convs_1", "encoder_convs_2", "encoder_convs_3", "encoder_convs_4",
          "encoder_sub_linear_layer"]
BLOB = r"tensor<(\w+), \[([\d, ]+)\]>\(BLOBFILE\(path = string\(\"[^\"]+\"\), offset = uint64\((\d+)\)\)\)"
NAMED_BLOB = r"(\w+) = " + BLOB


def shape(text):
    return [int(s) for s in text.split(",")]


def read(reader, dtype, offset):
    if dtype == "fp16":
        return np.asarray(reader.read_fp16_data(offset)).view(np.float16).astype(np.float32)
    if dtype == "uint6":
        return np.asarray(reader.read_uint6_data(offset), dtype=np.int64)
    raise ValueError(f"unsupported blob type {dtype}")


def dense_from_lut(indices, lut):
    if lut.ndim != indices.ndim + 2 or lut.shape[-1] != 1:
        raise ValueError(f"lut {lut.shape} is not a scalar table for indices {indices.shape}")
    groups = lut.shape[:indices.ndim]
    axes = np.meshgrid(*[np.arange(n) // -(-n // g) for n, g in zip(indices.shape, groups)], indexing="ij", sparse=True)
    return lut[tuple(axes) + (indices, 0)]


def weights(model):
    reader = _BlobStorageReader(str(model / "weights" / "weight.bin"))
    tensors = {}
    for line in (model / "model.mil").read_text().splitlines():
        name = re.search(r'\[name = string\("([^"]+)"\)', line)
        if not name:
            continue
        name = name.group(1)
        if "constexpr_lut_to_dense" in line:
            blobs = {key: rest for key, *rest in re.findall(NAMED_BLOB, line)}
            (idx_type, idx_shape, idx_off), (lut_type, lut_shape, lut_off) = blobs["indices"], blobs["lut"]
            indices = read(reader, idx_type, int(idx_off)).reshape(shape(idx_shape))
            lut = read(reader, lut_type, int(lut_off)).reshape(shape(lut_shape))
            tensors[name.removesuffix("_palettized")] = dense_from_lut(indices, lut)
        elif "BLOBFILE" in line:
            dtype, dims, off = re.findall(BLOB, line)[0]
            tensors[name] = read(reader, dtype, int(off)).reshape(shape(dims))
    out = {}
    for layer in LAYERS:
        out[f"{layer}.w"] = tensors[f"{layer}_weight_to_fp16"].astype(np.float16).astype(np.float32)
        out[f"{layer}.b"] = tensors[f"{layer}_bias_to_fp16"].astype(np.float32)
    return out


def output_scale(model):
    mil = (model / "model.mil").read_text()
    factor = re.search(r"> hidden_out = mul\(x = \w+, y = (\w+)\)", mil).group(1)
    value = re.search(rf"\b{factor} = const\(\)\[name = [^\]]+, val = fp(?:16|32)\(([^)]+)\)\]", mil).group(1)
    return float.fromhex(value)


def write_bin(w, path, scale):
    channels = w["encoder_convs_0.w"].shape[0]
    hidden, flat = w["encoder_sub_linear_layer.w"].shape
    mels = 8 * flat // channels
    scale_bits = struct.unpack("<I", struct.pack("<f", scale))[0]
    with open(path, "wb") as f:
        f.write(struct.pack("<9I", MAGIC, 2, mels, channels, flat, hidden, SILU, scale_bits, 1))
        for layer in LAYERS:
            for key in ("w", "b"):
                f.write(np.ascontiguousarray(w[f"{layer}.{key}"], dtype="<f4").tobytes())


def conv(x, w, b, stride, groups, pad):
    c_out, c_in_g, kh, kw = w.shape
    _, h, wd = x.shape
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    ho = (h + 2 * pad - kh) // stride + 1
    wo = (wd + 2 * pad - kw) // stride + 1
    out = np.zeros((c_out, ho, wo), np.float32)
    per_group = c_out // groups
    for g in range(groups):
        xs = xp[g * c_in_g:(g + 1) * c_in_g]
        for dy in range(kh):
            for dx in range(kw):
                patch = xs[:, dy:dy + stride * ho:stride, dx:dx + stride * wo:stride]
                ws = w[g * per_group:(g + 1) * per_group, :, dy, dx]
                out[g * per_group:(g + 1) * per_group] += np.einsum("oc,chw->ohw", ws, patch)
    return out + b[:, None, None]


def silu(x):
    return x / (1 + np.exp(np.minimum(-x, 11)))


def reference(features, valid, w, scale):
    frames = features.shape[0]
    halved = lambda n: (n + 1) // 2
    lengths = [halved(valid), halved(halved(valid)), halved(halved(halved(valid)))]

    def mask(x, length):
        return x * (np.arange(x.shape[1]) < length).astype(np.float32)[None, :, None]

    x = features.astype(np.float16).astype(np.float32) * (np.arange(frames) < valid)[:, None]
    x = x[None]
    x = silu(mask(conv(x, w["encoder_convs_0.w"], w["encoder_convs_0.b"], 2, 1, 1), lengths[0]))
    x = mask(conv(x, w["encoder_convs_1.w"], w["encoder_convs_1.b"], 2, x.shape[0], 1), lengths[1])
    x = silu(mask(conv(x, w["encoder_convs_2.w"], w["encoder_convs_2.b"], 1, 1, 0), lengths[1]))
    x = mask(conv(x, w["encoder_convs_3.w"], w["encoder_convs_3.b"], 2, x.shape[0], 1), lengths[2])
    x = silu(mask(conv(x, w["encoder_convs_4.w"], w["encoder_convs_4.b"], 1, 1, 0), lengths[2]))
    flat = x.transpose(1, 0, 2).reshape(x.shape[1], -1)
    return (flat @ w["encoder_sub_linear_layer.w"].T + w["encoder_sub_linear_layer.b"]) * scale


def check(model, valid, seed):
    import coremltools as ct
    compiled = ct.models.CompiledMLModel(str(model), compute_units=ct.ComputeUnit.CPU_ONLY)
    mil = (model / "model.mil").read_text()
    frames = int(re.search(r"tensor<fp32, \[1, (\d+), (\d+)\]> features", mil).group(1))
    mels = int(re.search(r"tensor<fp32, \[1, (\d+), (\d+)\]> features", mil).group(2))
    rng = np.random.default_rng(seed)
    features = rng.standard_normal((frames, mels)).astype(np.float32)
    valid = min(valid, frames)
    feature_mask = (np.arange(frames) < valid).astype(np.float32)[None]
    expected = np.asarray(compiled.predict({"features": features[None], "feature_mask": feature_mask})["hidden_out"],
                          np.float32)[0]
    ours = reference(features, valid, weights(model), output_scale(model))
    diff = np.abs(expected - ours)
    print(json.dumps({"frames": frames, "valid": valid, "max_diff": float(diff.max()),
                      "mean_diff": float(diff.mean()), "mean_abs": float(np.abs(expected).mean())}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--check", type=int, nargs="*", metavar="VALID")
    a = ap.parse_args()
    if a.out:
        write_bin(weights(a.model), a.out, output_scale(a.model))
        print(a.out, a.out.stat().st_size)
    for seed, valid in enumerate(a.check or []):
        check(a.model, valid, seed)


if __name__ == "__main__":
    main()
