"""Cohere ASR v2 as fixed-shape, traceable pieces for Core ML.

Same maths as transformers' `CohereAsrV2ForConditionalGeneration` (cohere_asr_v2/modeling_cohere_asr_v2.py), rewritten
for one fixed window so Core ML gets static shapes:

- `Encoder`: masked features -> encoder output plus the two block outputs the timing heads read.
- `TimingHeads`: the word timestamp (CTC) head and the word boundary head, fp32 in the reference, fp32 here.
- `CrossKV`: encoder output -> cross-attention keys and values of every decoder layer, once per window.
- `DecoderStep`: one token through the decoder with a self-attention cache the caller owns.

Everything is read from the exported config and state dict (`reference.py export`), so both sizes share this file.
"""
import json
import math
import pathlib

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

MASK_NEG = -1e4
EXP_LIMIT = 11.0


class Shapes:
    """`enumerated`: the graphs take several window lengths, so lengths are read from the inputs. Off for one fixed
    window, where coremltools cannot convert lengths read from a fixed-shape input."""

    enumerated = False


def frames_of(x, fixed):
    return x.shape[1] if Shapes.enumerated else fixed


class Activations:
    """SiLU and sigmoid as traced into the graph. `precise` writes them as x / (1 + exp(-x)): the Neural Engine's own
    sigmoid is a coarse table (mean error 5e-3 after a projection, against 1e-4 for this form); exp(-x) is clamped so
    it stays finite in fp16. Off for the Mac builds, which match PyTorch with the plain ops."""

    precise = False


def silu(x):
    if Activations.precise:
        return x / (1.0 + torch.exp(torch.clamp(-x, max=EXP_LIMIT)))
    return F.silu(x)


def sigmoid(x):
    if Activations.precise:
        return 1.0 / (1.0 + torch.exp(torch.clamp(-x, max=EXP_LIMIT)))
    return torch.sigmoid(x)


def glu(x, dim):
    first, second = x.chunk(2, dim=dim)
    if Activations.precise:
        return first * sigmoid(second)
    return F.glu(x, dim=dim)


class Checkpoint:
    def __init__(self, folder):
        folder = pathlib.Path(folder)
        self.folder = folder
        self.config = json.loads((folder / "config.json").read_text())
        self.processor = json.loads((folder / "processor_config.json").read_text())
        self.state = {k: v.float() for k, v in load_file(str(folder / "model.safetensors")).items()}
        self.encoder_config = self.config["encoder_config"]
        self.decoder_config = self.config["decoder_config"]

    def __getitem__(self, name):
        return self.state[name]

    @property
    def feature_extractor(self):
        return self.processor["feature_extractor"]

    def window_mel_frames(self):
        fe = self.feature_extractor
        samples = round(fe["max_audio_clip_s"] * fe["sampling_rate"])
        return samples // fe["hop_length"] + 1

    def encoder_frames(self, mel_frames):
        return subsampled_length(mel_frames, self.encoder_config)


def subsampled_length(length, encoder_config):
    kernel = encoder_config["subsampling_conv_kernel_size"]
    stride = encoder_config["subsampling_conv_stride"]
    padding = (kernel - 1) // 2
    for _ in range(int(math.log2(encoder_config["subsampling_factor"]))):
        length = (length + 2 * padding - kernel) // stride + 1
    return length


def linear(ckpt, prefix, bias=None):
    weight = ckpt[f"{prefix}.weight"]
    if weight.dim() == 3:
        weight = weight[:, :, 0]
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=f"{prefix}.bias" in ckpt.state if bias is None else bias)
    with torch.no_grad():
        layer.weight.copy_(weight)
        if layer.bias is not None:
            layer.bias.copy_(ckpt[f"{prefix}.bias"])
    return layer


def conv1d(ckpt, prefix, **kwargs):
    weight = ckpt[f"{prefix}.weight"]
    layer = nn.Conv1d(weight.shape[1] * kwargs.get("groups", 1), weight.shape[0], weight.shape[2], **kwargs)
    with torch.no_grad():
        layer.weight.copy_(weight)
        layer.bias.copy_(ckpt[f"{prefix}.bias"])
    return layer


class Rescaled(nn.Module):
    """A linear or 1-D convolution with its weights (and bias) multiplied by a power of two and its output divided by
    it again. Same maths; it keeps the Neural Engine's fp16 products away from the small magnitudes where it loses
    precision (a projection with weights around 0.002 comes out 1-2% wrong there, against 0.1% on the GPU)."""

    def __init__(self, layer, scale):
        super().__init__()
        with torch.no_grad():
            layer.weight.mul_(scale)
            if layer.bias is not None:
                layer.bias.mul_(scale)
        self.layer = layer
        self.inverse = 1.0 / scale

    def forward(self, x):
        return self.layer(x) * self.inverse


def output_peaks(module, run):
    """Largest output magnitude of every nn.Linear and nn.Conv1d below `module` while `run()` runs it (fp32)."""
    peaks, hooks = {}, []
    for layer in module.modules():
        if isinstance(layer, (nn.Linear, nn.Conv1d)):
            def hook(layer, _inputs, output):
                peaks[layer] = max(peaks.get(layer, 0.0), float(output.detach().abs().max()))
            hooks.append(layer.register_forward_hook(hook))
    with torch.no_grad():
        run()
    for handle in hooks:
        handle.remove()
    return peaks


def rescale_small_weights(module, target=16.0, minimum_exponent=2, peaks=None, ceiling=4096.0):
    """Wraps every nn.Linear and nn.Conv1d below `module` whose largest weight is under target / 2^minimum_exponent
    in `Rescaled`, scaled so its largest weight lands in (target / 2, target]. With `peaks` (from `output_peaks`), the
    scale is also kept low enough that the scaled output stays under `ceiling`, far from the fp16 limit. Returns the
    number wrapped."""
    wrapped = 0
    for name, child in list(module.named_children()):
        if isinstance(child, (nn.Linear, nn.Conv1d)):
            exponent = math.floor(math.log2(target / float(child.weight.abs().max())))
            if peaks is not None and peaks.get(child):
                exponent = min(exponent, math.floor(math.log2(ceiling / peaks[child])))
            if exponent >= minimum_exponent:
                setattr(module, name, Rescaled(child, 2.0**exponent))
                wrapped += 1
        elif not isinstance(child, Rescaled):
            wrapped += rescale_small_weights(child, target, minimum_exponent, peaks, ceiling)
    return wrapped


class RMSNorm(nn.Module):
    """RMSNorm that cannot overflow or underflow in fp16: the row is first divided by its largest magnitude, which
    cancels in x / rms(x). The checkpoint's epsilon (2.4e-10) is below what that changes."""

    def __init__(self, weight):
        super().__init__()
        self.weight = nn.Parameter(weight.clone(), requires_grad=False)

    def forward(self, x):
        peak = torch.clamp(x.abs().amax(-1, keepdim=True), min=1e-4)
        scaled = x / peak
        mean_square = torch.clamp((scaled * scaled).mean(-1, keepdim=True), min=1e-7)
        return self.weight * (scaled * torch.rsqrt(mean_square))


def rotate_half(x):
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def rope_table(positions, head_dim, theta):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
    freqs = torch.arange(positions, dtype=torch.float64)[:, None] * inv_freq[None]
    angles = torch.cat((freqs, freqs), dim=-1).float()
    return angles.cos(), angles.sin()


class SwiGLU(nn.Module):
    def __init__(self, ckpt, prefix):
        super().__init__()
        self.gate = linear(ckpt, f"{prefix}.gate_proj")
        self.up = linear(ckpt, f"{prefix}.up_proj")
        self.down = linear(ckpt, f"{prefix}.down_proj")

    def forward(self, x):
        return self.down(silu(self.gate(x)) * self.up(x))


class EncoderBlock(nn.Module):
    def __init__(self, ckpt, index, frames):
        super().__init__()
        cfg = ckpt.encoder_config
        p = f"model.encoder.layers.{index}"
        self.heads = cfg["num_attention_heads"]
        self.head_dim = cfg["hidden_size"] // self.heads
        self.frames = frames
        self.ff1 = SwiGLU(ckpt, f"{p}.feed_forward1")
        self.ff2 = SwiGLU(ckpt, f"{p}.feed_forward2")
        self.norm_ff1 = RMSNorm(ckpt[f"{p}.norm_feed_forward1.weight"])
        self.norm_att = RMSNorm(ckpt[f"{p}.norm_self_att.weight"])
        self.norm_conv = RMSNorm(ckpt[f"{p}.norm_conv.weight"])
        self.norm_ff2 = RMSNorm(ckpt[f"{p}.norm_feed_forward2.weight"])
        self.q = linear(ckpt, f"{p}.self_attn.q_proj")
        self.k = linear(ckpt, f"{p}.self_attn.k_proj")
        self.v = linear(ckpt, f"{p}.self_attn.v_proj")
        self.o = linear(ckpt, f"{p}.self_attn.o_proj")
        self.q_norm = RMSNorm(ckpt[f"{p}.self_attn.q_norm.weight"])
        self.k_norm = RMSNorm(ckpt[f"{p}.self_attn.k_norm.weight"])
        self.pw1 = conv1d(ckpt, f"{p}.conv.pointwise_conv1")
        kernel = ckpt[f"{p}.conv.depthwise_conv.weight"].shape[-1]
        channels = cfg["hidden_size"]
        self.dw = conv1d(ckpt, f"{p}.conv.depthwise_conv", groups=channels, padding=(kernel - 1) // 2)
        self.bn = nn.BatchNorm1d(channels)
        with torch.no_grad():
            for name in ("weight", "bias", "running_mean", "running_var"):
                getattr(self.bn, name).copy_(ckpt[f"{p}.conv.norm.{name}"])
        self.bn.eval()
        self.pw2 = conv1d(ckpt, f"{p}.conv.pointwise_conv2")

    def forward(self, x, attn_bias, keep, cos, sin):
        heads, dim = self.heads, self.head_dim
        x = x + 0.5 * self.ff1(self.norm_ff1(x))
        h = self.norm_att(x)
        q = self.q_norm(self.q(h).view(1, -1, heads, dim)).transpose(1, 2)
        k = self.k_norm(self.k(h).view(1, -1, heads, dim)).transpose(1, 2)
        v = self.v(h).view(1, -1, heads, dim).transpose(1, 2)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        scores = torch.matmul(q, k.transpose(2, 3)) * (dim**-0.5) + attn_bias
        out = torch.matmul(torch.softmax(scores, dim=-1), v).transpose(1, 2).reshape(1, -1, heads * dim)
        x = x + self.o(out)
        c = self.norm_conv(x).transpose(1, 2)
        c = glu(self.pw1(c), dim=1) * keep
        c = self.pw2(silu(self.bn(self.dw(c))))
        x = x + c.transpose(1, 2)
        return x + 0.5 * self.ff2(self.norm_ff2(x))


class Encoder(nn.Module):
    """features [1, mel_frames, mels] (the processor's normalized log-mel), feature_mask [1, mel_frames] (1 = valid)
    -> encoder_hidden [1, frames, hidden] (after the final norm) and the outputs of the blocks the timing heads read
    (before the final norm), in `tap_layers` order. `layers` limits the blocks for per-layer checks."""

    def __init__(self, ckpt, mel_frames, tap_layers, layers=None):
        super().__init__()
        cfg = ckpt.encoder_config
        self.cfg = cfg
        self.mel_frames = mel_frames
        self.frames = ckpt.encoder_frames(mel_frames)
        self.tap_layers = list(tap_layers)
        count = cfg["num_hidden_layers"] if layers is None else layers
        convs = []
        index = 0
        stages = int(math.log2(cfg["subsampling_factor"]))
        kernel, stride = cfg["subsampling_conv_kernel_size"], cfg["subsampling_conv_stride"]
        channels = cfg["subsampling_conv_channels"]
        padding = (kernel - 1) // 2
        assert kernel == 3 and stride == 2, "mask[:, ::2] is the subsampled mask only for kernel 3, stride 2"
        first = nn.Conv2d(1, channels, kernel, stride=stride, padding=padding)
        self._load(first, ckpt, f"model.encoder.subsampler.layers.{index}")
        convs.append(first)
        index += 2
        for _ in range(stages - 1):
            depthwise = nn.Conv2d(channels, channels, kernel, stride=stride, padding=padding, groups=channels)
            pointwise = nn.Conv2d(channels, channels, 1)
            self._load(depthwise, ckpt, f"model.encoder.subsampler.layers.{index}")
            self._load(pointwise, ckpt, f"model.encoder.subsampler.layers.{index + 1}")
            convs += [depthwise, pointwise]
            index += 3
        self.convs = nn.ModuleList(convs)
        self.sub_linear = linear(ckpt, "model.encoder.subsampler.linear")
        self.blocks = nn.ModuleList(EncoderBlock(ckpt, i, self.frames) for i in range(count))
        self.out_norm = RMSNorm(ckpt["model.encoder.out_norm.weight"])
        head_dim = cfg["hidden_size"] // cfg["num_attention_heads"]
        cos, sin = rope_table(self.frames, head_dim, cfg["rope_parameters"]["rope_theta"])
        self.register_buffer("cos", cos[None, None])
        self.register_buffer("sin", sin[None, None])

    @staticmethod
    def _load(conv, ckpt, prefix):
        with torch.no_grad():
            conv.weight.copy_(ckpt[f"{prefix}.weight"])
            conv.bias.copy_(ckpt[f"{prefix}.bias"])

    def subsample(self, features, feature_mask):
        x = (features * feature_mask[:, :, None]).unsqueeze(1)
        mask = feature_mask
        for index, conv in enumerate(self.convs):
            x = conv(x)
            if conv.stride[0] != 1:
                mask = mask[:, ::2]
            x = x * mask[:, None, :, None]
            if index == 0 or conv.kernel_size[0] == 1:
                x = silu(x)
        return self.sub_linear(x.transpose(1, 2).flatten(2)), mask

    def forward(self, features, feature_mask):
        x, frame_mask = self.subsample(features, feature_mask)
        attn_bias = ((1.0 - frame_mask) * MASK_NEG).reshape(1, 1, 1, self.frames)
        keep = frame_mask.reshape(1, 1, self.frames)
        taps = {}
        for index, block in enumerate(self.blocks):
            x = block(x, attn_bias, keep, self.cos, self.sin)
            if index in self.tap_layers:
                taps[index] = x
        outputs = [self.out_norm(x)] + [taps[i] for i in self.tap_layers if i in taps]
        return tuple(outputs)


class EncoderPiece(nn.Module):
    """Encoder blocks [first, last) for any window length, so the encoder can ship as pieces that compile and load one
    at a time and take several window shapes. The piece that starts at block 0 subsamples the features first; the piece
    that ends at the last block applies the final norm. A piece of no blocks at the start is the subsampler alone.

    First piece: features [1, mel frames, mels], feature_mask [1, mel frames]. Other pieces: hidden [1, frames, hidden]
    (the residual stream) and frame_mask [1, frames] (1 = valid encoder frame, i.e. ceil(valid mel frames / 8)).
    Outputs `hidden_out` (or `encoder_hidden` after the final norm), then the tapped blocks inside the piece in
    `tap_layers` order."""

    def __init__(self, encoder, first, last, tap_layers, subsample=None):
        super().__init__()
        self.encoder = encoder
        self.first, self.last = first, last
        self.subsamples = first == 0 if subsample is None else subsample
        self.blocks = nn.ModuleList(encoder.blocks[first:last])
        self.tap_layers = [t for t in tap_layers if first <= t < last]
        self.is_last = last == len(encoder.blocks)

    def forward(self, x, mask):
        encoder = self.encoder
        if self.subsamples:
            x, mask = encoder.subsample(x, mask)
        attn_bias = ((1.0 - mask) * MASK_NEG).reshape(1, 1, 1, -1)
        keep = mask.reshape(1, 1, -1)
        frames = frames_of(x, encoder.frames)
        cos, sin = encoder.cos[:, :, :frames], encoder.sin[:, :, :frames]
        taps = {}
        for index, block in enumerate(self.blocks, start=self.first):
            x = block(x, attn_bias, keep, cos, sin)
            if index in self.tap_layers:
                taps[index] = x
        out = encoder.out_norm(x) if self.is_last else x
        return tuple([out] + [taps[i] for i in self.tap_layers])


class MaskedGroupNorm(nn.Module):
    """GroupNorm(1, C) over the valid frames only: the reference runs the boundary head on the unpadded recording."""

    def __init__(self, weight, bias, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(weight.clone()[None, :, None], requires_grad=False)
        self.bias = nn.Parameter(bias.clone()[None, :, None], requires_grad=False)
        self.eps = eps

    def forward(self, x, mask, count):
        mean = (x * mask).sum(dim=(1, 2), keepdim=True) / count
        centered = (x - mean) * mask
        variance = (centered * centered).sum(dim=(1, 2), keepdim=True) / count
        return (x - mean) * torch.rsqrt(variance + self.eps) * self.weight + self.bias


class TimingHeads(nn.Module):
    """timestamp_hidden, boundary_hidden [1, frames, hidden]; features [1, mel_frames, mels]; feature_mask
    [1, mel_frames] -> ctc_logits [1, frames, ctc classes], boundary_logits [1, mel_frames, 2] (rows past the valid
    frames are meaningless)."""

    def __init__(self, ckpt, mel_frames):
        super().__init__()
        cfg = ckpt.config
        self.mel_frames = mel_frames
        self.frames = ckpt.encoder_frames(mel_frames)
        self.factor = ckpt.encoder_config["subsampling_factor"]
        assert self.frames * self.factor >= mel_frames
        layer = cfg["word_timestamp_layer"]
        self.ctc = linear(ckpt, f"word_timestamp_head.{layer}")
        self.enc_proj = linear(ckpt, "word_boundary_head.encoder_projection")
        self.subframes = nn.Parameter(ckpt["word_boundary_head.subframe_embeddings"].clone(), requires_grad=False)
        self.mel_proj = conv1d(ckpt, "word_boundary_head.mel_projection", padding=2)
        kernel = cfg["word_boundary_kernel_size"]
        self.norms = nn.ModuleList()
        self.convs = nn.ModuleList()
        self.pws = nn.ModuleList()
        for i, dilation in enumerate(cfg["word_boundary_dilations"]):
            p = f"word_boundary_head.blocks.{i}"
            self.norms.append(MaskedGroupNorm(ckpt[f"{p}.norm.weight"], ckpt[f"{p}.norm.bias"]))
            self.convs.append(conv1d(ckpt, f"{p}.conv", dilation=dilation, padding=dilation * (kernel // 2)))
            self.pws.append(conv1d(ckpt, f"{p}.pointwise_conv"))
        self.classifier = conv1d(ckpt, "word_boundary_head.classifier")

    def forward(self, timestamp_hidden, boundary_hidden, features, feature_mask):
        ctc_logits = self.ctc(timestamp_hidden)
        spread = self.enc_proj(boundary_hidden)[:, :, None, :] + self.subframes
        spread = spread.reshape(1, -1, self.enc_proj.out_features)
        spread = spread[:, : frames_of(features, self.mel_frames)]
        mask = feature_mask[:, None, :]
        x = spread.transpose(1, 2) * mask + self.mel_proj((features * feature_mask[:, :, None]).transpose(1, 2))
        count = feature_mask.sum() * x.shape[1]
        for norm, conv, pw in zip(self.norms, self.convs, self.pws):
            x = x + pw(F.gelu(conv(norm(x, mask, count) * mask)))
        return ctc_logits, self.classifier(x).transpose(1, 2)


class CrossKV(nn.Module):
    """encoder_hidden [1, frames, encoder hidden] -> cross_keys [layers, heads, head_dim, frames] (normed, transposed
    for the score matmul), cross_values [layers, heads, frames, head_dim]."""

    def __init__(self, ckpt, frames):
        super().__init__()
        cfg = ckpt.decoder_config
        self.frames = frames
        self.heads = cfg["num_attention_heads"]
        self.head_dim = cfg["head_dim"]
        self.proj = linear(ckpt, "model.decoder.proj", bias=False)
        layers = cfg["num_hidden_layers"]
        self.k = nn.ModuleList(linear(ckpt, f"model.decoder.layers.{i}.encoder_attn.k_proj", bias=False) for i in range(layers))
        self.v = nn.ModuleList(linear(ckpt, f"model.decoder.layers.{i}.encoder_attn.v_proj", bias=False) for i in range(layers))
        self.k_norm = nn.ModuleList(RMSNorm(ckpt[f"model.decoder.layers.{i}.encoder_attn.k_norm.weight"]) for i in range(layers))

    def forward(self, encoder_hidden):
        memory = self.proj(encoder_hidden)
        keys, values = [], []
        for k, v, norm in zip(self.k, self.v, self.k_norm):
            keys.append(norm(k(memory).view(-1, self.heads, self.head_dim)).permute(1, 2, 0))
            values.append(v(memory).view(-1, self.heads, self.head_dim).transpose(0, 1))
        return torch.stack(keys), torch.stack(values)


class DecoderStep(nn.Module):
    """One token. token, position: int32 [1]. self_keys, self_values: [layers, kv heads, cache_length, head_dim], rows
    below `position` are the earlier tokens (the rest is ignored). cross_keys, cross_values from `CrossKV`;
    cross_mask [1, frames] (1 = valid encoder frame). Returns logits [1, vocab] and this token's keys and values
    [layers, kv heads, 1, head_dim], which the caller writes into row `position`."""

    def __init__(self, ckpt, cache_length, frames):
        super().__init__()
        cfg = ckpt.decoder_config
        self.cache_length = cache_length
        self.frames = frames
        self.heads = cfg["num_attention_heads"]
        self.kv_heads = cfg["num_key_value_heads"]
        self.head_dim = cfg["head_dim"]
        self.groups = self.heads // self.kv_heads
        self.hidden = cfg["hidden_size"]
        self.embed = nn.Parameter(ckpt["model.decoder.embed_tokens.weight"].clone(), requires_grad=False)
        self.layers = nn.ModuleList()
        for i in range(cfg["num_hidden_layers"]):
            p = f"model.decoder.layers.{i}"
            layer = nn.Module()
            layer.norm_self = RMSNorm(ckpt[f"{p}.input_layernorm.weight"])
            layer.norm_cross = RMSNorm(ckpt[f"{p}.post_attention_layernorm.weight"])
            layer.norm_ffn = RMSNorm(ckpt[f"{p}.final_layernorm.weight"])
            layer.q = linear(ckpt, f"{p}.self_attn.q_proj", bias=False)
            layer.k = linear(ckpt, f"{p}.self_attn.k_proj", bias=False)
            layer.v = linear(ckpt, f"{p}.self_attn.v_proj", bias=False)
            layer.o = linear(ckpt, f"{p}.self_attn.o_proj", bias=False)
            layer.q_norm = RMSNorm(ckpt[f"{p}.self_attn.q_norm.weight"])
            layer.k_norm = RMSNorm(ckpt[f"{p}.self_attn.k_norm.weight"])
            layer.cq = linear(ckpt, f"{p}.encoder_attn.q_proj", bias=False)
            layer.co = linear(ckpt, f"{p}.encoder_attn.o_proj", bias=False)
            layer.cq_norm = RMSNorm(ckpt[f"{p}.encoder_attn.q_norm.weight"])
            layer.mlp = SwiGLU(ckpt, f"{p}.mlp")
            self.layers.append(layer)
        self.norm = RMSNorm(ckpt["model.decoder.norm.weight"])
        self.proj_out = linear(ckpt, "proj_out", bias=False)
        self.rope_theta = cfg["rope_parameters"]["rope_theta"]
        cos, sin = rope_table(cache_length, self.head_dim, self.rope_theta)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)
        self.register_buffer("slots", torch.arange(cache_length, dtype=torch.int32))

    def forward(self, token, position, self_keys, self_values, cross_keys, cross_values, cross_mask):
        heads, kv_heads, dim, groups, slots = self.heads, self.kv_heads, self.head_dim, self.groups, self.cache_length
        scale = dim**-0.5
        x = self.embed[token].reshape(1, 1, self.hidden)
        cos = self.cos[position].reshape(1, 1, 1, dim)
        sin = self.sin[position].reshape(1, 1, 1, dim)
        self_bias = (self.slots >= position).to(x.dtype).reshape(1, 1, 1, slots) * MASK_NEG
        cross_bias = ((1.0 - cross_mask) * MASK_NEG).reshape(1, 1, 1, self.frames)
        new_keys, new_values = [], []
        for index, layer in enumerate(self.layers):
            h = layer.norm_self(x)
            q = layer.q_norm(layer.q(h).view(1, 1, heads, dim)).transpose(1, 2)
            k = layer.k_norm(layer.k(h).view(1, 1, kv_heads, dim)).transpose(1, 2)
            v = layer.v(h).view(1, 1, kv_heads, dim).transpose(1, 2)
            q = q * cos + rotate_half(q) * sin
            k = k * cos + rotate_half(k) * sin
            grouped = q.reshape(1, kv_heads, groups, dim)
            past = torch.matmul(grouped, self_keys[index : index + 1].transpose(2, 3)) * scale + self_bias
            current = torch.sum(grouped * k, dim=-1, keepdim=True) * scale
            weights = torch.softmax(torch.cat([past, current], dim=-1), dim=-1)
            out = torch.matmul(weights[..., :slots], self_values[index : index + 1]) + weights[..., slots:] * v
            x = x + layer.o(out.reshape(1, 1, heads * dim))
            new_keys.append(k)
            new_values.append(v)

            cq = layer.cq_norm(layer.cq(layer.norm_cross(x)).view(1, 1, heads, dim)).transpose(1, 2)
            scores = torch.matmul(cq, cross_keys[index : index + 1]) * scale + cross_bias
            out = torch.matmul(torch.softmax(scores, dim=-1), cross_values[index : index + 1])
            x = x + layer.co(out.reshape(1, 1, heads * dim))
            x = x + layer.mlp(layer.norm_ffn(x))
        logits = self.proj_out(self.norm(x)).reshape(1, -1)
        return logits, torch.cat(new_keys, dim=0), torch.cat(new_values, dim=0)


class DecoderVerify(DecoderStep):
    """`block` tokens at positions position..position+block-1 in one call, the same weights and cache as
    `DecoderStep`. tokens: int32 [block]; position: int32 [1]. Returns logits [block, vocab] (row i predicts the token
    after tokens[i]) and the block's keys and values [layers, kv heads, block, head_dim], which the caller writes into
    rows position..position+block-1. Rows the caller does not keep are simply overwritten by later calls. The rotary
    tables reach block - 1 positions past the cache, so a block may start at any cache position; rows past the cache
    are never kept."""

    def __init__(self, ckpt, cache_length, frames, block):
        super().__init__(ckpt, cache_length, frames)
        self.block = block
        cos, sin = rope_table(cache_length + block - 1, self.head_dim, self.rope_theta)
        self.cos, self.sin = cos, sin
        causal = torch.triu(torch.ones(block, block), diagonal=1) * MASK_NEG
        self.register_buffer("block_bias", causal.repeat(self.groups, 1).reshape(1, 1, self.groups * block, block))
        self.register_buffer("offsets", torch.arange(block, dtype=torch.int32))

    def forward(self, tokens, position, self_keys, self_values, cross_keys, cross_values, cross_mask):
        heads, kv_heads, dim, groups, slots, block = (
            self.heads, self.kv_heads, self.head_dim, self.groups, self.cache_length, self.block)
        scale = dim**-0.5
        x = self.embed[tokens].reshape(1, block, self.hidden)
        positions = position + self.offsets
        cos = self.cos[positions].reshape(1, 1, block, dim)
        sin = self.sin[positions].reshape(1, 1, block, dim)
        self_bias = (self.slots >= position).to(x.dtype).reshape(1, 1, 1, slots) * MASK_NEG
        cross_bias = ((1.0 - cross_mask) * MASK_NEG).reshape(1, 1, 1, self.frames)
        new_keys, new_values = [], []
        for index, layer in enumerate(self.layers):
            h = layer.norm_self(x)
            q = layer.q_norm(layer.q(h).view(1, block, heads, dim)).transpose(1, 2)
            k = layer.k_norm(layer.k(h).view(1, block, kv_heads, dim)).transpose(1, 2)
            v = layer.v(h).view(1, block, kv_heads, dim).transpose(1, 2)
            q = q * cos + rotate_half(q) * sin
            k = k * cos + rotate_half(k) * sin
            grouped = q.reshape(1, kv_heads, groups * block, dim)
            past = torch.matmul(grouped, self_keys[index : index + 1].transpose(2, 3)) * scale + self_bias
            current = torch.matmul(grouped, k.transpose(2, 3)) * scale + self.block_bias
            weights = torch.softmax(torch.cat([past, current], dim=-1), dim=-1)
            out = torch.matmul(weights[..., :slots], self_values[index : index + 1]) + torch.matmul(
                weights[..., slots:], v)
            x = x + layer.o(out.reshape(1, heads, block, dim).transpose(1, 2).reshape(1, block, heads * dim))
            new_keys.append(k)
            new_values.append(v)

            cq = layer.cq_norm(layer.cq(layer.norm_cross(x)).view(1, block, heads, dim)).transpose(1, 2)
            scores = torch.matmul(cq, cross_keys[index : index + 1]) * scale + cross_bias
            out = torch.matmul(torch.softmax(scores, dim=-1), cross_values[index : index + 1])
            x = x + layer.co(out.transpose(1, 2).reshape(1, block, heads * dim))
            x = x + layer.mlp(layer.norm_ffn(x))
        logits = self.proj_out(self.norm(x)).reshape(block, -1)
        return logits, torch.cat(new_keys, dim=0), torch.cat(new_values, dim=0)
