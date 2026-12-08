# Cohere ASR v2: plan and tracker

Cohere Transcribe 2.0 and 2.0 Nano, released by Cohere under Apache-2.0 on 2026-12-07:
[`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2.15B) and
[`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (0.45B).
The work below began on pre-release checkpoints of the same models. Source tree:
`huggingface/new-model-addition-cohere-transcribe@213897d6`.

## What v2 adds over Cohere Transcribe 03-2026

- Word boundary head: 10 ms word timestamps.
- 14 languages plus `auto`.
- `verbatim` (keeps fillers and repeats) and `clean` transcript modes.

## Known problems with v1 we must not carry over

| Issue | Cause | v2 plan |
|---|---|---|
| FluidInference#1013: a third of words lost on dense speech | 108-slot decoder cache, loop stops at 99 tokens | Size the cache from the window's worst case (measure tokens per second per language), never below 256 |
| FluidInference#1140: Japanese long audio loses whole sentences | `CohereChunkMerge` splits text on spaces; Japanese and Chinese have none, so overlap matching fails | Merge by time, not text (below) |
| FluidInference#1045: GPU placement blows memory to 12 GB | `.all` puts the int8 encoder on the GPU | Pin compute units per part, check footprint on load |

## Long audio: merge by time

- Cut windows at pauses (energy or the boundary head), with overlap.
- Every word comes with start and end times. Keep each word from the window where it sits furthest from an edge.
- No text matching, so it works the same in every language and script.
- Gaps with no words but speech in the CTC head get decoded again (retry windows): the decoder can skip a sentence.
- Rules: `Documentation/ASR/LongAudioMerge.md`. Shared cases: `Tests/FluidAudioTests/ASR/LongAudio/cases.jsonl`
  (58 cases: 12 hand-written edge cases, 44 real seams and 2 whole files from FLEURS ja, en, de, fr, zh).
- No public dense German call found; the long real recording is Earnings-22 4482968 (22 min, English).

## Variants

| Variant | Runtime | Where | Status |
|---|---|---|---|
| Reference | PyTorch (Transformers tree) | Mac (MPS, bf16) | long-audio windows done for 2B and nano (12-02); 9-set run not started |
| Mac | Core ML via FluidAudio, fp32 | this branch | done 12-02: matches PyTorch fp32 on every parity clip and long file; `CohereV2.md` |
| iPhone | Core ML, phone-sized build (split encoder, low-bit weights) | FluidAudio + FV-iOS | nano: Mac side done 12-02 (Neural Engine build, branch `B/cohere-v2-phone`); not run on a phone yet |
| Keyboard / web | WebGPU (own WGSL, like Mini/Pro in `KeyboardEngine`) | FV-iOS | not started |
| Windows / Linux | GGUF first, FluidDecode later | FluidDecode | not started |

## Shared across variants

- Window planner and time-based merge: Swift in FluidAudio (`Sources/FluidAudio/ASR/LongAudio/`, done 12-02), spec
  `LongAudioMerge.md`, cases `Tests/FluidAudioTests/ASR/LongAudio/cases.jsonl`. FluidDecode (C++) and the keyboard
  engine (JS) reimplement it from the spec and must pass the same cases (not started). A Python twin written from the
  spec alone matches the Swift output on every case and on all 22 real files.
- Retry windows need the CTC head's per-frame argmax from every runtime (speech check, spec 3.4).
- Tokenizer, prompt building (language, mode, timestamps) and text post-processing: one spec plus shared cases.
- Reference outputs: per-clip tokens, text and word times from PyTorch, used as the parity target for every port.

## Benchmarks (same for every variant)

1. Quality, our standard: the 9 public sets (Open ASR style, greedy, no filter, batch 64), same harness as Fluid Speech
   Pro, so the numbers line up with Pro, Mini, Parakeet v3 and Cohere v1 (4.66 on 8 sets).
2. Languages: FLEURS test per supported language, short clips and joined long files (the #1140 recipe).
3. Long audio: the #1013 German call and the #1140 Japanese files, words lost against the reference.
4. Port parity: each port against the PyTorch reference on the same clips (token match rate, WER difference).
5. Speed and memory per device: Mac, iPhone 17 Pro Max, iPhone 15 Pro, Windows GPU.

A port ships only if its quality is within the agreed margin of the reference and the long-audio tests lose no words.

## Log

- 2026-12-02: branch made from main 67146142. Checkpoint access confirmed. Nothing run yet.
- 2026-12-02: long-audio merge built.
  - Reference runs on the Mac (MPS, bf16, Transformers tree `213897d6`); `generate` on MPS needs
    `DeferredStopCheck.is_supported` forced off (it crashes on `EncoderDecoderCache.layers`).
  - Test files (git-ignored, `Datasets/cohere-v2-longaudio/`): FLEURS test, first 25 clips per language in archive
    order, joined with 0.5 s silence: `long12_*` (clips 0-11) and `longB_*` (12-24) for ja, en, de, zh, fr; plus
    Earnings-22 4482968. Our ja joins are 141.5 s and 180.2 s (#1140 says 142.0 and 180.7).
  - Per window: tokens, text, words with boundary-head times. Byte-fallback pieces must be joined into whole
    characters before merging (one kanji can be three timed pieces).
  - One pass over a whole 2-3 min file (encoder limit raised) loses 46-91% of the speech: windows are required.
  - The 2B decoder skipped a whole sentence inside one window (`longB_ja` 150-180 s, clip 23) while its CTC head heard
    it. Decoding the gap alone gets it back; with 1 s of context either side it is skipped again. The nano decoder
    often stops after the first sentence of a window. Hence retry windows, two rounds.
  - Peak tokens per 35 s window: 186 (fr), 3.2-5.8 tokens/s; 2B, no window capped at 1000 new tokens.
  - Results below. Python twin of the spec matches Swift on every case and real file; Swift window plan matches the
    Python plan on all 11 files.

### Long-audio results, 2026-12-02

Error against FLEURS transcripts (CER ja/zh, WER others; Earnings-22: WER against its human transcript). "Short clips":
each FLEURS clip transcribed alone. "Time merge": this branch. "Text merge": the old `CohereChunkMerge` on the same
windows. "Cut": the processor's own long audio (35 s chunks cut at the quietest point, no overlap).

| File | Short clips | Time merge | Time merge, no retry | Text merge | Cut |
|---|---|---|---|---|---|
| long12_ja | 2.51 | 3.05 | 3.05 | 12.19 | 3.58 |
| longB_ja | 2.67 | **2.52** | 6.38 (1 sentence lost) | 14.99 | 5.49 |
| long12_zh | 4.98 | 5.69 | 5.69 | 11.37 | 5.45 |
| longB_zh | 9.14 | 8.89 | 8.89 | 17.28 | 9.38 |
| long12_en | 3.79 | 3.41 | 3.41 | 3.41 | 3.79 |
| longB_en | 4.35 | 5.80 | 5.80 | 9.42 | 5.43 |
| long12_de | 2.05 | 2.05 | 2.05 | 3.07 | 2.05 |
| longB_de | 4.32 | 3.60 | 3.60 | 3.60 | 4.32 |
| long12_fr | 6.42 | 6.98 | 6.98 | 6.98 | 6.42 |
| longB_fr | 6.48 | 7.32 | 7.32 | 7.32 | 7.32 |
| Earnings-22 4482968 (22 min) | - | 12.47 | 12.47 | 14.71 | 12.71 |

- 2B. Over the 10 FLEURS files the time merge has 65 deletions and 19 insertions against 66 and 20 for the short
  clips: nothing lost or doubled at joins. The text merge has 202 insertions (doubled overlaps, worst in ja and zh).
- Zero lost sentences in ja with retries. Every file within a point of its short clips except `longB_en` (+1.45):
  the window reads "35mm" and "15 August 1940" as words where the clip used digits, not a join error (the cut path
  has the same +1.1).
- Nano (0.5B): same picture; `longB_ja` 3.12 short, 3.71 time merge, 16.62 without retries (two sentences lost),
  19.88 text merge.

### Before the Core ML v2 port can use the merge (all done 12-02)

- Encoder exports the CTC (word timestamp) head and boundary head inputs; the aligner (forced alignment plus
  `_place_word_boundaries`, byte-piece rule) is ported to Swift (`CohereV2WordTimer`) and matches PyTorch exactly.
- Decoder cache: 352 positions from the decoder-room rule; the runtime reads it from the decoder's `self_keys` input.
- `LongAudioWindowPlanner` + `TimedWordMerge` + two retry rounds run inside `CohereV2AsrManager`; `CohereChunkMerge`
  is deleted (it was never called). The v1 manager stays: the Mac app (`ExternalCoreMLTranscriptionProvider`) loads it.

## Log, continued

- 2026-12-02: Core ML port, both sizes (`Tools/cohere-v2-coreml/`, `Sources/FluidAudio/ASR/CohereV2/`, how-to in
  `CohereV2.md`).
  - One converter for both sizes, everything read from the exported config: encoder (35 s window, 3501 mel frames,
    438 encoder frames, masks), timing heads (fp32), cross-attention keys and values, one-token decoder step with a
    352-position external cache.
  - Reference: Transformers fp32 on CPU (`reference.py dump`), not the bf16 MPS runs above. 250 parity clips: Cohere's
    own 28 (2 per language, all 14 languages), the 123 FLEURS clips under 35 s behind the long files (de en fr ja zh),
    and the 99 planned windows of the 11 long files.
  - fp16 drifts. The 2B encoder's residual stream reaches about 6,800 on some frames and a small change early on grows
    through the blocks; every sublayer kind (feed-forward, attention, convolution) causes it on its own in fp16, so no
    single part can be kept in fp32. The decoder in fp16 flips near-ties (a comma in Japanese). Mac build: fp32 for
    every piece; the decoder step is no slower in fp32 on the M5 Max GPU.
  - Swift end to end (Swift features with PyTorch's seeded dither, Core ML, Swift greedy decode, Swift aligner through
    swift-transformers' tokenizer) is identical to PyTorch fp32 on every clip: tokens, text and word times.

### What the phone-sized build still needs

(Nano: done Mac-side on `B/cohere-v2-phone`, see "Phone build (nano)" at the end: fp16 holds on the Neural Engine
after two graph changes, encoder in 4 pieces, 5/15/35 s windows, 8-bit tables. The 2B is not done.)

- The fp32 encoder is 7.9 GB (2B) and 1.4 GB (nano), GPU only. A phone build needs fp16 or low-bit weights on the
  Neural Engine, and fp16 drifts (above). Next: find the few residual channels that carry the ~6,800 outliers and
  keep them in a scaled or fp32 side path (or fold a per-channel scale into the neighbouring weights), then re-run
  `layers.py` and the parity set; only after that try 6-bit or 4-bit palettes.
- Split the encoder into pieces (like Fluid Speech Pro's split4) to keep the first Neural Engine compile under the
  phone's memory, and check `phys_footprint` on load per compute unit (#1045).
- Shorter fixed windows (10 s / 20 s) for dictation: a 3 s clip pays the whole 35 s encoder today.
- The decoder in fp16 is 249/250 (2B) and 247/250 (nano) token-identical; the misses are near-ties (punctuation,
  one letter). A stateful KV cache (`MLState`) would cut the per-token copies on the phone.
- iOS builds today (`xcodebuild -scheme FluidAudio -destination 'generic/platform=iOS'`); nothing was run on a phone.

### Parity, 250 clips, 2026-12-02

Core ML against Transformers fp32 (CPU). "Swift": the whole FluidAudio pipeline from the WAV file. The other rows run
the Core ML pieces from the reference's own features in Python (`parity.py`), to show each part's numbers.

| Model | Build | Tokens identical | Text identical | WER/CER difference, every set | Word times | Encoder out max diff | CTC logits | Boundary logits | Decoder logits |
|---|---|---|---|---|---|---|---|---|---|
| 2B | Swift, fp32 | 250/250 | 250/250 | 0.000 | identical (0 ms) | - | - | - | - |
| 2B | fp32 | 250/250 | 250/250 | 0.000 | 0 ms | 0.041 | 24.9 | 0.19 | 0.088 |
| 2B | fp32 encoder, fp16 decoder | 249/250 | 249/250 | 0.000 | 0 ms | 0.041 | 24.9 | 0.19 | 0.086 |
| 2B | fp16 (first 36 clips) | 35/36 | 35/36 | 0.000 | 10 ms | 0.66 | 3,569 | 28.1 | 0.52 |
| nano | Swift, fp32 | 250/250 | 250/250 | 0.000 | identical (0 ms) | - | - | - | - |
| nano | fp32 | 250/250 | 250/250 | 0.000 | 0 ms | 0.015 | 0.34 | 0.005 | 0.004 |
| nano | fp32 encoder, fp16 decoder | 247/250 | 247/250 | 0.000 | 0 ms | 0.015 | 0.34 | 0.005 | 0.043 |
| nano | fp16 | 246/250 | 246/250 | 0.000 | 7 clips over 20 ms (max 320 ms) | 0.62 | 188 | 2.8 | 1.47 |

- Sets: Cohere's parity clips (14 languages), FLEURS de en fr ja zh, long-file windows (de en fr ja zh, Earnings-22).
  WER/CER against truth, reference and port: 2B 5.724 / 5.724, nano 7.171 / 7.171.
- CTC logits reach the thousands (2B); 24.9 is on such a frame and changes no alignment.
- Swift features against the reference: mean difference 2e-6, max 0.003 (float32 FFT rounding on bins far below the
  frame's peak; same order as PyTorch's own FFT error).
- Long files (11, through the time merge and two retry rounds, Swift against `reference.py long`): every window and
  retry token-identical, merged text identical, word times identical, for both sizes. Errors match the bf16 table
  above (e.g. 2B `longB_ja` 2.52, Earnings-22 12.53).
- Per block (2B, `hf-ja_jp-1744`, worst clip): fp16 encoder block 8 differs by 7.5 (largest value 4,186), block 24
  by 77 (6,838), output by 0.28 (0.97); fp32: 0.041, 0.61, 0.0015. Nano fp16: block 23 6.2 (801), output 0.012;
  fp32: 0.005, output 0.00004. Tables: `Datasets/cohere-v2-coreml/<size>/layers-<precision>.txt`.

### Speed and memory on this Mac (M5 Max, GPU, fp32)

| Piece | 2B | nano |
|---|---|---|
| Features (Swift, 35 s window) | 6 ms | 9 ms |
| Encoder (fixed 35 s window) | 187 ms | 43 ms |
| Timing heads | 7 ms | 8 ms |
| Cross-attention keys/values | 3 ms | 2 ms |
| Decoder, per token | 6.0 ms | 5.4 ms |
| Aligner (Swift) | 22 ms | 16 ms |
| Whole parity set (5,101 s of audio) | RTFx 27 | RTFx 38 |
| Size on disk | 8.0 GB (encoder 7.5) | 1.7 GB (encoder 1.3) |

- fp16 encoders: 2B 53 ms, nano 14 ms per window (they drift, above).

### Speech quick set (FluidSpeechTraining `speech-quick-set` v1), 2026-12-02

9,341 English clips from the 9 public sets, scored by the board's own scorer. PyTorch: Transformers fp32 on the 5090
(CUDA, TF32 off, batches of 32, longest first; batched and single-clip runs agreed on all 28 Cohere parity clips).
Core ML: `fluidaudiocli cohere-v2-parity` from the WAV files (fp32 build). The one clip over 35 s (Voxpopuli, 38.4 s)
is windowed by the port and not run by the reference; it is left out of the token count.

| Model | Tokens identical | Quick score PyTorch | Quick score Core ML | Difference, every set | < 5 s | 5-15 s | 15-35 s |
|---|---|---|---|---|---|---|---|
| nano | 9,340/9,340 | 4.51 | 4.51 | 0.00 | 5.81 / 5.81 | 4.09 / 4.09 | 1.38 / 1.38 |

- Nano per set: AMI 7.71, Earnings-22 5.07, GigaSpeech 7.41, LS clean 1.33, LS other 2.67, SPGI 3.14, Monsoon 2.79,
  Voxpopuli 1.66, URGENT24 8.78 (same both ways).
- One window loops ("M. M. M. ...", AMI, 1.8 s) and hits the 352-position cache; PyTorch's own run goes on to 506
  tokens. Same tokens up to the cache.
- No long-clip gap: unlike Fluid Speech Mini (5.53 Core ML against 5.33 PyTorch, mostly over 15 s), Cohere v2 matches
  in every length bucket, so FluidAudio's audio reading (`AudioConverter`) is exact for 16 kHz PCM and the Cohere
  path pads and masks exactly like the reference.
- Found on the way: Core ML output arrays and AVFoundation buffers piled up over thousands of clips in one task (the
  run slowed down and then failed to allocate an IOSurface). Fixed by reusing the decoder's output backings and an
  autorelease pool per window and per file read. Still open: Core ML keeps about 4 small `MPSNDArray` objects per
  decoder step on the GPU path (about 0.7 MB per clip; 2.5 GB over the whole quick set). It does not slow anything;
  it matters only for a process that decodes for hours.

### Nano in fp16 (Barath's call: fp16 only, nano first), 2026-12-02

Build `coreml-efp16-dfp16` (encoder, cross KV and decoder fp16; timing heads stay fp32 as in the reference), GPU,
whole Swift pipeline from the WAV files. Reference: Transformers fp32 (quick set: the 5090 run above; the rest: CPU).
Subset: `quick1000.jsonl`, 110 clips per quick-set set spread evenly over each set's clip lengths (990 clips; the
one clip over 35 s left out).

| Set | Clips | Tokens identical | WER PyTorch fp32 | WER Core ML fp16 | Difference |
|---|---|---|---|---|---|
| AMI | 110 | 110 | 7.72 | 7.72 | 0.00 |
| Earnings-22 (chunks; scored against PyTorch) | 110 | 108 | - | 0.00 against PyTorch | - |
| GigaSpeech | 110 | 110 | 9.08 | 9.08 | 0.00 |
| LibriSpeech clean | 110 | 110 | 0.98 | 0.98 | 0.00 |
| LibriSpeech other | 110 | 110 | 2.51 | 2.51 | 0.00 |
| SPGISpeech | 110 | 110 | 2.53 | 2.53 | 0.00 |
| Monsoon en-IN | 110 | 110 | 2.23 | 2.23 | 0.00 |
| URGENT24 | 110 | 110 | 9.41 | 9.41 | 0.00 |
| Voxpopuli | 110 | 110 | 1.79 | 1.79 | 0.00 |
| All | 990 | 988 (99.8%) | 4.531 (8 sets) | 4.531 | 0.000 |

- The two Earnings-22 misses: "President," -> "President", and "seventy nine" -> "79".
- 250-clip multilingual set (14 languages): 248/250 token-identical (a Chinese 。 -> , and a dropped final period);
  CER/WER difference 0.000 on every language set.
- Word times: 10 of 11,825 compared words (0.08%) move by more than 20 ms, all one or two CTC frames (80 or 160 ms),
  mostly single-character Japanese and Chinese words. That comes from the encoder: in fp16 it differs from fp32 by
  0.012 relative at block 18 (the block the boundary head reads) and 0.003 at block 8 (the CTC head's), worst near
  the end of a clip (per-block table: `layers-fp16.txt`). Not moved to fp32, per the instruction.
- Long files (11, time merge with retries): merged text identical on 10/11; Earnings-22 has one window with one
  different token and the same WER (13.08). Errors equal on every file.
- Speed (M5 Max GPU, one process): encoder 12.7 ms per 35 s window, timing heads 6 ms, decoder 1.9 ms per token;
  RTFx 52-64 with three runs sharing the GPU. Peak footprint 680-900 MB. Disk 0.9 GB (encoder 683 MB).
- Neural Engine: encoder 41 ms (slower than the GPU) and 3 of 40 clips change text against the GPU; `.all` matched
  the GPU on all 40. GPU stays the default.
- 2B: paused until Barath sees these numbers. Its fp32 PyTorch quick-set reference is already done.
- 2026-12-02 (phone branch): nano phone build, Mac side. The Neural Engine's drift came from its coarse SiLU/sigmoid
  and from projections with small weights; exact SiLU and power-of-two weight scaling fix it. 6 and 4 bits fail;
  8-bit tables per 16 rows pass every check (after keeping depthwise convolutions out of the 8-bit k-means). Swift
  runtime takes encoder pieces, window shapes and compute units from the manifest. iPhone harness and one-command
  phone test ready; phones unreachable. Details: "Phone build (nano)".

## Phone build (nano)

Built on `B/cohere-v2-phone`, now merged into `B/cohere-asr-v2`; local only. Goal: the 0.45B nano on iPhone through
Core ML, small enough to load next to the cleanup model, fast for dictation, and near-identical to the reference.
Bar: WER within 0.1 of the reference on every set and language, no lost sentences on long files, word times within
40 ms on 99% of words.

### Layout

- Encoder in 4 pieces of 6 blocks (`CohereEncoder1..4`, about 180 MB each in fp16), so each compiles and loads alone.
- Windows of 5, 15 and 35 s as enumerated shapes of the same pieces (one weight copy). The runtime takes the shortest
  window that holds the audio; long audio still plans 35 s windows. Cross-attention inputs of a shorter window are
  zero-padded to the decoder's 438 frames, so one decoder serves every window.
- Compute units come from the manifest: encoder and decoder on the Neural Engine, timing heads on the CPU in fp32.
- Same Swift runtime as the Mac: the manifest lists `encoder_pieces`, `windows` and `compute_units`; Mac folders
  without them load as before.

### Why the Neural Engine drifted, and the fix

The fp16 encoder on the Neural Engine changed 21 of 250 parity clips (GPU fp16: 4), with word times off on 46 clips.
`ane_drift.py` runs one block's sublayers from the fp32 reference input and compares compute units:

- The Neural Engine's own SiLU / sigmoid are coarse: after a projection, mean error 4.7e-3 against 4e-5 on the GPU.
  Written as `x / (1 + exp(-x))` (exp clamped to stay finite in fp16) the error drops to 9e-5.
- Projections whose weights are far below 1 (q/k/o, the feed-forward down projections, the convolution's second
  pointwise) lose precision there: the down projection's mean error is 2.8e-4 against 4e-6 on the GPU; with its
  weights multiplied by 128 and the output divided by 128 it matches the GPU. The scale per layer is a power of two,
  bounded so the scaled output stays under 4,096 on fp32 reference clips.
- RMSNorm, softmax and the convolutions themselves were not the problem (same error as the GPU when fed exact inputs).
- With both changes each block matches the GPU's error, and the whole encoder on the Neural Engine is as close to
  fp32 as the GPU fp16 build (worst clip: block 8 0.23, block 18 2.2, output 0.021; plain Neural Engine 2.7, 30, 0.37).
- Running the subsampler on the CPU in fp32 no longer helps once both changes are in (243 vs 242 of 250).

### Variants, 250 parity clips (Python, Core ML pieces on this Mac's Neural Engine)

Same clips as the fp16 tables above; reference: Transformers fp32. "Worst set": the largest WER/CER difference of any
of the 11 sets (one word on a 25-clip set is 0.14). Encoder on the Neural Engine; decoder fp16, on the GPU in the
first four rows and on the Neural Engine in the rest; timing heads fp32 on the GPU.

| Encoder | Encoder size | Tokens identical | Error difference, all | Worst set | Words within 40 ms |
|---|---|---|---|---|---|
| fp16, as the Mac build (no fix) | 717 MB | 229 | -0.021 | +0.140 | 99.30% |
| fp16, small weights scaled only | 717 MB | 229 | -0.021 | -0.242 | 99.22% |
| fp16, scaled, subsampler on GPU fp32 | 717 MB | 239 | -0.042 | -0.242 | 99.67% |
| **fp16, scaled + exact SiLU** | 717 MB | **242** | 0.000 | 0.000 | 99.85% |
| same, decoder fp16 on the Neural Engine too | 717 MB | 241 | 0.000 | 0.000 | 99.85% |
| same, decoder 8-bit table (k-means, per 16 rows) | 717 MB | 242 | 0.000 | 0.000 | 99.85% |
| same, decoder int8 (per channel) | 717 MB | 242 | +0.021 | +0.140 | 99.85% |
| int8, per output channel | 356 MB | 230 | 0.000 | +0.140 | 99.52% |
| int8, blocks of 32 inputs | 383 MB | 241 | 0.000 | 0.000 | 99.70% |
| 8-bit table, one per tensor | 360 MB | 231 | +0.021 | +0.140 | 99.47% |
| 6-bit table per 16 rows | 274 MB | 211 | 0.000 | +0.305 | 99.10% |
| 6-bit, q/k projections kept fp16 | 300 MB | 208 | +0.021 | +0.305 | 99.02% |
| fp16 first piece, 6-bit rest | 380 MB | 217 | +0.021 | +0.242 | 99.21% |
| fp16 first two pieces, 6-bit rest | 485 MB | 223 | -0.021 | -0.162 | 99.46% |
| 4-bit table per 16 rows | 182 MB | 93 | +0.629 | +1.118 | 92.07% |
| int4, blocks of 32 | 202 MB | 144 | +0.377 | +1.524 | 95.20% |

- 6 and 4 bits fail without retraining (6-bit mostly flips near-ties, 4-bit loses words); keeping the most sensitive
  parts in fp16 does not rescue 6-bit.
- int8 in blocks of 32 is as good as fp16 here, but the Neural Engine cannot read that format: Core ML unpacks it to
  fp16 in the app at every load (12 s per piece, +270 MB per piece). Per-channel int8 and the k-means tables load
  natively (0.03 s warm, no extra memory).
- An 8-bit table per 16 rows first came out broken (154/250): coremltools' 8-bit k-means gets depthwise convolutions
  wrong (11% off) because their groups hold fewer values than the table. The converter now leaves those tiny weights
  in fp16.
- Decoder: the 8-bit table is identical to fp16 (151 -> 94 MB); int8 flips one word.

### The two phone builds, whole Swift pipeline (Mac, Neural Engine), 2026-12-02

`swift_suite.sh` on all three sets: encoder and decoder on the Neural Engine, timing heads on the CPU in fp32, windows
5/15/35 s. Reference: Transformers fp32; "Mac fp16": the GPU build of the table above (988/990 there).

| | **8-bit (`nano-phone-pal8`)** | fp16 encoder (`nano-phone-fp16`) | Mac fp16, GPU |
|---|---|---|---|
| Encoder / decoder weights | 8-bit tables per 16 rows / 8-bit tables | fp16 / 8-bit tables | fp16 / fp16 |
| Size on disk | 508 MB (encoder 372, decoder 94, heads 54) | 837 MB (encoder 718) | 900 MB |
| Quick subset, tokens identical | 970/990 | 975/990 | 988/990 |
| Quick subset, WER difference per set | -0.09 to +0.07 (mean -0.005) | -0.09 to +0.08 (mean +0.004) | 0.00 |
| 250 multilingual, tokens identical | 240/250 | 242/250 | 248/250 |
| 250 multilingual, error difference per language | 0.000 on every set | 0.000 on every set | 0.000 |
| Words within 40 ms of the reference (250 set) | 99.71% | 99.87% | - |
| Words within 40 ms of the Mac fp16 build (quick) | 99.97% | 99.97% | - |
| Long files, error against the reference | equal or lower on all 11 (zh -0.24, fr -0.28, ja -0.89, Earnings-22 -0.03) | +0.36 on `long12_ja` (one word, 逃げ -> ネギ), -0.36 on `longB_en`, -0.03 Earnings-22, rest equal | equal |
| Long files, lost sentences | none | none | none |
| Speed (148 phone-set clips, one process) | RTFx 104 | RTFx 100 | RTFx 101 |

- Quick-subset sets: AMI, Earnings-22 (scored against PyTorch: 0.14 WER apart), GigaSpeech, LibriSpeech clean and
  other, SPGI, Monsoon, URGENT24, Voxpopuli. Length buckets: <5 s 263/267, 5-15 s 589/600, 15-35 s 118/123 (8-bit).
- Every changed clip changes locally, at most 5 tokens (8-bit) or 8 (fp16): a comma, "Pride"/"Prides", "80キロメートル"
  -> "80km", "$51 million" written out, a repeated word dropped. No window lost or added a sentence.
- Streaming (`cohere-v2-stream`, `long12_en` and `long12_ja`): final text equals the offline transcript, first partial
  after 0.03-0.07 s, partials 0.18 s on average.

### Speed and loading on this Mac (M5 Max)

| Stage | 5 s window | 15 s window | 35 s window |
|---|---|---|---|
| Features (Swift) | 0.8 ms | 2.6 ms | 7.4 ms |
| Encoder, 4 pieces, Neural Engine (8-bit / fp16) | 6.9 / 8.9 ms | 20.9 / 21.0 ms | 52.2 / 53.7 ms |
| Timing heads, CPU fp32 | 3.8 ms | 8.1 ms | 17.6 ms |
| Cross KV, Neural Engine | 0.6 ms | 1.1 ms | 1.6 ms |
| Decoder per token, Neural Engine (8-bit) | 1.20 ms | 1.20 ms | 1.20 ms |
| Aligner (Swift) | 2.5 ms | 8.0 ms | 23.5 ms |

- The Mac fp16 GPU build: encoder 12.7 ms per 35 s window, decoder 1.77 ms per token.
- First load (empty Neural Engine cache) 7 s per encoder piece with three windows (5.5 s with two), 1.2 s for the
  decoder, about 31 s in all; from cache 0.2 s. On the Mac the compile runs outside the app and no memory shows up
  for it; the phone's first-compile peak has to be measured there.
- Memory on the Mac: footprint after load 22-40 MB, peak 680-700 MB while running (audio and buffers); the Mac does
  not charge Neural Engine memory to the app, so this says nothing about the phone. Expected on iOS 27 from the
  weights: about 475 MB of Neural Engine memory for the 8-bit build (821 MB for fp16), plus 54 MB of CPU heads.

### Recommended phone build: `nano-phone-pal8`

- Passes the bar on the Mac's Neural Engine: WER within 0.1 on every set and language, no lost sentences, 99.7% of
  words within 40 ms. Half the fp16 encoder's size, same speed.
- fp16 encoder (`nano-phone-fp16`) is the fallback if the 8-bit encoder misbehaves on a phone.
- Built by `convert.py --cuts 6 12 18 --windows 5 15 35 --rescale --precise --encoder-weights pal8
  --decoder-weights pal8 --runtime-units encoder=ane timing_heads=cpu decoder=ane` (`CohereV2.md`).

### What still needs a phone

Neither phone was reachable on 2026-12-02 (CoreDevice tunnel timed out). One command per phone and build:

```bash
MAC_RUN=Datasets/cohere-v2-coreml/nano/phone/suite-pal8 \
  Tools/cohere-v2-ios-harness/phone_test.sh <device id> Datasets/cohere-v2-coreml/nano/phone/nano-phone-pal8
```

It builds and installs the `CohereBench` harness (`com.fluidvoice.cohere-bench`, the team's wildcard profile), copies
the model and the 148-clip phone set (`make_phone_set.py`: Cohere's 28 parity clips, 6 per FLEURS and window set, 60
quick-set clips over all lengths, plus `long12_ja` and `longB_en`), runs a cold and a warm launch, pulls the results
and checks them against the reference and the Mac run. To answer:

- Neural Engine memory per piece and in all (`neural_mb` in the harness log; iOS 27 charges each loaded model), and the
  peak during the first compile (Parakeet's unsplit encoder peaked at 2.7 GB).
- First-compile time per piece with three window shapes, and whether the shapes share one weight copy on the phone.
- Speed per window on the 17 Pro Max and the 15 Pro (encoder, CPU timing heads, decoder per token).
- Whether the phone's Neural Engine gives the Mac's tokens (the phone-vs-Mac line).
- One warning: in the iOS simulator (CPU only) the 8-bit encoder transcribes garbage while the fp16 encoder, the
  6-bit one and the Mac's CPU all work, so a CPU fallback on the phone could hit the same bug. The phone run shows it
  at once (capped windows, phone-vs-Mac line); then ship `nano-phone-fp16`.

### 2B in fp16, 2026-12-02

Same recipe as the nano: `coreml-efp16-dfp16` on the GPU, whole Swift pipeline, against Transformers fp32.

| Set | Clips | Tokens identical | WER PyTorch fp32 | WER Core ML fp16 | Difference |
|---|---|---|---|---|---|
| AMI | 110 | 110 | 7.40 | 7.40 | 0.00 |
| Earnings-22 (chunks; scored against PyTorch) | 110 | 110 | - | 0.00 against PyTorch | - |
| GigaSpeech | 110 | 107 | 8.46 | 8.46 | 0.00 |
| LibriSpeech clean | 110 | 110 | 0.98 | 0.98 | 0.00 |
| LibriSpeech other | 110 | 110 | 1.50 | 1.50 | 0.00 |
| SPGISpeech | 110 | 110 | 2.90 | 2.90 | 0.00 |
| Monsoon en-IN | 110 | 109 | 2.08 | 2.08 | 0.00 |
| URGENT24 | 110 | 109 | 5.85 | 5.85 | 0.00 |
| Voxpopuli | 110 | 109 | 1.43 | 1.46 | +0.03 |
| All | 990 | 984 (99.39%) | 3.825 (8 sets) | 3.829 | +0.004 |

- Misses the 99.5% token bar by one clip (984 of 990; the bar needs 986). WER stays within 0.05 on every set.
- The six misses: "forty-two" -> "42" and "ninety-three" -> "93", three sentence breaks (". Um" -> ", um",
  ". And" -> ", and", ", as well," -> " as well."), one added "And" at a clip start (Voxpopuli, the +0.03).
- Which layer: mostly the decoder. With the fp16 encoder and an fp32 decoder, 4 of the 6 clips match PyTorch again;
  with an fp32 encoder and the fp16 decoder, only 1 does. The decoder's fp16 logits flip near-ties (punctuation,
  number style); the other two come from encoder drift (largest in the residual stream, about 6,800 at its biggest,
  block 24 relative 1.1e-2, per `layers-fp16.txt`). Not moved to fp32 without a yes: an fp32 decoder is 0.5 GB instead
  of 0.26 GB and runs as fast on the Mac GPU.
- 250-clip multilingual set: 249/250 (the Japanese comma); CER/WER difference 0.000 on every language set.
- Word times: 11 of 11,937 words (0.09%) move by more than 20 ms; worst 480 ms (one kanji) and 310 ms ("10%").
- Long files: all 11 merged texts identical, every window and retry token-identical, errors equal.
- Speed (one process, after the compile cache is built): encoder 47-55 ms per 35 s window, timing heads 5-6 ms,
  decoder 2.8 ms per token; RTFx 49 on the 250-clip set. Peak footprint 0.8-0.9 GB, 1.9 GB on the long files.
  Disk 4.1 GB (encoder 3.7 GB). First load compiles for about 15 s.
- Trap: four processes loading the same uncompiled model at once broke the shared compile cache
  (`Unable to load MPSGraphExecutable`, then crashes and a slow fallback); clearing
  `~/Library/Caches/fluidaudiocli/com.apple.e5rt.e5bundlecache` fixed it. Load once before starting parallel runs.

### Mac 8-bit builds, 2026-12-03

`convert.py --encoder fp16 --decoder fp16 --encoder-weights pal8 --decoder-weights pal8` (8-bit k-means table per
16 rows, depthwise convolutions kept fp16), one-piece encoder on the GPU, full `swift_suite.sh`, against Transformers
fp32. Before this date the one-piece encoder ignored `--encoder-weights`, and k-means ran on one core (2B: 9.5 min on
all cores now).

| | nano fp16 | nano 8-bit | 2B fp16 | 2B 8-bit |
|---|---|---|---|---|
| Size | 899 MB | 507 MB | 4.1 GB | 2.1 GB |
| Quick subset, tokens identical | 988/990 | 972/990 | 984/990 | 982/990 |
| Quick subset WER (8 sets, ref nano 4.531, 2B 3.825) | 4.531 | 4.526 | 3.829 | 3.839 |
| Multilingual parity, tokens identical | 248/250 | 238/250 | 250/250 | 244/250 |
| Long files, error vs reference | equal | equal or lower on all 11 | equal | equal or lower on all 11 |
| Peak footprint | 2.2 GB | 2.3 GB | 3.0 GB | 2.6 GB |

- 2B 8-bit worst set: GigaSpeech +0.08 WER. Changed clips differ by a word or a comma.
- The post-merge fp16 runs (phone branch merged in) give the same tokens as before the merge on every clip but one
  (2B multilingual, which now matches the reference).

### 2B below 8 bits without training, 2026-12-03

Quick subset (990 clips, mean WER over 8 sets, reference 3.825), Mac GPU, `2b/mix/<name>`:

| Build | Size | WER | Tokens identical |
|---|---|---|---|
| enc 8 / dec 6 | 2.1 GB | 3.828 | 963 |
| enc 8 / dec 4 | 2.1 GB | 3.883 | 880 |
| enc 6 / dec 8 | 1.6 GB | 3.836 | 932 |
| enc 6 / dec 6 | 1.6 GB | 3.846 | 928 |
| enc 6 / dec 4 | 1.6 GB | 3.888 | 869 |
| enc 4 / dec 8 | 1.2 GB | 4.183 | 737 |
| **m6**: enc 6, subsampler + blocks 0 and 4 at 8; dec 6, layer 7 + cross-KV proj at 8 | 1.6 GB | **3.822** | 946 |
| m4a: enc 4, subsampler + block 0 at 8, 12 most sensitive blocks at 6 | 1.3 GB | 3.995 | 806 |
| m4b: same with 24 blocks at 6 | 1.4 GB | 4.036 | 831 |

- m6 full suite: multilingual 5.641 vs reference 5.724, long files equal or better on all 11 (Earnings-22 12.44 vs
  12.53), 99.2% of words within 40 ms, peak 3.0 GB. It is the 2B build to ship until a 4-bit one beats it.
- `sensitivity.py` (one block at a time, teacher-forced NLL): encoder block 0 dominates at 6 and 4 bits; then
  decoder layer 7 and encoder blocks 4, 38, 7, 25. Keeping more blocks at 6 bits did not fix 4-bit (m4b worse than
  m4a), so the 4-bit loss is spread out and single-block numbers do not stack.

### 4-bit 2B for the Mac and 6-bit nano for the phone, 2026-12-04

2B, Mac GPU, `int4bN` (linear symmetric int4, blocks of N inputs; Core ML runs it natively on the GPU: load 0.3 s,
footprint 39 MB), decoder and heads from m6 (`2b/neon/<name>`):

| Build | Size | Quick WER (ref 3.825) | Identical | Multilingual err (ref 5.724) | Words within 40 ms |
|---|---|---|---|---|---|
| int4b32 | 1.3 GB | 3.875 | 880 | - | - |
| **int4b16** | **1.4 GB** | **3.831** | 893 | 5.620 | 97.9% |
| int4b16, q/k at int8 | 1.5 GB | 3.821 | 893 | 5.641 | 97.8% |
| pal4 mix by `allocate.py` (1.25 GB budget) | 1.3 GB | 4.009 | 824 | - | - |

- int4b16 long files: equal or better on 10 of 11 (Earnings-22 12.38 vs 12.53), longB_ja +0.45; nothing lost.
  Word times are looser than the 6/8-bit builds (99.2-99.5% within 40 ms).
- `allocate.py` (all-4-bit start, promote one weight role at a time, token KL): q (+39.5 KL for 19 MB), pw1 (+25.5)
  and k (+15.5) are the fragile roles at 4 bits; down, o and pw2 barely matter.
- int4 per block is not native on the Neural Engine (unpacked at load), so it is a Mac-only format.

Nano, phone recipe (4 pieces, 5/15/35 s, `--rescale --precise`, Neural Engine), encoder 6-bit with subsampler and
block 0 at 8 bits, decoder 8-bit table (`nano/phone6/<name>`), against `nano-phone-pal8` (508 MB: quick 4.526,
multilingual 240/250 at 0.000, 99.7% within 40 ms, cold load 41.9 s and warm 0.18 s on this Mac's Neural Engine):

| Build | Size | Quick WER (ref 4.531) | Multilingual worst set | Within 40 ms | Cold / warm load |
|---|---|---|---|---|---|
| A: pal6 (groups of 16) | 422 MB | 4.500 | hf +0.305 | 99.1% | 44.9 s / 0.17 s |
| **B: pal6g4 (groups of 4)** | 431 MB | 4.503 | 0.000 everywhere | 99.1% | - |
| B + int8 heads (`n6i`) | **384 MB** | 4.503 | 0.000 everywhere | 97.9% | 52.3 s / 0.16 s |
| B + pal8 heads (`n6j`) | 417 MB | - | 0.000 everywhere | 99.2% | 50.6 s / 0.15 s |
| C, D (+ down/o/pw2 at 8) | 443-455 MB | 4.475-4.522 | up to +0.15 on AMI | 99.1-99.2% | - |
| E, F, G (pal6g8, block 23 at 8, int8 heads) | 379-389 MB | 5.9 (one URGENT24 clip loops) | - | 98% | - |

- Groups of 8 made greedy decoding loop on one noisy URGENT24 clip (`fileid_801`); groups of 16 and 4 did not.
- Groups of 4 cost about 25% more first-load compile on the Mac; warm loads are the same. Phone numbers still owed.

### Live streaming: drafted decoder, untimed partials, 2026-12-04

- `DecoderVerify` (modules.py, `--pieces verify --verify-block 16`): the decoder step for 16 tokens in one call,
  same cache layout. PyTorch: same logits as 16 single steps (max diff 4e-5). Nano 8-bit, this Mac: one verify call
  2.92 ms on the Neural Engine vs 2.69 ms for one step (14.7x per token); GPU 6.1 vs 6.7 ms.
- Drafted decoding (`CohereV2WindowRunner.draftedDecode`): the decided tokens plus the next drafted ones per call,
  keeps the longest matching run, always gains the decoder's own next token; a mismatch is taken as one wrong draft
  token. `cohere-v2-parity --draft-check` (draft = first 75% of the window's own tokens, one token changed):
  979/983 quick-subset windows identical, decoder 48.0 s -> 16.9 s (2.8x), calls 38,967 -> 12,150. The 4 others are
  fp16 near-ties where the block call rounds differently from the single step.
- Streaming: partials decode the open window drafted from the previous partial and without timing heads or aligner;
  partial text = committed windows cut at the open window's start + open window text; partials skip silent audio
  (`partialSilenceLevel`, -60 dBFS) and report `stableText` (words two partials agree on). Committed and final windows
  decode without a draft, so the final transcript still equals offline.
- Nano 6-bit (`n6v`), 1 s interval, this Mac: long12_en mean partial 0.15 s -> 0.10 s with the verifier, long12_ja
  0.16 -> 0.10 s; final == offline on both. Words in `stableText` still change in 13 of 107 partials (long12_en):
  real revisions as context grows ("25 to 30" -> "twenty-five to thirty", is/as, commas), so text only settles at
  commit. Next: commit at pauses every 10-15 s in live mode (WER check first), then the iPhone.

### iPhone memory, 2026-12-04

Measured on the 17 Pro Max (iOS 27) with `memory_test.sh --predict-probe` (memory per model file and per step):

- Word timing held three full copies of the CTC scores (frames x 14,965, 26 MB each at 35 s). It now reads the
  output row by row and keeps only the transcript's labels and blank: identical words and times, about -90 MB.
- The first encoder piece took 164 MB of Neural Engine scratch on its first prediction (the whole-window
  subsampler); the other pieces add 8 MB each. `--front-chunk 64` ships the subsampler as `CohereSubsampler`
  (64 frames per call, one frame of context each side, same result as the whole window): 27 MB.
- The step decoder was a second 90 MB copy of the verifier's weights. `--omit decoder_step` ships only the verifier,
  which then takes single tokens and the prompt (rotary tables reach block - 1 past the cache).
- `n6s` (both changes, 384 MB on disk): Neural Engine 663 -> 441 MB, live peak 954 -> 676 MB. Live updates 0.14 s
  per 1 s of audio, final 0.4-0.9 s after the last sample, clips 62x real time; phone output identical to the Mac on
  all 148 clips and both long files. Mac quick set 4.527 (n6i 4.503, PyTorch 4.531), 984/990 windows identical,
  multilingual error unchanged.
- The `^convs_=8 ^sub_linear=8 ^blocks_0_=8` keep list of the 6-bit builds never matched (the subsampler is 2.5 MB,
  the 6-bit size), so n6b/n6i/n6s are 6-bit throughout.

### Mac first load of the shipped nano, 2026-12-08

- In FluidVoice the Nano took 82 s to install: 9 s download, 73.4 s `CohereV2Models.load`. The unified log
  (`ANECompilerService`) puts 65 s on the 4 encoder pieces, 15-17 s each, 3 procedures each (the 5/15/35 s windows),
  compiled one after another; the pal8 decoder took 1.3 s. The Mac was busy then (load average 17-24).
- Cold loads on the M5 Max, macOS 27, each run with its own empty cache (interpreter copy per run, load average ~10),
  `load_probe.load` timing:
  - One encoder piece (`CohereEncoder2`, 3 windows) on the Neural Engine: fp16 7.23 s, pal8 7.55 s, pal6 g16 (`n6a`)
    8.99 s, pal6g4 (`n6s`, shipped) 11.29 s. Warm 0.09 s.
  - Shipped 4 encoder pieces on the Neural Engine: one by one 46.4 s; four threads at once 45.5 s (finished at 11.4,
    34.2, 45.5, 45.5 s). `ANECompilerService` takes one compile at a time, so loading pieces in parallel saves nothing.
  - Shipped 4 encoder pieces on `CPU_AND_GPU`: 3.6 s cold, footprint 344 MB (278 MB on the Neural Engine).
- Neon's call: keep the one `n6s` bundle and run its encoder on the GPU on Macs (decoder and cross-KV on the Neural
  Engine, timing heads on CPU). Before switching, check in this order: cold load and peak footprint on a 35 s window,
  encoder time per window shape, 250-clip multilingual parity, the 990-clip English subset and the 11 long files.
  Fallback if the GPU path fails: `nano-phone-pal8` on the GPU.
- `load_probe.py` and `parity.py` still expect `decoder_step`; `n6s` has `decoder_verify` and a subsampler.
- The phone pays the same first compile: on the 17 Pro Max (phone-runs, fresh installs on 12-04) the first load took
  59.6-60.8 s for 6-bit grouped builds (n6i, n6v), 40.0 s for nano-phone-pal8 and 44.8 s for nano-phone-fp16; later
  loads 0.3-0.7 s. The `n6s-cold` run (0.3 s) came after `n6s-mem-probe`, so it was already compiled.
- Owner decision (12-08): the Nano stays on the Neural Engine on the Mac too, no GPU. Neon's Neural-Engine-only plan:
  one multifunction model per piece (`w15` first, `w35` compiled in the background) if Core ML compiles only the
  requested function, with a pal8 encoder; else pal8 with one or two windows. First test: does
  `CompiledMLModel(..., function_name=)` compile only that function cold.
- Other models pay a first compile too (cold, Neural Engine, this Mac): Parakeet TDT 0.6B v3 encoder (one piece, fixed
  15 s input, 6-bit) 19.1 s; nano `coreml-pal8` (one 24-block piece, one 35 s window, pal8) 23.1 s, against 30.2 s
  for the four 3-window pal8 pieces. Most of the cost is the 35 s shape; the 5 s and 15 s shapes add ~25%.
- Upstream FluidAudio (#1234, 12-07) ships Cohere Transcribe 2.0 Nano (public, Apache-2.0, released 12-07) as one
  encoder with a fixed `[1, 128, 3500]` input (35 s), per-channel INT8 weights (345 MB), FP16 decoder, both on the
  Neural Engine, and no warm-up; it reports 70-95 ms per 35 s window on an M5 Pro.
