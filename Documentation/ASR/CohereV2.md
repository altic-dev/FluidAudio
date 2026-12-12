# Cohere ASR v2 on Core ML

Cohere ASR v2 (Cohere Transcribe 2.0, Apache-2.0) in FluidAudio: one model family, two sizes (2B and the 0.5B
"nano"), same code for Mac and iOS. Results and history live in `CohereV2Plan.md`; the long-audio rules in
`LongAudioMerge.md`.

## Use it

```swift
let manager = CohereV2AsrManager()
try await manager.loadModels(from: modelFolder)            // either size; the folder's manifest says which
let result = try await manager.transcribe(audioSamples: samples, language: "ja", mode: .verbatim)
result.text      // whole recording, any length
result.words     // MergedWord: text, start, end (seconds), window
```

- `language`: `ar de el en es fr it ja ko nl pl pt vi zh`, or `auto`. `mode`: `.verbatim` keeps fillers, `.clean`
  drops them.
- Up to 35 s is one window. Longer audio: windows planned at quiet points, words timed per window, joined by time,
  gaps the CTC head heard but no window wrote down decoded again (two rounds). `transcribeWindow` runs one window.
- Live: `startStream(language:)`, `appendStream(_:)` returns a partial every `partialIntervalSeconds` of new audio,
  `finishStream()` returns the final transcript, which equals `transcribe` on the same audio.

CLI (macOS):

```bash
swift run -c release fluidaudiocli cohere-v2-transcribe audio.wav --model-dir <folder> --language en [--output out.json]
swift run -c release fluidaudiocli cohere-v2-benchmark --model-dir <folder> --dataset fleurs --languages en_us,ja_jp
swift run -c release fluidaudiocli cohere-v2-stream audio.wav --model-dir <folder> --interval 2
swift run -c release fluidaudiocli cohere-v2-parity --model-dir <folder> --clips clips.jsonl --out results.jsonl
```

Without `--model-dir` the commands look in `~/Library/Application Support/FluidAudio/Models/cohere-asr-v2-<size>`
(`--size 2b|nano`). There is no download: the preview must not be hosted.

## Model folder

Written by `Tools/cohere-v2-coreml/convert.py`; the same layout for both sizes.

| File | What |
|---|---|
| `cohere_v2.json` | manifest: sizes, mel settings, window, decoder shape and cache length, prompt tokens, timing settings |
| `CohereEncoder.mlmodelc` | features `[1, 3501, 128]` + mask -> encoder output and the blocks the timing heads read |
| `CohereTimingHeads.mlmodelc` | fp32: CTC (word timestamp) logits `[1, 438, 14965]`, boundary logits `[1, 3501, 2]` |
| `CohereCrossKV.mlmodelc` | encoder output -> cross-attention keys and values of every decoder layer |
| `CohereDecoderStep.mlmodelc` | one token; the caller owns the self-attention cache `[layers, 4, 352, 128]` |
| `tokenizer.json`, `tokenizer_config.json` | the checkpoint's tokenizer (pieces for the aligner) |
| `ctc_vocab.json` | the CTC head's vocabulary, built from the tokenizer by the processor's rule |
| `mel_filters.bin` | the feature extractor's slaney filterbank, float32 `[128, 257]` |

- The decoder cache length comes from the decoder-room rule (`LongAudioMerge.md`): 6 prompt tokens +
  ceil(35 s x 6.5 tokens/s x 1.5) = 348, rounded up to 352. The runtime reads it from the decoder's `self_keys`
  input and checks it against the manifest.
- Mac build: everything fp32 on the GPU (`CohereV2ComputeUnits.gpu`). fp16 drifts; see "Precision" below.

## How it matches PyTorch

- Features in Swift (`CohereV2FeatureExtractor`): the processor's seeded dither (`TorchCpuRandom` replays
  `torch.randn` after `manual_seed(sample count)`), pre-emphasis, centred STFT, the shipped filterbank,
  `log(x + 2^-24)`, per-bin normalization over the valid frames.
- Fixed 35 s shapes with masks: the subsampling, attention and convolution masks of the reference, and the boundary
  head's GroupNorm over valid frames only (the reference runs it on the unpadded clip).
- RMSNorm divides each row by its largest magnitude first, so it cannot overflow in fp16; in fp32 it changes nothing.
- Aligner in Swift (`CohereV2WordTimer`): the processor's CTC labels per word, Viterbi CTC alignment with torchaudio's
  tie-breaking, `merge_tokens`, then `_place_word_boundaries` in doubles. Byte pieces are joined into whole
  characters for the merge words.
- Tokenization of the aligner goes through swift-transformers with the shipped `tokenizer.json`; it agreed with the
  Python tokenizer on every parity clip.

## Precision

The encoder's residual stream reaches about 6,800 on some frames (2B), and a small change early on grows through
the 48 blocks: with every block in fp16 the encoder output differs by up to 0.66 (of 0.97) and the CTC logits by
thousands on such frames. Every kind of sublayer (feed-forward, attention, convolution) causes it when run in fp16
alone, so there is no single part to keep in fp32: the encoder is fp32. The decoder in fp16 flips near-ties (a
Japanese comma on Cohere's own parity clip), and its fp32 step is as fast on the Mac GPU, so it is fp32 too.

## Phone build (Neural Engine)

The same runtime loads a phone folder; only its manifest differs. Results and choices: `CohereV2Plan.md`, "Phone
build (nano)".

| Manifest field | Phone build | What the runtime does with it |
|---|---|---|
| `files.encoder_pieces` | `CohereEncoder1..4.mlmodelc`, 6 blocks each | runs them in order: the first takes the features, each later one the previous `hidden_out` and the encoder frame mask; the tapped blocks come from the piece that holds them |
| `windows` | 5 s, 15 s and 35 s (enumerated shapes, one weight copy) | picks the shortest window that holds the audio; long audio still plans 35 s windows |
| `compute_units` | encoder `ane`, timing heads `cpu` (fp32), decoder `ane` | used when the caller passes no compute units |

- The cross-attention keys and values of a shorter window are zero-padded to the decoder's 438 frames (the cross mask
  hides them), so one decoder serves every window.
- Two graph changes make fp16 hold on the Neural Engine (both exact in real arithmetic, both in `modules.py`):
  - SiLU and sigmoid as `x / (1 + exp(-x))`: the Neural Engine's own are coarse tables (`Activations.precise`);
  - weights far below 1 (attention projections, the feed-forward down projections) multiplied by a power of two and
    the output divided by it again, bounded by fp32 output peaks so nothing nears the fp16 limit (`Rescaled`).
- Build:

```bash
cd Datasets/cohere-v2-coreml
../.venv-phone/bin/python ../../Tools/cohere-v2-coreml/convert.py --model nano --encoder fp16 --decoder fp16 \
    --cuts 6 12 18 --windows 5 15 35 --rescale --precise --encoder-weights pal8 --decoder-weights pal8 \
    --runtime-units encoder=ane timing_heads=cpu decoder=ane --out nano/phone/nano-phone-pal8
../../Tools/cohere-v2-coreml/swift_suite.sh nano/phone/nano-phone-pal8 nano/phone/suite-pal8   # Mac checks
../../Tools/cohere-v2-ios-harness/phone_test.sh <device id> nano/phone/nano-phone-pal8          # phone
```

- Without `--encoder-weights pal8` the encoder stays fp16 (`nano-phone-fp16`, the fallback).
- `.venv-phone`: torch 2.7, coremltools 9, scikit-learn and kmeans1d (palettization).
- `ane_drift.py` shows which sublayer of a block drifts on a compute unit; `load_probe.py` times cold and warm loads
  per piece; `timing_table.py` gives stage times per window shape.

## Rebuild and re-check

```bash
cd Datasets/cohere-v2-coreml   # git-ignored: weights, packages, reference dumps
.venv-ref/bin/python ../../Tools/cohere-v2-coreml/reference.py export --model 2b --out 2b/torch
.venv-ref/bin/python ../../Tools/cohere-v2-coreml/reference.py clips --out clips.jsonl
.venv-ref/bin/python ../../Tools/cohere-v2-coreml/reference.py dump --model 2b --clips clips.jsonl --out 2b/ref
.venv/bin/python ../../Tools/cohere-v2-coreml/convert.py --model 2b --encoder fp32 --decoder fp32
.venv-ref/bin/python ../../Tools/cohere-v2-coreml/parity.py --model 2b --coreml 2b/coreml-efp32-dfp32 --out 2b/parity
.venv-ref/bin/python ../../Tools/cohere-v2-coreml/layers.py --model 2b --taps <folder from convert.py --all-taps> ...
fluidaudiocli cohere-v2-parity --model-dir 2b/coreml-efp32-dfp32 --clips clips.jsonl --out 2b/swift/results.jsonl \
    --features-dir 2b/swift/features --long-out 2b/swift/long --long <file.wav> ...
.venv-ref/bin/python ../../Tools/cohere-v2-coreml/swift_check.py --ref 2b/ref --swift 2b/swift/results.jsonl
.venv-ref/bin/python ../../Tools/cohere-v2-coreml/reference.py long --model 2b --ref 2b/ref --clips clips.jsonl --out 2b/ref-long
.venv-ref/bin/python ../../Tools/cohere-v2-coreml/long_check.py --ref 2b/ref-long --swift 2b/swift/long
```

- `.venv-ref`: torch 2.15, torchaudio 2.11, the Transformers tree (`pip install -e ~/Downloads/transformers-cohere-asr-v2`),
  coremltools 9 (prediction only). `.venv`: torch 2.7 + coremltools 9 for conversion.
- `Tools/cohere-v2-coreml/aligner_cases.py` rebuilds the aligner's unit-test cases from a reference dump.
