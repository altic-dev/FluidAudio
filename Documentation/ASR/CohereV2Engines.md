# Cohere v2 on two engines: Core ML and Metal

Status: design, 2026-12-10. Nothing here is built yet.

## Goal

- Default stays Core ML (Neural Engine for Nano, GPU for 2B): low power.
- An opt-in "Fast mode" runs the same models on hand-written Metal kernels ported from cohere-metal
  (BradleyFarquharson/cohere-metal, MIT).
- Every feature FluidVoice uses works the same on both engines. No feature is "Core ML only" or "Metal only".

## What FluidVoice uses today

`CohereV2Provider` is the only caller. It uses these `CohereV2AsrManager` calls:

- `loadModels`, `unload`
- `transcribe(audioSamples:)`: dictation final, dictionary training, word timings
- `transcribe(audioFileAt:)`: file transcription
- `startStream` / `appendStream` / `finishStream` / `cancelStream`: live partials, then a final transcript equal to
  `transcribe(audioSamples:)` on the whole recording
- Word times (`transcription.words`): meetings depend on them (`supportsWordTimings`, turn merge gaps)

The manager owns window planning, merging, retries and streaming. It sends the open window to
`CohereV2WindowRunner.preview` and uses `run` for fresh final decodes.

## When a preview can become final

The Metal decoder is greedy. The stream keeps one decoded preview with its sample range, an encoder generation
and the two intermediate tensors needed for timing. If the range and generation still match, Stop runs the timing
heads and aligns the words without another encode or decode. The same rule applies when an open window closes.
Later audio, a different window boundary or an intervening encode requires a fresh decode. Core ML can use draft
tokens for previews and always decodes the final window without a draft. Both paths still merge and retry gaps.

This is windowed streaming. The feature extractor normalizes each mel bin across the window and seeds dither
from the sample count. Appending even a short tail can change earlier features. Reusing earlier decoder state
unconditionally would risk changing the last words.

## Compact Metal weights

The 2B export stores two signed weights per byte with one scale per 16 weights and one scale per row.
The GPU expands a matrix to int8 immediately before its multiplication. The serial compute pass reuses a
subsampling buffer after its last input read, allocating a larger workspace only if the largest matrix needs it.
The decoder remains int8. The archive size, Metal allocations and process footprint are separate measurements.

## Where the line goes

The interface sits below the window, at the neural network. Everything that is not a tensor op stays shared, so
the two engines cannot drift:

Shared, one copy (`CohereV2WindowPipeline`, today's `CohereV2WindowRunner` minus Core ML):
- window length check, prompt tokens (`manifest.promptTokens`), language and mode validation
- log-mel features (`CohereV2FeatureExtractor`, CPU)
- token ids to text (`CohereV2Vocabulary`)
- the "no speech" check (`CohereV2NoSpeechCheck`, below)
- speech frames from CTC logits (`speechFrameCenters`), word times (`CohereV2WordTimer`)
- the `CohereV2WindowTranscript` it returns, timings
- everything in `CohereV2AsrManager` (plan, merge, retries, streaming)

Per engine (the protocol). Reviewed by Neon and Astra on 2026-12-10; their changes are folded in.

```swift
@available(macOS 15, iOS 18, *)
protocol CohereV2Network: AnyObject {
    /// Engine-owned state of one encoded window (typed, so a window from one engine can never reach another).
    associatedtype Encoded
    /// Encoder and cross-attention keys/values. `features` are the shared, already normalized log-mel; the engine
    /// reads `features.validFrames` rows. With `timed`, keeps what `timingHeads` needs. Fills `timings.encoder` and
    /// `timings.crossKV`.
    func encode(_ features: CohereV2FeatureExtractor.Features, timed: Bool,
                timings: inout CohereV2WindowTranscript.Timings) throws -> Encoded
    func validEncoderFrames(_ window: Encoded) -> Int
    /// Greedy decode after `prompt`: positions 0..<cacheLength are fed, the token predicted at every position from
    /// `prompt.count - 1` on counts, decoding stops at the end token, or as `options` say (`speechOnly` bans
    /// `prompt[0]` at the first generated position, `maxTokens` stops early, `scored` fills `logProbs`). `draft` is a
    /// hint only: the tokens must be exactly the plain greedy result with or without it.
    func decode(_ window: Encoded, prompt: [Int], draft: [Int], options: CohereV2DecodeOptions) throws
        -> CohereV2Decoded
    /// The CTC and word-boundary heads for a window encoded with `timed`. Called after `decode`, and only when the
    /// window has text, as today.
    func timingHeads(_ window: Encoded) throws -> CohereV2HeadLogits
}

struct CohereV2Decoded { let tokens: [Int]; let capped: Bool; let steps: Int; let ended: Bool; let logProbs: [Float] }

/// Read row by row: a 35 s window has ~26 MB of CTC logits, which is never copied whole.
struct CohereV2HeadLogits {
    let ctcClasses: Int
    let forEachCTCRow: (_ rows: Int, _ body: (UnsafeBufferPointer<Float>) -> Void) throws -> Void
    let boundary: [Float]  // validMelFrames x 2
}
```

The shared window runner is generic over the network (`CohereV2WindowRunner<Network>`); the manager holds it as
`any CohereV2WindowRunning` (`manifest`, `featureExtractor`, `run`).

Both engines must fill every field. There are no capability flags: an engine that cannot produce word-timing
logits for a model does not ship for that model.

## Model folders

One manifest format (`cohere_v2.json`) for both, so the shared host files are the same:
- shared: `tokenizer.json`, `tokenizer_config.json`, `ctc_vocab.json`, `mel_filters.bin`, the manifest
- Core ML folder: today's `.mlmodelc` pieces
- Metal folder: `weights.bin` + `index.json` from the cohere-metal export, listed under a new `metal` entry
- The manifest's Core ML file entries become optional; `requiredFiles` / `modelsExist` take the engine.
- A manifest without an engine entry is Core ML (every folder installed today keeps loading unchanged).
- At load, `index.json` is checked against `cohere_v2.json` (layers, dims, vocab size, end token, timing layers,
  CTC classes, blank); any mismatch is a load error, never a silent difference.

`CohereV2AsrManager.loadModels(from:engine:)` with `engine: .coreML(computeUnits) | .metal`; the old signature means
`.coreML`.

## Engine choice and fallback (FluidVoice)

- Fast mode is off by default and selected separately for each model.
- Metal is used only when all hold: Fast mode on, macOS 26 or later, the model's Metal folder is complete and
  loads. Otherwise Core ML, with a log line saying why.
- Metal can load on its own. An existing Core ML folder remains available for fallback.
- If Metal fails to load, the same preparation tries Core ML and may need to download it.
- Toggling Fast mode never swaps the engine mid-recording: the change applies when the provider next prepares
  (same path as a model change).
- Deleting the model deletes both folders.

## "No speech" answers

The model says a window holds no speech by writing the decoder start token (`prompt[0]`, 13764) as the first
generated token, then the end token. Real speech sometimes gets that answer too: FLEURS `vi_vn_0071` comes back empty
from Metal, from Core ML with `auto`, and from Cohere's own fp32 PyTorch reference; one 26.8 s dictation came back
empty in the app. Banning the token everywhere (as `begin_suppress_tokens` does) is wrong: over silence and noise the
decoder then writes made-up phrases ("Thank you.", "What?", "I mean, I'm not sure"). Loudness does not tell the two
apart either (silent retry gaps reach -24 dBFS at the 95th percentile, quiet real speech -44 dBFS).

Two numbers do, the same two Whisper uses (no-speech probability and transcript confidence), with thresholds measured
on this model. Over 120 windows on both Nano engines (the missed clips, silent gaps in 12 long real dictations, synthetic
noise):
- missed speech: p(no speech) 0.59-0.99; decoded with the start token banned, it runs past 16 tokens with a mean
  log-probability of -0.004 to -0.11.
- silence and noise: p(no speech) mostly above 0.999. Forced, the decoder either ends early on a stock phrase
  ("Thank you.", "Yeah.", the latter at -0.008 over steady room noise) or runs on with a mean of -0.24 or lower
  (lyrics, loops).

So when a window's text is empty and its first token is the start token, the shared runner (`CohereV2NoSpeechCheck`)
keeps the answer if p(no speech) is above 0.999; otherwise it decodes 16 tokens with the token banned, and replaces the
answer (decoded to the end) only if those 16 tokens did not end and their mean log-probability is at least -0.15. Both
engines return per-token log-probabilities (Core ML on the CPU from the logits rows, Metal in the head's argmax kernels
as a running softmax sum); they agree with Cohere's fp32 reference to about 0.05.

## Things that would break, and the rule that prevents each

| Risk | Rule |
|---|---|
| Different text between engines from detokenizing differently | Text always comes from the shared `CohereV2Vocabulary` |
| Different inputs (Metal GPU mel has no dither, fp32 fast-math stats) | Shared CPU features; Metal kernels read normalized features (its `melStats` normalization removed in `sub_conv0` and `align_mel_cols`), `T = features.validFrames` |
| Different word times / meetings lose times | Word timer is shared; an engine ships for a model only with that model's timing heads |
| Long audio joins differently | Engines only see one window; plan, merge, retries are shared |
| Metal's own loop recovery and silence skip change behavior | Not ported; if wanted, added to the shared manager for both |
| Off-by-one decode length cap | Contract above; Metal port follows Core ML's position rule |
| Speech dropped as "no speech", or silence written as made-up words | Shared `CohereV2NoSpeechCheck` (above); both engines ban the token and score the same way |
| Prompt longer than Metal's 8 prefill rows | Thrown `CohereV2Error`, never out-of-bounds |
| Very short retry windows (T < 2) on Metal | Tested; same empty-window rule as Core ML |
| Builds break on CI (Xcode 16 SDK has no Metal 4 symbols) | Metal 4 code inside `#if compiler(>=6.2)`; older SDKs build a stub that reports Metal unavailable |
| Builds break for macOS 14 / iOS 17 users | Separate internal target, every type `@available(macOS 15, iOS 18, *)`, Metal 4 paths behind `#available(macOS 26, iOS 26, *)` |
| Older GPUs on macOS 26 (iPhones and iPads below A17) | Load checks the GPU family the kernels need; otherwise Core ML |
| Crash instead of fallback | No force unwraps or `fatalError` in the port; every Metal allocation, library and pipeline failure throws |
| Shader compile at first load blocks the UI | Load runs off the main actor, reports progress, checks cancellation |
| A load finishing after `unload` reinstalls an engine | Load generation check; regression test |
| Thread safety | Networks run only inside the `CohereV2AsrManager` actor, as today |
| Accuracy loss from different quantization | Metal weights scored against Core ML on our sets before Fast mode ships for a model |
| 2B fp16 over the 4 GiB Metal buffer limit once timing heads are added | 2B Metal uses quantized weights (scored) or split buffers; checked against `device.maxBufferLength` at load |
| 2B timing heads not in the Metal export, kernels hard-coded to Nano's 768 dims, 2B residuals reach ~6,800 | Port and check fp16 range before 2B Fast mode |
| Memory doubling | One engine loaded at a time; switching unloads the other first |
| Runtime GPU error mid-session | Error surfaces to the caller like a Core ML failure; the next prepare falls back to Core ML |

## Porting the kernels

- Vendored into this repo as target `CohereV2Metal` (kernels, GPU helpers, encoder and decoder), with its MIT
  license and a provenance note (upstream commit). Not a package dependency: FluidAudio supports macOS 14 / iOS 17
  and cohere-metal requires 15 / 18, which SwiftPM rejects for a dependency.
- Their `Engine.transcribe`, long-audio split, CLI, beam search and compact model are not ported.
- Changes to the port: take host features instead of audio, expose the timing heads' raw logits, take the prompt
  and a position cap from the caller, return each predicted token's log-probability (the head's argmax pairs carry
  a softmax sum), and ban one token at the first generated position on request.

## Tests (run against both engines)

- Window level, same clips: token match rate, text WER between engines, words non-empty and in order,
  speech frames within one frame.
- Manager level, both engines: stream final == `transcribe(audioSamples:)`; cancel mid-stream; unload mid-load;
  long audio (11 long files); languages incl. `zh`/`ja` and `auto`.
- Fallback: Fast mode on below macOS 26, missing Metal folder, corrupt `weights.bin`.
- Scores before shipping: Voice Arena, noisy VA, 990-clip English subset, 250-clip multilingual, speed and peak
  memory on the same Mac.

## Order of work

0. Checks before porting: Xcode 16 build with the Metal target stubbed, iOS generic build, GPU family and buffer
   limits, 2B weight budget.
1. Split `CohereV2WindowRunner` into the shared runner + `CohereV2CoreMLNetwork`; results byte-identical to the
   baseline (tokens, text, word times, speech frames, retries, stream final, drafted window) for Nano and 2B.
   Add `--engine coreml|metal` to the `cohere-v2-*` CLI commands.
2. Port `CohereV2MetalNetwork` for Nano including its timing heads; run every cross-engine test and score Nano.
3. FluidVoice: setting, Metal folder download, engine choice, fallback; real app checks (sandbox, first load,
   dictation, meetings).
4. Metal 2B: weights budget, timing heads, scoring; 2B Fast mode after that.
