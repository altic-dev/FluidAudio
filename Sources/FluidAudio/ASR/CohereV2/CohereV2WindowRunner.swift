import Accelerate
import Foundation

/// One window (at most the model's 35 s) through Cohere ASR v2: features, encoder, timing heads, greedy decoding with
/// the decoder's own cache, then word times.
@available(macOS 15, iOS 18, *)
public struct CohereV2WindowTranscript: Sendable, Codable {
    public let startSample: Int
    public let endSample: Int
    /// Generated tokens after the prompt, without the end token.
    public let tokens: [Int]
    public let text: String
    /// True when the decoder ran out of positions before the end token (a bug to fix, never expected).
    public let capped: Bool
    /// Merge words with times in the recording.
    public let words: [TimedWord]
    /// `(text, start, end)` per timed word, times in the window (the aligner's own output).
    public let wordTimes: [WordTime]
    public let alignmentError: String?
    /// Centers, in the recording, of the CTC frames whose argmax is not blank (speech check for retry windows).
    public let speechFrameCenters: [Double]
    public let timings: Timings

    public struct WordTime: Sendable, Codable, Equatable {
        public let text: String
        public let start: Double
        public let end: Double
    }

    public struct Timings: Sendable, Codable {
        public var features: Double = 0
        public var encoder: Double = 0
        public var timingHeads: Double = 0
        public var crossKV: Double = 0
        public var decoder: Double = 0
        public var decoderSteps: Int = 0
        public var alignment: Double = 0
    }
}

/// What one decode may do besides plain greedy decoding to the end token.
struct CohereV2DecodeOptions: Equatable {
    /// Never choose `prompt[0]` at the first generated position, and leave it out of that position's distribution.
    /// The model writes it there to say a window holds no speech.
    var speechOnly = false
    /// Stop after this many generated tokens (`nil`: at the end token, or when the positions run out).
    var maxTokens: Int? = nil
    /// Fill `CohereV2Decoded.logProbs`.
    var scored = false
    /// When `scored` is true, only compute the log-probability for the first generated token (and only if
    /// needed for the no-speech check), avoiding per-token full-vocab softmax on CPU.
    var scoreFirstTokenOnly = false
}

/// The model answers "no speech" with the decoder start token at the first generated position. Real speech sometimes
/// gets that answer too (FLEURS vi_vn_0071 and pt_br_0022 on Nano come back empty), so an answer the decoder is not
/// near-certain of is checked: the first `tokens` tokens are decoded without the start token, and their transcript
/// replaces the answer only when it is long and sure. Measured on both Nano engines (120 windows: misses, silent gaps
/// in long real dictations, noise):
/// - missed speech: p(no speech) 0.59-0.99; the forced decode runs past 16 tokens with a mean log-probability of
///   -0.004 to -0.11.
/// - silence and noise: p(no speech) mostly above 0.999; forced decodes either end early on a stock phrase
///   ("Thank you.", "Yeah." with a mean up to -0.008) or run on with a mean of -0.24 or lower (lyrics, loops).
enum CohereV2NoSpeechCheck {
    /// Above this probability the "no speech" answer is kept unchecked.
    static let maxNoSpeechProbability: Float = 0.999
    static let tokens = 16
    static let minMeanLogProb: Float = -0.15

    /// `noSpeech` (a scored decode) checked as above, with `decode` decoding the same window after the same prompt.
    /// The steps of every decode are counted.
    static func check(
        _ noSpeech: CohereV2Decoded, draft: [Int],
        decode: (_ draft: [Int], _ options: CohereV2DecodeOptions) throws -> CohereV2Decoded
    ) throws -> CohereV2Decoded {
        guard let answer = noSpeech.logProbs.first, answer <= log(Self.maxNoSpeechProbability) else {
            return noSpeech
        }
        let probe = try decode(draft, CohereV2DecodeOptions(speechOnly: true, maxTokens: Self.tokens, scored: true))
        let steps = noSpeech.steps + probe.steps
        guard !probe.ended, probe.tokens.count == Self.tokens,
            probe.logProbs.reduce(0, +) / Float(probe.logProbs.count) >= Self.minMeanLogProb
        else {
            return CohereV2Decoded(
                tokens: noSpeech.tokens, capped: noSpeech.capped, steps: steps, ended: noSpeech.ended,
                logProbs: noSpeech.logProbs)
        }
        let full = try decode(probe.tokens, CohereV2DecodeOptions(speechOnly: true, scored: true))
        return CohereV2Decoded(
            tokens: full.tokens, capped: full.capped, steps: steps + full.steps, ended: full.ended,
            logProbs: full.logProbs)
    }
}

/// Greedy decoder output after the prompt, without the end token.
struct CohereV2Decoded {
    let tokens: [Int]
    /// The decoder ran out of positions before the end token.
    let capped: Bool
    let steps: Int
    /// The end token was predicted (false when `maxTokens` or the positions stopped decoding first).
    let ended: Bool
    /// With `scored`: the log-probability of each predicted token, `tokens` then the end token when `ended`.
    let logProbs: [Float]
}

/// The timing heads' output for one window. CTC logits are read row by row: a 35 s window holds ~26 MB of them,
/// which is never copied whole.
struct CohereV2HeadLogits {
    let ctcClasses: Int
    /// Word boundary logits, `validMelFrames x 2`, row-major.
    let boundary: [Float]
    /// Calls `body` with each of the first `rows` CTC rows as float32.
    let forEachCTCRow: (_ rows: Int, _ body: (UnsafeBufferPointer<Float>) -> Void) throws -> Void
}

/// The neural network parts of Cohere ASR v2 on one engine (Core ML, Metal). Everything that is not a network call
/// (features, prompt, text, speech frames, word times, and everything above one window) is shared, so engines cannot
/// differ there. Every engine implements every call for every model it loads; there are no optional parts.
/// Calls come from one window at a time, inside `CohereV2AsrManager`.
@available(macOS 15, iOS 18, *)
protocol CohereV2Network: AnyObject {
    /// Only a greedy preview whose GPU state is still current can supply final word times.
    var supportsPreviewReuse: Bool { get }
    func isCurrent(_ window: Encoded) -> Bool

    /// One encoded window, owned by the engine.
    associatedtype Encoded

    /// Optional direct PCM-to-encoder fast path (e.g. GPU mel + encoder in one command buffer).
    /// Returns `nil` to fall back to the shared CPU `CohereV2FeatureExtractor`.
    func encode(
        samples: [Float], timed: Bool, timings: inout CohereV2WindowTranscript.Timings
    ) throws -> (encoded: Encoded, validFrames: Int)?

    /// Encoder and cross-attention keys and values of one window. `features` are the shared normalized log-mel
    /// (`features.validFrames > 1`). With `timed`, keeps what `timingHeads` needs. Fills `timings.encoder` and
    /// `timings.crossKV` (and may add to `timings.features` for input copies).
    func encode(
        _ features: CohereV2FeatureExtractor.Features, timed: Bool, timings: inout CohereV2WindowTranscript.Timings
    ) throws -> Encoded

    /// Optional post-decode timing adjustment for pipelined async encoders.
    func finalizeTimings(_ window: Encoded, timings: inout CohereV2WindowTranscript.Timings)

    func validEncoderFrames(_ window: Encoded) -> Int

    /// Greedy decoding after `prompt`: positions `0..<cacheLength` are fed one after another, the token predicted at
    /// each position from `prompt.count - 1` on is appended, and decoding stops at the end token (`capped` when the
    /// positions run out first) or as `options` say. `draft` is a hint only: the tokens are the plain greedy result
    /// with or without it.
    func decode(
        _ window: Encoded, prompt: [Int], draft: [Int], options: CohereV2DecodeOptions
    ) throws -> CohereV2Decoded

    /// The CTC and word boundary heads of a window encoded with `timed`, run after `decode`.
    func timingHeads(_ window: Encoded) throws -> CohereV2HeadLogits
}

@available(macOS 15, iOS 18, *)
extension CohereV2Network {
    var supportsPreviewReuse: Bool { false }
    func isCurrent(_ window: Encoded) -> Bool { false }
    func encode(
        samples: [Float], timed: Bool, timings: inout CohereV2WindowTranscript.Timings
    ) throws -> (encoded: Encoded, validFrames: Int)? { nil }
    func finalizeTimings(_ window: Encoded, timings: inout CohereV2WindowTranscript.Timings) {}
}

/// Kept by a single actor-owned stream. The closure holds only a window handle and its tokens, never PCM.
@available(macOS 15, iOS 18, *)
struct CohereV2Preview {
    let window: CohereV2WindowTranscript
    var finalize: (() throws -> CohereV2WindowTranscript?)?
}

/// What `CohereV2AsrManager` needs from a loaded model, whatever engine runs it.
@available(macOS 15, iOS 18, *)
protocol CohereV2WindowRunning: AnyObject {
    var manifest: CohereV2Manifest { get }
    var featureExtractor: CohereV2FeatureExtractor { get }

    func preview(
        samples: [Float], startSample: Int, language: String, mode: CohereV2TranscriptMode, draft: [Int]
    ) throws -> CohereV2Preview

    func runWindow(
        samples: [Float], startSample: Int, language: String, mode: CohereV2TranscriptMode,
        timingMode: CohereV2WordTimer.Mode, draft: [Int], timed: Bool
    ) throws -> CohereV2WindowTranscript
}

@available(macOS 15, iOS 18, *)
extension CohereV2WindowRunning {
    /// - Parameter startSample: where `samples` starts in the recording (word times are shifted by it).
    /// - Parameter draft: tokens this window probably produces (an earlier decode of the same window start); the
    ///   decoder may check them in blocks instead of one token per call. The result is the decoder's own greedy output
    ///   either way.
    func run(
        samples: [Float], startSample: Int, language: String, mode: CohereV2TranscriptMode,
        timingMode: CohereV2WordTimer.Mode = .boundaryHead, draft: [Int] = [], timed: Bool = true
    ) throws -> CohereV2WindowTranscript {
        try self.runWindow(
            samples: samples, startSample: startSample, language: language, mode: mode, timingMode: timingMode,
            draft: draft, timed: timed)
    }
}

/// One window through any engine: the shared steps around the engine's network calls.
@available(macOS 15, iOS 18, *)
final class CohereV2WindowRunner<Network: CohereV2Network>: CohereV2WindowRunning {
    let manifest: CohereV2Manifest
    let vocabulary: CohereV2Vocabulary
    let featureExtractor: CohereV2FeatureExtractor
    let timer: CohereV2WordTimer?
    let network: Network

    init(
        manifest: CohereV2Manifest, vocabulary: CohereV2Vocabulary, melFilters: [Float],
        wordPieces: CohereV2WordPieces?, network: Network
    ) throws {
        self.manifest = manifest
        self.vocabulary = vocabulary
        self.featureExtractor = try CohereV2FeatureExtractor(mel: manifest.mel, filters: melFilters)
        self.timer = wordPieces.map { CohereV2WordTimer(pieces: $0, manifest: manifest) }
        self.network = network
    }

    /// Core ML returns autoreleased output buffers; without a pool per window and per decoder step they pile up in a
    /// long-running task until the GPU runs out of IOSurfaces.
    func runWindow(
        samples: [Float], startSample: Int, language: String, mode: CohereV2TranscriptMode,
        timingMode: CohereV2WordTimer.Mode, draft: [Int], timed: Bool
    ) throws -> CohereV2WindowTranscript {
        try autoreleasepool {
            try self.decodeWindow(
                samples: samples, startSample: startSample, language: language, mode: mode, timingMode: timingMode,
                draft: draft, timed: timed, preview: false
            ).window
        }
    }

    func preview(
        samples: [Float], startSample: Int, language: String, mode: CohereV2TranscriptMode, draft: [Int]
    ) throws -> CohereV2Preview {
        try autoreleasepool {
            let reuse = self.timer != nil && self.network.supportsPreviewReuse
            return try self.decodeWindow(
                samples: samples, startSample: startSample, language: language, mode: mode,
                timingMode: .boundaryHead, draft: draft, timed: false, preview: reuse)
        }
    }

    private func decodeWindow(
        samples: [Float], startSample: Int, language: String, mode: CohereV2TranscriptMode,
        timingMode: CohereV2WordTimer.Mode, draft: [Int], timed: Bool, preview: Bool
    ) throws -> CohereV2Preview {
        let manifest = self.manifest
        guard samples.count <= manifest.windowSamples else {
            throw CohereV2Error.predictionFailed(
                "window of \(samples.count) samples is longer than the model's \(manifest.windowSamples)")
        }
        let prompt = try manifest.promptTokens(language: language, mode: mode)
        var timings = CohereV2WindowTranscript.Timings()
        var clock = Date()
        func lap() -> Double {
            let now = Date()
            defer { clock = now }
            return now.timeIntervalSince(clock)
        }
        let endSample = startSample + samples.count
        let expectedValidFrames = samples.count / manifest.mel.hopLength
        guard expectedValidFrames > 1 else {
            timings.features = lap()
            return CohereV2Preview(
                window: CohereV2WindowTranscript(
                    startSample: startSample, endSample: endSample, tokens: [], text: "", capped: false, words: [],
                    wordTimes: [], alignmentError: nil, speechFrameCenters: [], timings: timings))
        }
        let encoded: Network.Encoded
        let frames: Int
        if let direct = try self.network.encode(samples: samples, timed: timed || preview, timings: &timings) {
            encoded = direct.encoded
            frames = direct.validFrames
            timings.features = 0
            _ = lap()
        } else {
            let features = self.featureExtractor.features(samples: samples)
            guard features.validFrames > 1 else {
                timings.features = lap()
                return CohereV2Preview(
                    window: CohereV2WindowTranscript(
                        startSample: startSample, endSample: endSample, tokens: [], text: "", capped: false, words: [],
                        wordTimes: [], alignmentError: nil, speechFrameCenters: [], timings: timings))
            }
            timings.features = lap()
            encoded = try self.network.encode(features, timed: timed || preview, timings: &timings)
            frames = features.validFrames
            _ = lap()
        }
        var generated = try self.network.decode(
            encoded, prompt: prompt, draft: draft, options: .init(scored: true, scoreFirstTokenOnly: true))
        if generated.tokens.first == prompt[0], self.vocabulary.text(of: generated.tokens).isEmpty {
            generated = try CohereV2NoSpeechCheck.check(generated, draft: draft) { draft, options in
                try self.network.decode(encoded, prompt: prompt, draft: draft, options: options)
            }
        }
        timings.decoder = lap()
        self.network.finalizeTimings(encoded, timings: &timings)
        timings.decoderSteps = generated.steps

        let text = self.vocabulary.text(of: generated.tokens)
        let window = CohereV2WindowTranscript(
            startSample: startSample, endSample: endSample, tokens: generated.tokens, text: text,
            capped: generated.capped, words: [], wordTimes: [], alignmentError: nil, speechFrameCenters: [],
            timings: timings)
        if preview {
            return CohereV2Preview(window: window) { [self] in
                guard self.network.isCurrent(encoded) else { return nil }
                return try self.align(window, encoded: encoded, frames: frames, language: language, mode: timingMode)
            }
        }
        guard timed else { return CohereV2Preview(window: window) }
        return CohereV2Preview(
            window: try self.align(window, encoded: encoded, frames: frames, language: language, mode: timingMode))
    }

    private func align(
        _ window: CohereV2WindowTranscript, encoded: Network.Encoded, frames: Int, language: String,
        mode: CohereV2WordTimer.Mode
    ) throws -> CohereV2WindowTranscript {
        var timings = window.timings
        let validEncoderFrames = self.network.validEncoderFrames(encoded)
        let offset = Double(window.startSample) / Double(manifest.sampleRate)
        let text = window.text
        let started = Date()
        guard let timer = self.timer else {
            throw CohereV2Error.invalidModel("word timing was not loaded")
        }
        let heads = try self.network.timingHeads(encoded)
        let alignmentStart = Date()
        timings.timingHeads = alignmentStart.timeIntervalSince(started)
        let speech = try Self.speechFrameCenters(
            heads, frames: validEncoderFrames, blank: manifest.timing.blank,
            frameSeconds: Double(manifest.subsamplingFactor * manifest.mel.hopLength) / Double(manifest.sampleRate),
            offset: offset)
        let timed =
            text.isEmpty
            ? CohereV2WordTimer.Result(times: [], words: [], error: nil)
            : try timer.time(
                text: text, language: language,
                ctcColumns: { classes in
                    var columns = CohereV2WordTimer.CTCColumns(classes: classes, frames: validEncoderFrames)
                    try heads.forEachCTCRow(validEncoderFrames) { columns.append(row: $0) }
                    return columns
                },
                boundaryLogits: heads.boundary, validMelFrames: frames, mode: mode,
                offset: offset)
        timings.alignment = Date().timeIntervalSince(alignmentStart)
        return CohereV2WindowTranscript(
            startSample: window.startSample, endSample: window.endSample, tokens: window.tokens, text: text,
            capped: window.capped, words: timed.words,
            wordTimes: timed.times.map { .init(text: $0.text, start: $0.start, end: $0.end) },
            alignmentError: timed.error, speechFrameCenters: speech, timings: timings)
    }

    static func speechFrameCenters(
        _ heads: CohereV2HeadLogits, frames: Int, blank: Int, frameSeconds: Double, offset: Double
    ) throws -> [Double] {
        var centers: [Double] = []
        var frame = 0
        try heads.forEachCTCRow(frames) { row in
            guard let base = row.baseAddress else { return }
            var best: Float = 0
            var index: vDSP_Length = 0
            vDSP_maxvi(base, 1, &best, &index, vDSP_Length(row.count))
            if Int(index) != blank {
                centers.append(offset + (Double(frame) + 0.5) * frameSeconds)
            }
            frame += 1
        }
        return centers
    }
}

@available(macOS 15, iOS 18, *)
extension CohereV2WindowRunner where Network == CohereV2CoreMLNetwork {
    convenience init(models: CohereV2Models) throws {
        try self.init(
            manifest: models.manifest, vocabulary: models.vocabulary, melFilters: models.melFilters,
            wordPieces: models.wordPieces, network: try CohereV2CoreMLNetwork(models: models))
    }
}
