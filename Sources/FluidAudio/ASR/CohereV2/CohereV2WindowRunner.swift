@preconcurrency import CoreML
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

@available(macOS 15, iOS 18, *)
final class CohereV2WindowRunner {
    let models: CohereV2Models
    let featureExtractor: CohereV2FeatureExtractor
    let timer: CohereV2WordTimer?

    /// Buffers the decoder step reads and writes, made once and reused for every step and window: Core ML writes its
    /// outputs into the backings instead of allocating new arrays per token.
    private let stepBuffers: StepBuffers
    private let verifyBuffers: VerifyBuffers?
    /// The decoder's cross-attention inputs, for windows shorter than the decoder's encoder frames.
    private let crossBuffers: CrossBuffers
    /// Output arrays for the encoder, subsampler, cross-KV and timing-head calls, one set per model and window length,
    /// made from the first call's outputs and reused after it. Without them Core ML allocates new output buffers on every
    /// call; on some macOS versions those IOSurfaces were never freed and piled up until the system ran out.
    private var outputBackings: [BackingKey: MLPredictionOptions] = [:]

    private struct BackingKey: Hashable {
        let model: ObjectIdentifier
        let frames: Int
    }

    private struct CrossBuffers {
        let keys: MLMultiArray
        let values: MLMultiArray
    }

    private struct VerifyBuffers {
        let tokens: MLMultiArray
        let position: MLMultiArray
        let logits: MLMultiArray
        let newKeys: MLMultiArray
        let newValues: MLMultiArray
        let options: MLPredictionOptions
        let block: Int
    }

    private struct StepBuffers {
        let keys: MLMultiArray
        let values: MLMultiArray
        let token: MLMultiArray
        let position: MLMultiArray
        let crossMask: MLMultiArray
        let logits: MLMultiArray
        let newKeys: MLMultiArray
        let newValues: MLMultiArray
        let options: MLPredictionOptions
    }

    init(models: CohereV2Models) throws {
        self.models = models
        let dec = models.manifest.decoder
        let cacheShape = [dec.layers, dec.kvHeads, models.cacheLength, dec.headDim].map { NSNumber(value: $0) }
        let rowShape = [dec.layers, dec.kvHeads, 1, dec.headDim].map { NSNumber(value: $0) }
        let logits = try MLMultiArray(shape: [1, NSNumber(value: dec.vocabSize)], dataType: .float32)
        let newKeys = try MLMultiArray(shape: rowShape, dataType: models.decoderCacheType)
        let newValues = try MLMultiArray(shape: rowShape, dataType: models.decoderCacheType)
        let options = MLPredictionOptions()
        options.outputBackings = ["logits": logits, "new_keys": newKeys, "new_values": newValues]
        self.stepBuffers = StepBuffers(
            keys: try MLMultiArray(shape: cacheShape, dataType: models.decoderCacheType),
            values: try MLMultiArray(shape: cacheShape, dataType: models.decoderCacheType),
            token: try MLMultiArray(shape: [1], dataType: .int32),
            position: try MLMultiArray(shape: [1], dataType: .int32),
            crossMask: try MLMultiArray(
                shape: [1, NSNumber(value: models.manifest.encoderFrames)], dataType: .float32),
            logits: logits, newKeys: newKeys, newValues: newValues, options: options)
        if models.decoderVerify != nil {
            let block = models.verifyBlock
            let blockShape = [dec.layers, dec.kvHeads, block, dec.headDim].map { NSNumber(value: $0) }
            let blockLogits = try MLMultiArray(
                shape: [NSNumber(value: block), NSNumber(value: dec.vocabSize)], dataType: .float32)
            let blockKeys = try MLMultiArray(shape: blockShape, dataType: models.decoderCacheType)
            let blockValues = try MLMultiArray(shape: blockShape, dataType: models.decoderCacheType)
            let verifyOptions = MLPredictionOptions()
            verifyOptions.outputBackings = ["logits": blockLogits, "new_keys": blockKeys, "new_values": blockValues]
            self.verifyBuffers = VerifyBuffers(
                tokens: try MLMultiArray(shape: [NSNumber(value: block)], dataType: .int32),
                position: try MLMultiArray(shape: [1], dataType: .int32), logits: blockLogits, newKeys: blockKeys,
                newValues: blockValues, options: verifyOptions, block: block)
        } else {
            self.verifyBuffers = nil
        }
        let frames = NSNumber(value: models.manifest.encoderFrames)
        let (heads, headDim) = (NSNumber(value: dec.heads), NSNumber(value: dec.headDim))
        self.crossBuffers = CrossBuffers(
            keys: try MLMultiArray(
                shape: [NSNumber(value: dec.layers), heads, headDim, frames], dataType: models.crossCacheType),
            values: try MLMultiArray(
                shape: [NSNumber(value: dec.layers), heads, frames, headDim], dataType: models.crossCacheType))
        self.featureExtractor = try CohereV2FeatureExtractor(mel: models.manifest.mel, filters: models.melFilters)
        self.timer = models.wordPieces.map { CohereV2WordTimer(pieces: $0, manifest: models.manifest) }
    }

    var manifest: CohereV2Manifest { self.models.manifest }

    /// - Parameter startSample: where `samples` starts in the recording (word times are shifted by it).
    /// Core ML returns autoreleased output buffers; without a pool per window and per decoder step they pile up in a
    /// long-running task until the GPU runs out of IOSurfaces.
    /// - Parameter draft: tokens this window probably produces (an earlier decode of the same window start); the
    ///   decoder checks them in blocks instead of one token per call. The result is the decoder's own greedy output
    ///   either way.
    func run(
        samples: [Float], startSample: Int, language: String, mode: CohereV2TranscriptMode,
        timingMode: CohereV2WordTimer.Mode = .boundaryHead, draft: [Int] = [], timed: Bool = true
    ) throws -> CohereV2WindowTranscript {
        try autoreleasepool {
            try self.runWindow(
                samples: samples, startSample: startSample, language: language, mode: mode, timingMode: timingMode,
                draft: draft, timed: timed)
        }
    }

    private func runWindow(
        samples: [Float], startSample: Int, language: String, mode: CohereV2TranscriptMode,
        timingMode: CohereV2WordTimer.Mode, draft: [Int], timed: Bool
    ) throws -> CohereV2WindowTranscript {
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
        let offset = Double(startSample) / Double(manifest.sampleRate)
        let endSample = startSample + samples.count
        guard let encoded = try self.encodeWindow(samples: samples, timed: timed, timings: &timings, lap: lap) else {
            return CohereV2WindowTranscript(
                startSample: startSample, endSample: endSample, tokens: [], text: "", capped: false, words: [],
                wordTimes: [], alignmentError: nil, speechFrameCenters: [], timings: timings)
        }
        let validEncoderFrames = encoded.validEncoderFrames

        let generated = try self.greedyDecode(
            prompt: prompt, crossKeys: MLFeatureValue(multiArray: encoded.crossKeys),
            crossValues: MLFeatureValue(multiArray: encoded.crossValues), validEncoderFrames: validEncoderFrames,
            draft: draft)
        timings.decoder = lap()
        timings.decoderSteps = generated.steps

        let text = self.models.vocabulary.text(of: generated.tokens)
        guard timed else {
            return CohereV2WindowTranscript(
                startSample: startSample, endSample: endSample, tokens: generated.tokens, text: text,
                capped: generated.capped, words: [], wordTimes: [], alignmentError: nil, speechFrameCenters: [],
                timings: timings)
        }
        guard let timingHeads = self.models.timingHeads, let timer = self.timer, let timing = encoded.timing else {
            throw CohereV2Error.invalidModel("word timing was not loaded")
        }
        let features = timing.features
        let headsOut = try self.predict(
            timingHeads, frames: timing.featureArray.shape[1].intValue,
            MLDictionaryFeatureProvider(dictionary: [
                "timestamp_hidden": try Self.feature("timestamp_hidden", timing.encoderOut),
                "boundary_hidden": try Self.feature("boundary_hidden", timing.encoderOut),
                "features": MLFeatureValue(multiArray: timing.featureArray),
                "feature_mask": MLFeatureValue(multiArray: timing.maskArray),
            ]))
        timings.timingHeads = lap()
        let ctcLogits = try Self.array("ctc_logits", headsOut)
        let boundaryLogits = try Self.floats(Self.array("boundary_logits", headsOut), count: features.validFrames * 2)
        let speech = try Self.speechFrameCenters(
            ctcLogits, frames: validEncoderFrames, blank: manifest.timing.blank,
            frameSeconds: Double(manifest.subsamplingFactor * manifest.mel.hopLength) / Double(manifest.sampleRate),
            offset: offset)
        let timed =
            text.isEmpty
            ? CohereV2WordTimer.Result(times: [], words: [], error: nil)
            : try timer.time(
                text: text, language: language,
                ctcColumns: { classes in
                    var columns = CohereV2WordTimer.CTCColumns(classes: classes, frames: validEncoderFrames)
                    try Self.forEachRow(ctcLogits, rows: validEncoderFrames) { columns.append(row: $0) }
                    return columns
                },
                boundaryLogits: boundaryLogits, validMelFrames: features.validFrames, mode: timingMode,
                offset: offset)
        timings.alignment = lap()
        return CohereV2WindowTranscript(
            startSample: startSample, endSample: endSample, tokens: generated.tokens, text: text,
            capped: generated.capped, words: timed.words,
            wordTimes: timed.times.map { .init(text: $0.text, start: $0.start, end: $0.end) },
            alignmentError: timed.error, speechFrameCenters: speech, timings: timings)
    }

    private struct EncodedWindow {
        let crossKeys: MLMultiArray
        let crossValues: MLMultiArray
        let validEncoderFrames: Int
        let timing: TimingInputs?
    }

    private struct TimingInputs {
        let features: CohereV2FeatureExtractor.Features
        let featureArray: MLMultiArray
        let maskArray: MLMultiArray
        let encoderOut: MLFeatureProvider
    }

    private func encodeWindow(
        samples: [Float], timed: Bool, timings: inout CohereV2WindowTranscript.Timings, lap: () -> Double
    ) throws -> EncodedWindow? {
        try autoreleasepool {
            let manifest = self.manifest
            let features = self.featureExtractor.features(samples: samples)
            guard features.validFrames > 1 else { return nil }
            guard let window = manifest.window(forMelFrames: features.frames) else {
                throw CohereV2Error.predictionFailed("no window holds \(features.frames) feature frames")
            }
            let validEncoderFrames =
                (features.validFrames + manifest.subsamplingFactor - 1) / manifest.subsamplingFactor
            let featureArray = try MLMultiArray(
                shape: [1, NSNumber(value: window.melFrames), NSNumber(value: manifest.mel.mels)], dataType: .float32)
            let maskArray = try MLMultiArray(shape: [1, NSNumber(value: window.melFrames)], dataType: .float32)
            Self.fill(featureArray, with: features.values)
            Self.fill(maskArray, with: [Float](repeating: 1, count: features.validFrames))
            timings.features = lap()

            let encoderOut = try self.encode(
                features: featureArray, mask: maskArray, window: window, validFeatureFrames: features.validFrames,
                validEncoderFrames: validEncoderFrames)
            timings.encoder = lap()
            let crossOut = try self.predict(
                self.models.crossKV, frames: window.melFrames,
                MLDictionaryFeatureProvider(dictionary: [
                    "encoder_hidden": try Self.feature("encoder_hidden", encoderOut)
                ]))
            let crossKeys = try self.decoderFrames(Self.array("cross_keys", crossOut), padded: \.keys)
            let crossValues = try self.decoderFrames(Self.array("cross_values", crossOut), padded: \.values)
            timings.crossKV = lap()
            let timing =
                timed
                ? TimingInputs(
                    features: features, featureArray: featureArray, maskArray: maskArray, encoderOut: encoderOut)
                : nil
            return EncodedWindow(
                crossKeys: crossKeys, crossValues: crossValues, validEncoderFrames: validEncoderFrames, timing: timing)
        }
    }

    /// The encoder, or its pieces one after another: the first takes the features, each later one the previous
    /// piece's `hidden_out` and the encoder frame mask. Returns every output (the tapped blocks come from whichever
    /// piece holds them).
    private func encode(
        features: MLMultiArray, mask: MLMultiArray, window: CohereV2Manifest.Window, validFeatureFrames: Int,
        validEncoderFrames: Int
    ) throws -> MLFeatureProvider {
        var pieces = self.models.encoderPieces[...]
        var outputs: [String: MLFeatureValue] = [:]
        var last: MLFeatureProvider
        if let cpuSubsampler = self.models.cpuSubsampler {
            let hidden = try autoreleasepool {
                try cpuSubsampler.run(features: features, validFrames: validFeatureFrames)
            }
            guard hidden.shape[1].intValue == window.encoderFrames else {
                throw CohereV2Error.predictionFailed(
                    "subsampler wrote \(hidden.shape[1]) frames, window needs \(window.encoderFrames)")
            }
            last = try MLDictionaryFeatureProvider(dictionary: ["hidden_out": MLFeatureValue(multiArray: hidden)])
        } else if let subsampler = self.models.subsampler, let chunk = self.manifest.files.subsampler {
            let hidden = try self.subsample(
                features: features, mask: mask, frames: window.encoderFrames, model: subsampler, chunk: chunk)
            last = try MLDictionaryFeatureProvider(dictionary: ["hidden_out": MLFeatureValue(multiArray: hidden)])
        } else {
            last = try self.predict(
                pieces.removeFirst(), frames: window.melFrames,
                MLDictionaryFeatureProvider(dictionary: [
                    "features": MLFeatureValue(multiArray: features), "feature_mask": MLFeatureValue(multiArray: mask),
                ]))
            guard !pieces.isEmpty else { return last }
        }
        let frameMask = try MLMultiArray(shape: [1, NSNumber(value: window.encoderFrames)], dataType: .float32)
        Self.fill(frameMask, with: [Float](repeating: 1, count: validEncoderFrames))
        for piece in pieces {
            for name in last.featureNames where name != "hidden_out" {
                outputs[name] = last.featureValue(for: name)
            }
            last = try self.predict(
                piece, frames: window.melFrames,
                MLDictionaryFeatureProvider(dictionary: [
                    "hidden_in": try Self.feature("hidden_out", last),
                    "frame_mask": MLFeatureValue(multiArray: frameMask),
                ]))
        }
        for name in last.featureNames {
            outputs[name] = last.featureValue(for: name)
        }
        return try MLDictionaryFeatureProvider(dictionary: outputs)
    }

    /// The subsampled frames `[1, frames, hidden]` of a window, one fixed chunk per call: chunk `k` reads the feature
    /// frames from `8 * (k * chunk.frames - chunk.context)`, zeros (and mask zeros) outside the window, and keeps its
    /// frames past the context. The subsampler's convolutions see only nearby frames, so this is the whole-window
    /// subsampling without its memory.
    private func subsample(
        features: MLMultiArray, mask: MLMultiArray, frames: Int, model: MLModel,
        chunk: CohereV2Manifest.SubsamplerFile
    ) throws -> MLMultiArray {
        let mels = self.manifest.mel.mels
        let melFrames = features.shape[1].intValue
        let chunkMel = 8 * (chunk.frames + 2 * chunk.context)
        let chunkFeatures = try MLMultiArray(
            shape: [1, NSNumber(value: chunkMel), NSNumber(value: mels)], dataType: .float32)
        let chunkMask = try MLMultiArray(shape: [1, NSNumber(value: chunkMel)], dataType: .float32)
        let inputs = try MLDictionaryFeatureProvider(dictionary: [
            "features": MLFeatureValue(multiArray: chunkFeatures),
            "feature_mask": MLFeatureValue(multiArray: chunkMask),
        ])
        var hidden: MLMultiArray?
        for first in stride(from: 0, to: frames, by: chunk.frames) {
            let start = 8 * (first - chunk.context)
            let low = max(start, 0)
            let high = min(start + chunkMel, melFrames)
            Self.zero(chunkFeatures)
            Self.zero(chunkMask)
            features.withUnsafeBufferPointer(ofType: Float.self) { source in
                chunkFeatures.withUnsafeMutableBufferPointer(ofType: Float.self) { target, _ in
                    for frame in low..<high {
                        (target.baseAddress! + (frame - start) * mels).update(
                            from: source.baseAddress! + frame * mels, count: mels)
                    }
                }
            }
            mask.withUnsafeBufferPointer(ofType: Float.self) { source in
                chunkMask.withUnsafeMutableBufferPointer(ofType: Float.self) { target, _ in
                    for frame in low..<high {
                        target[frame - start] = source[frame]
                    }
                }
            }
            try autoreleasepool {
                let out = try Self.array("hidden_out", try self.predict(model, frames: chunkMel, inputs))
                if hidden == nil {
                    hidden = try MLMultiArray(
                        shape: [1, NSNumber(value: frames), out.shape[2]], dataType: out.dataType)
                }
                try Self.copyRows(
                    out, from: chunk.context, count: min(chunk.frames, frames - first), into: hidden!, at: first)
            }
        }
        return hidden!
    }

    /// `model.prediction` writing into this runner's own output arrays for `model` at `frames` (the input length that
    /// fixes the output shapes). The first call at a length allocates as usual and keeps arrays of the same shapes.
    /// Outputs are valid until the next call of the same model at the same length.
    private func predict(_ model: MLModel, frames: Int, _ inputs: MLFeatureProvider) throws -> MLFeatureProvider {
        let key = BackingKey(model: ObjectIdentifier(model), frames: frames)
        if let options = self.outputBackings[key] {
            return try model.prediction(from: inputs, options: options)
        }
        let outputs = try model.prediction(from: inputs)
        var backings: [String: Any] = [:]
        for name in outputs.featureNames {
            guard let array = outputs.featureValue(for: name)?.multiArrayValue else { continue }
            backings[name] = try MLMultiArray(shape: array.shape, dataType: array.dataType)
        }
        let options = MLPredictionOptions()
        options.outputBackings = backings
        self.outputBackings[key] = options
        return outputs
    }

    /// Cross-attention keys or values of a shorter window, zero-padded to the decoder's encoder frames (the cross mask
    /// hides the padding). Returned as is when the window is the decoder's own length.
    private func decoderFrames(
        _ array: MLMultiArray, padded buffer: KeyPath<CrossBuffers, MLMultiArray>
    ) throws -> MLMultiArray {
        let target = self.crossBuffers[keyPath: buffer]
        if array.shape == target.shape && array.dataType == target.dataType {
            return array
        }
        try Self.copyPadded(array, into: target)
        return target
    }

    private func greedyDecode(
        prompt: [Int], crossKeys: MLFeatureValue, crossValues: MLFeatureValue, validEncoderFrames: Int, draft: [Int]
    ) throws -> (tokens: [Int], capped: Bool, steps: Int) {
        if let verify = self.verifyBuffers, let verifier = self.models.decoderVerify,
            !draft.isEmpty || self.models.decoderStep == nil
        {
            return try self.draftedDecode(
                prompt: prompt, draft: draft, crossKeys: crossKeys, crossValues: crossValues,
                validEncoderFrames: validEncoderFrames, verify: verify, verifier: verifier)
        }
        guard let decoderStep = self.models.decoderStep else {
            throw CohereV2Error.predictionFailed("no decoder step model and no verifier")
        }
        let manifest = self.manifest
        let dec = manifest.decoder
        let cacheLength = self.models.cacheLength
        let buffers = self.stepBuffers
        Self.zero(buffers.keys)
        Self.zero(buffers.values)
        Self.fill(buffers.crossMask, with: [Float](repeating: 1, count: validEncoderFrames))
        let inputs = try MLDictionaryFeatureProvider(dictionary: [
            "token": MLFeatureValue(multiArray: buffers.token),
            "position": MLFeatureValue(multiArray: buffers.position),
            "self_keys": MLFeatureValue(multiArray: buffers.keys),
            "self_values": MLFeatureValue(multiArray: buffers.values), "cross_keys": crossKeys,
            "cross_values": crossValues, "cross_mask": MLFeatureValue(multiArray: buffers.crossMask),
        ])
        var sequence = prompt
        var steps = 0
        var capped = true
        let eos = manifest.tokens.eos
        for at in 0..<cacheLength {
            buffers.token.withUnsafeMutableBufferPointer(ofType: Int32.self) { pointer, _ in
                pointer[0] = Int32(sequence[at])
            }
            buffers.position.withUnsafeMutableBufferPointer(ofType: Int32.self) { pointer, _ in pointer[0] = Int32(at) }
            let next: Int? = try autoreleasepool {
                _ = try decoderStep.prediction(from: inputs, options: buffers.options)
                try Self.writeRow(buffers.newKeys, into: buffers.keys, position: at)
                try Self.writeRow(buffers.newValues, into: buffers.values, position: at)
                guard at >= prompt.count - 1 else { return nil }
                return try Self.argmax(buffers.logits, count: dec.vocabSize)
            }
            steps += 1
            guard let next else { continue }
            if next == eos {
                capped = false
                break
            }
            sequence.append(next)
        }
        return (Array(sequence.dropFirst(prompt.count)), capped, steps)
    }

    /// Greedy decoding that checks `draft` in blocks: each verify call feeds the decided tokens not yet in the cache
    /// plus the next drafted ones, keeps the longest run whose predictions match the draft, and always gains the
    /// decoder's own next token. Past a mismatch the draft is assumed to have one wrong token and is checked again
    /// from the token after it. With a step model, positions that do not fit a whole block, or no draft left, go one
    /// token per step; without one, every call is a block (the decided tokens, padded), clipped at the cache end.
    private func draftedDecode(
        prompt: [Int], draft: [Int], crossKeys: MLFeatureValue, crossValues: MLFeatureValue, validEncoderFrames: Int,
        verify: VerifyBuffers, verifier: MLModel
    ) throws -> (tokens: [Int], capped: Bool, steps: Int) {
        let manifest = self.manifest
        let vocab = manifest.decoder.vocabSize
        let cacheLength = self.models.cacheLength
        let step = self.stepBuffers
        let block = verify.block
        let eos = manifest.tokens.eos
        Self.zero(step.keys)
        Self.zero(step.values)
        Self.fill(step.crossMask, with: [Float](repeating: 1, count: validEncoderFrames))
        let shared: [String: MLFeatureValue] = [
            "self_keys": MLFeatureValue(multiArray: step.keys),
            "self_values": MLFeatureValue(multiArray: step.values), "cross_keys": crossKeys,
            "cross_values": crossValues, "cross_mask": MLFeatureValue(multiArray: step.crossMask),
        ]
        let stepInputs = try MLDictionaryFeatureProvider(
            dictionary: shared.merging([
                "token": MLFeatureValue(multiArray: step.token),
                "position": MLFeatureValue(multiArray: step.position),
            ]) { first, _ in first })
        let verifyInputs = try MLDictionaryFeatureProvider(
            dictionary: shared.merging([
                "tokens": MLFeatureValue(multiArray: verify.tokens),
                "position": MLFeatureValue(multiArray: verify.position),
            ]) { first, _ in first })
        var sequence = prompt
        var guesses = ArraySlice(draft)
        var cached = 0
        var steps = 0
        while cached < cacheLength {
            let decided = Array(sequence[cached...])
            let candidate = Array(
                (decided + guesses.prefix(max(0, block - decided.count))).prefix(cacheLength - cached))
            if let decoderStep = self.models.decoderStep,
                candidate.count < 2 || cached + block > cacheLength || guesses.isEmpty
            {
                step.token.withUnsafeMutableBufferPointer(ofType: Int32.self) { pointer, _ in
                    pointer[0] = Int32(sequence[cached])
                }
                step.position.withUnsafeMutableBufferPointer(ofType: Int32.self) { pointer, _ in
                    pointer[0] = Int32(cached)
                }
                let next: Int? = try autoreleasepool {
                    _ = try decoderStep.prediction(from: stepInputs, options: step.options)
                    try Self.writeRow(step.newKeys, into: step.keys, position: cached)
                    try Self.writeRow(step.newValues, into: step.values, position: cached)
                    guard cached >= sequence.count - 1 else { return nil }
                    return try Self.argmax(step.logits, count: vocab)
                }
                steps += 1
                cached += 1
                guard let next else { continue }
                if next == eos {
                    return (Array(sequence.dropFirst(prompt.count)), false, steps)
                }
                sequence.append(next)
                if guesses.first == next {
                    guesses = guesses.dropFirst()
                } else {
                    guesses = []
                }
                continue
            }
            do {
                verify.tokens.withUnsafeMutableBufferPointer(ofType: Int32.self) { pointer, _ in
                    for i in 0..<block {
                        pointer[i] = Int32(i < candidate.count ? candidate[i] : eos)
                    }
                }
                verify.position.withUnsafeMutableBufferPointer(ofType: Int32.self) { pointer, _ in
                    pointer[0] = Int32(cached)
                }
                let predictions: [Int] = try autoreleasepool {
                    _ = try verifier.prediction(from: verifyInputs, options: verify.options)
                    let rows = min(block, cacheLength - cached)
                    try Self.writeRows(verify.newKeys, into: step.keys, position: cached, rows: rows)
                    try Self.writeRows(verify.newValues, into: step.values, position: cached, rows: rows)
                    return try Self.argmaxRows(verify.logits, rows: candidate.count, count: vocab)
                }
                steps += 1
                for (offset, predicted) in predictions.enumerated() {
                    let position = cached + offset
                    if position + 1 < sequence.count {
                        continue
                    }
                    if offset + 1 < candidate.count && candidate[offset + 1] == predicted {
                        sequence.append(predicted)
                        guesses = guesses.dropFirst()
                        continue
                    }
                    if predicted == eos {
                        return (Array(sequence.dropFirst(prompt.count)), false, steps)
                    }
                    sequence.append(predicted)
                    if offset + 1 < candidate.count {
                        guesses = guesses.dropFirst()
                        if guesses.first == predicted {
                            guesses = guesses.dropFirst()
                        }
                    }
                    cached = position + 1
                    break
                }
            }
        }
        return (Array(sequence.dropFirst(prompt.count)), true, steps)
    }

    // MARK: - Arrays

    static func feature(_ name: String, _ provider: MLFeatureProvider) throws -> MLFeatureValue {
        guard let value = provider.featureValue(for: name) else {
            throw CohereV2Error.predictionFailed("missing output \(name)")
        }
        return value
    }

    static func array(_ name: String, _ provider: MLFeatureProvider) throws -> MLMultiArray {
        guard let array = provider.featureValue(for: name)?.multiArrayValue else {
            throw CohereV2Error.predictionFailed("missing output \(name)")
        }
        return array
    }

    static func zero(_ array: MLMultiArray) {
        array.withUnsafeMutableBytes { pointer, _ in
            memset(pointer.baseAddress!, 0, pointer.count)
        }
    }

    /// Writes `values` at the start of a zeroed float32 array (row-major, contiguous).
    static func fill(_ array: MLMultiArray, with values: [Float]) {
        array.withUnsafeMutableBytes { pointer, _ in
            memset(pointer.baseAddress!, 0, pointer.count)
            values.withUnsafeBytes { source in
                pointer.baseAddress!.copyMemory(from: source.baseAddress!, byteCount: source.count)
            }
        }
    }

    /// The first `count` values of a float32 or float16 output in row-major order. The Neural Engine pads rows (a
    /// stride larger than the row), so values are gathered through the array's strides.
    static func floats(_ array: MLMultiArray, count: Int) throws -> [Float] {
        guard array.count >= count else {
            throw CohereV2Error.predictionFailed("output holds \(array.count) values, need \(count)")
        }
        let strides = array.strides.map(\.intValue)
        let shape = array.shape.map(\.intValue)
        let rank = shape.count
        let rowLength = shape[rank - 1]
        guard strides[rank - 1] == 1 else {
            throw CohereV2Error.predictionFailed("output \(shape) has inner stride \(strides[rank - 1])")
        }
        func gather<Element: MLShapedArrayScalar>(_ type: Element.Type, _ convert: (Element) -> Float) -> [Float] {
            array.withUnsafeBufferPointer(ofType: type) { pointer in
                var out = [Float]()
                out.reserveCapacity(count)
                var row = 0
                while out.count < count {
                    var offset = 0
                    var remainder = row
                    for axis in stride(from: rank - 2, through: 0, by: -1) {
                        offset += (remainder % shape[axis]) * strides[axis]
                        remainder /= shape[axis]
                    }
                    let take = min(rowLength, count - out.count)
                    for i in 0..<take {
                        out.append(convert(pointer[offset + i]))
                    }
                    row += 1
                }
                return out
            }
        }
        switch array.dataType {
        case .float32:
            return gather(Float.self) { $0 }
        #if arch(arm64)
        case .float16:
            return gather(Float16.self) { Float($0) }
        #endif
        default:
            throw CohereV2Error.predictionFailed("unexpected output type \(array.dataType.rawValue)")
        }
    }

    static func argmaxRows(_ array: MLMultiArray, rows: Int, count: Int) throws -> [Int] {
        let shape = array.shape.map(\.intValue)
        let strides = array.strides.map(\.intValue)
        guard array.dataType == .float32, shape.count >= 2, strides.last == 1, count > 0, shape[shape.count - 1] >= count,
            shape[shape.count - 2] >= rows
        else {
            throw CohereV2Error.predictionFailed("logits \(shape) type \(array.dataType.rawValue) hold no \(rows) rows")
        }
        let rowStride = strides[strides.count - 2]
        return array.withUnsafeBufferPointer(ofType: Float.self) { pointer in
            (0..<rows).map { row in
                var best: Float = 0
                var index: vDSP_Length = 0
                vDSP_maxvi(pointer.baseAddress! + row * rowStride, 1, &best, &index, vDSP_Length(count))
                return Int(index)
            }
        }
    }

    static func argmax(_ array: MLMultiArray, count: Int) throws -> Int {
        try Self.argmaxRows(array, rows: 1, count: count)[0]
    }

    /// Zeroes `target` and copies `source` into its leading corner (same rank and element type, each axis of `source`
    /// at most as long), following both arrays' strides.
    static func copyPadded(_ source: MLMultiArray, into target: MLMultiArray) throws {
        let shape = source.shape.map(\.intValue)
        let targetShape = target.shape.map(\.intValue)
        guard source.dataType == target.dataType, shape.count == targetShape.count,
            zip(shape, targetShape).allSatisfy({ $0 <= $1 })
        else {
            throw CohereV2Error.predictionFailed("cannot pad \(shape) into \(targetShape)")
        }
        let sourceStrides = source.strides.map(\.intValue)
        let targetStrides = target.strides.map(\.intValue)
        guard sourceStrides.last == 1, targetStrides.last == 1 else {
            throw CohereV2Error.predictionFailed("rows are not contiguous: \(sourceStrides), \(targetStrides)")
        }
        let elementSize = source.dataType == .float16 ? 2 : 4
        let rank = shape.count
        let rows = shape.dropLast().reduce(1, *)
        let rowBytes = shape[rank - 1] * elementSize
        Self.zero(target)
        source.withUnsafeBytes { from in
            target.withUnsafeMutableBytes { to, _ in
                for row in 0..<rows {
                    var remainder = row
                    var sourceOffset = 0
                    var targetOffset = 0
                    for axis in stride(from: rank - 2, through: 0, by: -1) {
                        let index = remainder % shape[axis]
                        remainder /= shape[axis]
                        sourceOffset += index * sourceStrides[axis]
                        targetOffset += index * targetStrides[axis]
                    }
                    (to.baseAddress! + targetOffset * elementSize).copyMemory(
                        from: from.baseAddress! + sourceOffset * elementSize, byteCount: rowBytes)
                }
            }
        }
    }

    /// Copies a block's keys or values `[layers, heads, block, dim]` into rows `position..<position + block` of the
    /// cache `[layers, heads, cacheLength, dim]`.
    /// Rows `[from, from + count)` of a `[1, rows, width]` array into rows from `at` of another of the same type.
    static func copyRows(_ source: MLMultiArray, from: Int, count: Int, into target: MLMultiArray, at: Int) throws {
        guard source.dataType == target.dataType, source.shape[2] == target.shape[2],
            source.strides[2].intValue == 1, target.strides[2].intValue == 1
        else {
            throw CohereV2Error.predictionFailed("rows \(source.shape) do not fit \(target.shape)")
        }
        let width = source.shape[2].intValue
        let elementSize = source.dataType == .float16 ? 2 : 4
        let (sourceRow, targetRow) = (source.strides[1].intValue, target.strides[1].intValue)
        source.withUnsafeBytes { input in
            target.withUnsafeMutableBytes { output, _ in
                for row in 0..<count {
                    (output.baseAddress! + (at + row) * targetRow * elementSize).copyMemory(
                        from: input.baseAddress! + (from + row) * sourceRow * elementSize, byteCount: width * elementSize)
                }
            }
        }
    }

    static func writeRows(_ rows: MLMultiArray, into cache: MLMultiArray, position: Int, rows count: Int) throws {
        guard rows.dataType == cache.dataType else {
            throw CohereV2Error.predictionFailed(
                "cache rows type \(rows.dataType.rawValue) vs \(cache.dataType.rawValue)")
        }
        let shape = cache.shape.map(\.intValue)
        let (layers, heads, dim) = (shape[0], shape[1], shape[3])
        let block = count
        guard block <= rows.shape[2].intValue, position + block <= shape[2] else {
            throw CohereV2Error.predictionFailed("rows \(position)..<\(position + block) past the cache \(shape[2])")
        }
        let elementSize = cache.dataType == .float16 ? 2 : 4
        let rowStrides = rows.strides.map(\.intValue)
        let cacheStrides = cache.strides.map(\.intValue)
        guard rowStrides[3] == 1, cacheStrides[3] == 1 else {
            throw CohereV2Error.predictionFailed("cache rows are not contiguous: \(rowStrides), \(cacheStrides)")
        }
        rows.withUnsafeBytes { source in
            cache.withUnsafeMutableBytes { target, _ in
                for layer in 0..<layers {
                    for head in 0..<heads {
                        for index in 0..<block {
                            let from = (layer * rowStrides[0] + head * rowStrides[1] + index * rowStrides[2]) * elementSize
                            let to =
                                (layer * cacheStrides[0] + head * cacheStrides[1] + (position + index) * cacheStrides[2])
                                * elementSize
                            (target.baseAddress! + to).copyMemory(
                                from: source.baseAddress! + from, byteCount: dim * elementSize)
                        }
                    }
                }
            }
        }
    }

    /// Copies a token's keys or values `[layers, heads, 1, dim]` into row `position` of the cache
    /// `[layers, heads, cacheLength, dim]`.
    static func writeRow(_ row: MLMultiArray, into cache: MLMultiArray, position: Int) throws {
        guard row.dataType == cache.dataType else {
            throw CohereV2Error.predictionFailed(
                "cache row type \(row.dataType.rawValue) vs \(cache.dataType.rawValue)")
        }
        let shape = cache.shape.map(\.intValue)
        let (layers, heads, dim) = (shape[0], shape[1], shape[3])
        let elementSize = cache.dataType == .float16 ? 2 : 4
        let rowStrides = row.strides.map(\.intValue)
        let cacheStrides = cache.strides.map(\.intValue)
        guard rowStrides[3] == 1, cacheStrides[3] == 1 else {
            throw CohereV2Error.predictionFailed("cache rows are not contiguous: \(rowStrides), \(cacheStrides)")
        }
        row.withUnsafeBytes { source in
            cache.withUnsafeMutableBytes { target, _ in
                for layer in 0..<layers {
                    for head in 0..<heads {
                        let from = (layer * rowStrides[0] + head * rowStrides[1]) * elementSize
                        let to =
                            (layer * cacheStrides[0] + head * cacheStrides[1] + position * cacheStrides[2])
                            * elementSize
                        (target.baseAddress! + to).copyMemory(
                            from: source.baseAddress! + from, byteCount: dim * elementSize)
                    }
                }
            }
        }
    }

    static func speechFrameCenters(
        _ logits: MLMultiArray, frames: Int, blank: Int, frameSeconds: Double, offset: Double
    ) throws -> [Double] {
        var centers: [Double] = []
        var frame = 0
        try Self.forEachRow(logits, rows: frames) { row in
            var best: Float = 0
            var index: vDSP_Length = 0
            vDSP_maxvi(row.baseAddress!, 1, &best, &index, vDSP_Length(row.count))
            if Int(index) != blank {
                centers.append(offset + (Double(frame) + 0.5) * frameSeconds)
            }
            frame += 1
        }
        return centers
    }

    /// Each of the first `rows` rows of an output whose last axis is a row, as float32, without copying the whole
    /// output (a float16 row is widened into one reused buffer).
    static func forEachRow(
        _ array: MLMultiArray, rows: Int, _ body: (UnsafeBufferPointer<Float>) -> Void
    ) throws {
        let strides = array.strides.map(\.intValue)
        let shape = array.shape.map(\.intValue)
        let rank = shape.count
        let rowLength = shape[rank - 1]
        guard strides[rank - 1] == 1, array.count / rowLength >= rows else {
            throw CohereV2Error.predictionFailed("output \(shape) strides \(strides) does not hold \(rows) rows")
        }
        func rowOffset(_ row: Int) -> Int {
            var offset = 0
            var remainder = row
            for axis in stride(from: rank - 2, through: 0, by: -1) {
                offset += (remainder % shape[axis]) * strides[axis]
                remainder /= shape[axis]
            }
            return offset
        }
        switch array.dataType {
        case .float32:
            array.withUnsafeBufferPointer(ofType: Float.self) { pointer in
                for row in 0..<rows {
                    body(UnsafeBufferPointer(rebasing: pointer[rowOffset(row)..<rowOffset(row) + rowLength]))
                }
            }
        #if arch(arm64)
        case .float16:
            var widened = [Float](repeating: 0, count: rowLength)
            array.withUnsafeBufferPointer(ofType: Float16.self) { pointer in
                for row in 0..<rows {
                    let start = rowOffset(row)
                    for i in 0..<rowLength {
                        widened[i] = Float(pointer[start + i])
                    }
                    widened.withUnsafeBufferPointer(body)
                }
            }
        #endif
        default:
            throw CohereV2Error.predictionFailed("unexpected output type \(array.dataType.rawValue)")
        }
    }
}
