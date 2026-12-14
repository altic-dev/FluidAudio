@preconcurrency import CoreML
import Accelerate
import Foundation

/// The Core ML network of Cohere ASR v2: the encoder (in pieces, with its subsampler), cross-attention keys and
/// values, the decoder with its own cache, and the timing heads. Everything around them is shared with the other
/// engines in `CohereV2WindowRunner`.
@available(macOS 15, iOS 18, *)
final class CohereV2CoreMLNetwork: CohereV2Network {
    let models: CohereV2Models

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
    /// Reusable encoder input arrays keyed by `window.melFrames` (avoids per-window 1.8 MB MLMultiArray allocations).
    private var encodeBuffers: [Int: EncodeBuffers] = [:]
    /// Reusable subsampler chunk input arrays keyed by `chunkMel`.
    private var subsamplerBuffers: SubsamplerBuffers?

    private struct EncodeBuffers {
        let featureArray: MLMultiArray
        let maskArray: MLMultiArray
        let frameMask: MLMultiArray
    }

    private struct SubsamplerBuffers {
        let chunkMel: Int
        let chunkFeatures: MLMultiArray
        let chunkMask: MLMultiArray
        let inputs: MLDictionaryFeatureProvider
    }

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
    }

    var manifest: CohereV2Manifest { self.models.manifest }

    func validEncoderFrames(_ window: Encoded) -> Int {
        window.validEncoderFrames
    }

    func decode(
        _ window: Encoded, prompt: [Int], draft: [Int], options: CohereV2DecodeOptions
    ) throws -> CohereV2Decoded {
        if let maxTokens = options.maxTokens, maxTokens < 1 {
            throw CohereV2Error.predictionFailed("maxTokens must be at least 1, not \(maxTokens)")
        }
        return try self.greedyDecode(
            prompt: prompt, crossKeys: MLFeatureValue(multiArray: window.crossKeys),
            crossValues: MLFeatureValue(multiArray: window.crossValues),
            validEncoderFrames: window.validEncoderFrames, draft: draft, options: options)
    }

    /// The timing heads' logits, valid until the next window of the same length runs them.
    func timingHeads(_ window: Encoded) throws -> CohereV2HeadLogits {
        guard let timingHeads = self.models.timingHeads, let timing = window.timing else {
            throw CohereV2Error.invalidModel("word timing was not loaded")
        }
        let headsOut = try self.predict(
            timingHeads, frames: timing.featureArray.shape[1].intValue,
            MLDictionaryFeatureProvider(dictionary: [
                "timestamp_hidden": try Self.feature("timestamp_hidden", timing.encoderOut),
                "boundary_hidden": try Self.feature("boundary_hidden", timing.encoderOut),
                "features": MLFeatureValue(multiArray: timing.featureArray),
                "feature_mask": MLFeatureValue(multiArray: timing.maskArray),
            ]))
        let ctcLogits = try Self.array("ctc_logits", headsOut)
        let boundary = try Self.floats(
            Self.array("boundary_logits", headsOut), count: timing.features.validFrames * 2)
        return CohereV2HeadLogits(
            ctcClasses: ctcLogits.shape.last?.intValue ?? 0, boundary: boundary,
            forEachCTCRow: { rows, body in try Self.forEachRow(ctcLogits, rows: rows, body) })
    }

    struct Encoded {
        let crossKeys: MLMultiArray
        let crossValues: MLMultiArray
        let validEncoderFrames: Int
        let timing: TimingInputs?
    }

    struct TimingInputs {
        let features: CohereV2FeatureExtractor.Features
        let featureArray: MLMultiArray
        let maskArray: MLMultiArray
        let encoderOut: MLFeatureProvider
    }

    func encode(
        _ features: CohereV2FeatureExtractor.Features, timed: Bool, timings: inout CohereV2WindowTranscript.Timings
    ) throws -> Encoded {
        var clock = Date()
        func lap() -> Double {
            let now = Date()
            defer { clock = now }
            return now.timeIntervalSince(clock)
        }
        return try autoreleasepool {
            let manifest = self.manifest
            guard let window = manifest.window(forMelFrames: features.frames) else {
                throw CohereV2Error.predictionFailed("no window holds \(features.frames) feature frames")
            }
            let validEncoderFrames =
                (features.validFrames + manifest.subsamplingFactor - 1) / manifest.subsamplingFactor
            let buffers = try self.reusableEncodeBuffers(for: window)
            Self.fill(buffers.featureArray, with: features.values)
            Self.fillMask(buffers.maskArray, validCount: features.validFrames)
            timings.features += lap()

            let encoderOut = try self.encode(
                features: buffers.featureArray, mask: buffers.maskArray, frameMask: buffers.frameMask,
                window: window, validFeatureFrames: features.validFrames, validEncoderFrames: validEncoderFrames)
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
                    features: features, featureArray: buffers.featureArray, maskArray: buffers.maskArray,
                    encoderOut: encoderOut)
                : nil
            return Encoded(
                crossKeys: crossKeys, crossValues: crossValues, validEncoderFrames: validEncoderFrames, timing: timing)
        }
    }

    private func reusableEncodeBuffers(for window: CohereV2Manifest.Window) throws -> EncodeBuffers {
        if let existing = self.encodeBuffers[window.melFrames] {
            return existing
        }
        let created = EncodeBuffers(
            featureArray: try MLMultiArray(
                shape: [1, NSNumber(value: window.melFrames), NSNumber(value: self.manifest.mel.mels)],
                dataType: .float32),
            maskArray: try MLMultiArray(shape: [1, NSNumber(value: window.melFrames)], dataType: .float32),
            frameMask: try MLMultiArray(shape: [1, NSNumber(value: window.encoderFrames)], dataType: .float32))
        self.encodeBuffers[window.melFrames] = created
        return created
    }

    /// The encoder, or its pieces one after another: the first takes the features, each later one the previous
    /// piece's `hidden_out` and the encoder frame mask. Returns every output (the tapped blocks come from whichever
    /// piece holds them).
    private func encode(
        features: MLMultiArray, mask: MLMultiArray, frameMask: MLMultiArray, window: CohereV2Manifest.Window,
        validFeatureFrames: Int, validEncoderFrames: Int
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
        Self.fillMask(frameMask, validCount: validEncoderFrames)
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
        let subBuffers: SubsamplerBuffers
        if let existing = self.subsamplerBuffers, existing.chunkMel == chunkMel {
            subBuffers = existing
        } else {
            let chunkFeatures = try MLMultiArray(
                shape: [1, NSNumber(value: chunkMel), NSNumber(value: mels)], dataType: .float32)
            let chunkMask = try MLMultiArray(shape: [1, NSNumber(value: chunkMel)], dataType: .float32)
            let inputs = try MLDictionaryFeatureProvider(dictionary: [
                "features": MLFeatureValue(multiArray: chunkFeatures),
                "feature_mask": MLFeatureValue(multiArray: chunkMask),
            ])
            subBuffers = SubsamplerBuffers(
                chunkMel: chunkMel, chunkFeatures: chunkFeatures, chunkMask: chunkMask, inputs: inputs)
            self.subsamplerBuffers = subBuffers
        }
        let chunkFeatures = subBuffers.chunkFeatures
        let chunkMask = subBuffers.chunkMask
        let inputs = subBuffers.inputs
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

    /// The output so far: generated tokens after the prompt and, when scored, each predicted token's log-probability.
    private struct Generated {
        let promptCount: Int
        let options: CohereV2DecodeOptions
        var sequence: [Int]
        var logProbs: [Float] = []
        var steps = 0
        var ended = false

        init(prompt: [Int], options: CohereV2DecodeOptions) {
            self.promptCount = prompt.count
            self.options = options
            self.sequence = prompt
        }

        /// The token never chosen when the next prediction is the first generated position `position + 1`.
        func banned(predictingAt position: Int) -> Int? {
            self.options.speechOnly && position == self.promptCount - 1 ? self.sequence[0] : nil
        }

        /// Appends a predicted token; true when decoding stops here (end token or `maxTokens`).
        mutating func append(_ next: Pick, eos: Int) -> Bool {
            if self.options.scored { self.logProbs.append(next.logProb) }
            if next.token == eos {
                self.ended = true
                return true
            }
            self.sequence.append(next.token)
            return self.sequence.count - self.promptCount >= (self.options.maxTokens ?? Int.max)
        }

        func result(capped: Bool) -> CohereV2Decoded {
            CohereV2Decoded(
                tokens: Array(self.sequence.dropFirst(self.promptCount)), capped: capped, steps: self.steps,
                ended: self.ended, logProbs: self.logProbs)
        }
    }

    private func greedyDecode(
        prompt: [Int], crossKeys: MLFeatureValue, crossValues: MLFeatureValue, validEncoderFrames: Int, draft: [Int],
        options: CohereV2DecodeOptions
    ) throws -> CohereV2Decoded {
        if let verify = self.verifyBuffers, let verifier = self.models.decoderVerify,
            !draft.isEmpty || self.models.decoderStep == nil
        {
            return try self.draftedDecode(
                prompt: prompt, draft: draft, crossKeys: crossKeys, crossValues: crossValues,
                validEncoderFrames: validEncoderFrames, verify: verify, verifier: verifier, options: options)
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
        Self.fillMask(buffers.crossMask, validCount: validEncoderFrames)
        let inputs = try MLDictionaryFeatureProvider(dictionary: [
            "token": MLFeatureValue(multiArray: buffers.token),
            "position": MLFeatureValue(multiArray: buffers.position),
            "self_keys": MLFeatureValue(multiArray: buffers.keys),
            "self_values": MLFeatureValue(multiArray: buffers.values), "cross_keys": crossKeys,
            "cross_values": crossValues, "cross_mask": MLFeatureValue(multiArray: buffers.crossMask),
        ])
        var output = Generated(prompt: prompt, options: options)
        let eos = manifest.tokens.eos
        for at in 0..<cacheLength {
            buffers.token.withUnsafeMutableBufferPointer(ofType: Int32.self) { pointer, _ in
                pointer[0] = Int32(output.sequence[at])
            }
            buffers.position.withUnsafeMutableBufferPointer(ofType: Int32.self) { pointer, _ in pointer[0] = Int32(at) }
            let next: Pick? = try autoreleasepool {
                _ = try decoderStep.prediction(from: inputs, options: buffers.options)
                try Self.writeRow(buffers.newKeys, into: buffers.keys, position: at)
                try Self.writeRow(buffers.newValues, into: buffers.values, position: at)
                guard at >= prompt.count - 1 else { return nil }
                let banned = output.banned(predictingAt: at).map { (row: 0, token: $0) }
                let scoreStep = options.scored && (!options.scoreFirstTokenOnly || at == prompt.count - 1)
                let onlyIfToken = options.scoreFirstTokenOnly ? prompt.first : nil
                return try Self.pickRows(
                    buffers.logits, rows: 1, count: dec.vocabSize, banned: banned, scored: scoreStep,
                    scoreOnlyIfToken: onlyIfToken)[0]
            }
            output.steps += 1
            guard let next else { continue }
            if output.append(next, eos: eos) {
                return output.result(capped: false)
            }
        }
        return output.result(capped: true)
    }

    /// Greedy decoding that checks `draft` in blocks: each verify call feeds the decided tokens not yet in the cache
    /// plus the next drafted ones, keeps the longest run whose predictions match the draft, and always gains the
    /// decoder's own next token. Past a mismatch the draft is assumed to have one wrong token and is checked again
    /// from the token after it. With a step model, positions that do not fit a whole block, or no draft left, go one
    /// token per step; without one, every call is a block (the decided tokens, padded), clipped at the cache end.
    private func draftedDecode(
        prompt: [Int], draft: [Int], crossKeys: MLFeatureValue, crossValues: MLFeatureValue, validEncoderFrames: Int,
        verify: VerifyBuffers, verifier: MLModel, options: CohereV2DecodeOptions
    ) throws -> CohereV2Decoded {
        let manifest = self.manifest
        let vocab = manifest.decoder.vocabSize
        let cacheLength = self.models.cacheLength
        let step = self.stepBuffers
        let block = verify.block
        let eos = manifest.tokens.eos
        Self.zero(step.keys)
        Self.zero(step.values)
        Self.fillMask(step.crossMask, validCount: validEncoderFrames)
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
        var output = Generated(prompt: prompt, options: options)
        var guesses = ArraySlice(draft)
        var cached = 0
        while cached < cacheLength {
            let decided = Array(output.sequence[cached...])
            let candidate = Array(
                (decided + guesses.prefix(max(0, block - decided.count))).prefix(cacheLength - cached))
            if let decoderStep = self.models.decoderStep,
                candidate.count < 2 || cached + block > cacheLength || guesses.isEmpty
            {
                step.token.withUnsafeMutableBufferPointer(ofType: Int32.self) { pointer, _ in
                    pointer[0] = Int32(output.sequence[cached])
                }
                step.position.withUnsafeMutableBufferPointer(ofType: Int32.self) { pointer, _ in
                    pointer[0] = Int32(cached)
                }
                let next: Pick? = try autoreleasepool {
                    _ = try decoderStep.prediction(from: stepInputs, options: step.options)
                    try Self.writeRow(step.newKeys, into: step.keys, position: cached)
                    try Self.writeRow(step.newValues, into: step.values, position: cached)
                    guard cached >= output.sequence.count - 1 else { return nil }
                    let banned = output.banned(predictingAt: cached).map { (row: 0, token: $0) }
                    let scoreStep = options.scored && (!options.scoreFirstTokenOnly || cached == prompt.count - 1)
                    let onlyIfToken = options.scoreFirstTokenOnly ? prompt.first : nil
                    return try Self.pickRows(
                        step.logits, rows: 1, count: vocab, banned: banned, scored: scoreStep,
                        scoreOnlyIfToken: onlyIfToken)[0]
                }
                output.steps += 1
                cached += 1
                guard let next else { continue }
                if output.append(next, eos: eos) {
                    return output.result(capped: false)
                }
                if guesses.first == next.token {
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
                let firstNew = output.sequence.count - 1 - cached
                let predictions: [Pick] = try autoreleasepool {
                    _ = try verifier.prediction(from: verifyInputs, options: verify.options)
                    let rows = min(block, cacheLength - cached)
                    try Self.writeRows(verify.newKeys, into: step.keys, position: cached, rows: rows)
                    try Self.writeRows(verify.newValues, into: step.values, position: cached, rows: rows)
                    let banned = output.banned(predictingAt: prompt.count - 1).map {
                        (row: prompt.count - 1 - cached, token: $0)
                    }
                    let firstPromptRow = prompt.count - 1 - cached
                    let scoreVerify: Bool
                    let scoreFrom: Int
                    let scoreTo: Int?
                    let onlyIfToken: Int?
                    if options.scored, options.scoreFirstTokenOnly {
                        if firstPromptRow >= firstNew && firstPromptRow < candidate.count {
                            scoreVerify = true
                            scoreFrom = firstPromptRow
                            scoreTo = firstPromptRow + 1
                            onlyIfToken = prompt.first
                        } else {
                            scoreVerify = false
                            scoreFrom = firstNew
                            scoreTo = nil
                            onlyIfToken = nil
                        }
                    } else {
                        scoreVerify = options.scored
                        scoreFrom = firstNew
                        scoreTo = nil
                        onlyIfToken = nil
                    }
                    return try Self.pickRows(
                        verify.logits, rows: candidate.count, count: vocab, banned: banned,
                        scored: scoreVerify, scoredFrom: scoreFrom, scoredTo: scoreTo, scoreOnlyIfToken: onlyIfToken)
                }
                output.steps += 1
                for (offset, predicted) in predictions.enumerated() {
                    let position = cached + offset
                    if position + 1 < output.sequence.count {
                        continue
                    }
                    if offset + 1 < candidate.count && candidate[offset + 1] == predicted.token {
                        if output.append(predicted, eos: eos) {
                            return output.result(capped: false)
                        }
                        guesses = guesses.dropFirst()
                        continue
                    }
                    if output.append(predicted, eos: eos) {
                        return output.result(capped: false)
                    }
                    if offset + 1 < candidate.count {
                        guesses = guesses.dropFirst()
                        if guesses.first == predicted.token {
                            guesses = guesses.dropFirst()
                        }
                    }
                    cached = position + 1
                    break
                }
            }
        }
        return output.result(capped: true)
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

    /// Writes `values` at the start of a float32 array and zeroes only the trailing padding (row-major, contiguous).
    static func fill(_ array: MLMultiArray, with values: [Float]) {
        array.withUnsafeMutableBytes { pointer, _ in
            let copied = values.withUnsafeBytes { source -> Int in
                guard source.count > 0, let srcBase = source.baseAddress else { return 0 }
                let count = min(source.count, pointer.count)
                pointer.baseAddress!.copyMemory(from: srcBase, byteCount: count)
                return count
            }
            if copied < pointer.count {
                memset(pointer.baseAddress! + copied, 0, pointer.count - copied)
            }
        }
    }

    /// Writes `1.0` for the first `validCount` elements and `0.0` for the rest, without allocating a temporary array.
    static func fillMask(_ array: MLMultiArray, validCount: Int) {
        array.withUnsafeMutableBufferPointer(ofType: Float.self) { buffer, _ in
            let total = buffer.count
            let ones = max(0, min(validCount, total))
            guard let base = buffer.baseAddress else { return }
            if ones > 0 {
                var one: Float = 1.0
                vDSP_vfill(&one, base, 1, vDSP_Length(ones))
            }
            if ones < total {
                memset(base + ones, 0, (total - ones) * MemoryLayout<Float>.stride)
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

    /// One predicted token and, when scored, its log-probability.
    struct Pick: Equatable {
        let token: Int
        let logProb: Float
    }

    /// The argmax of each of the first `rows` float32 logits rows (the first `count` entries). `banned.token` is never
    /// chosen in row `banned.row`, and leaves that row's distribution. With `scored`, rows in `scoredFrom..<(scoredTo ?? rows)`
    /// also get the chosen token's log-probability (0 elsewhere). When `scoreOnlyIfToken` is set, softmax is skipped
    /// unless the row's argmax matches that token.
    static func pickRows(
        _ array: MLMultiArray, rows: Int, count: Int, banned: (row: Int, token: Int)? = nil, scored: Bool = false,
        scoredFrom: Int = 0, scoredTo: Int? = nil, scoreOnlyIfToken: Int? = nil
    ) throws -> [Pick] {
        let shape = array.shape.map(\.intValue)
        let strides = array.strides.map(\.intValue)
        guard array.dataType == .float32, shape.count >= 2, strides.last == 1, count > 0, shape[shape.count - 1] >= count,
            shape[shape.count - 2] >= rows
        else {
            throw CohereV2Error.predictionFailed("logits \(shape) type \(array.dataType.rawValue) hold no \(rows) rows")
        }
        if let banned, !(0..<count).contains(banned.token) {
            throw CohereV2Error.predictionFailed("banned token \(banned.token) is outside the vocabulary")
        }
        let rowStride = strides[strides.count - 2]
        let scoreLimit = scoredTo ?? rows
        var shifted: [Float] = []
        return array.withUnsafeMutableBufferPointer(ofType: Float.self) { pointer, _ in
            (0..<rows).map { row in
                let logits = pointer.baseAddress! + row * rowStride
                if let banned, banned.row == row {
                    logits[banned.token] = -.infinity
                }
                var best: Float = 0
                var index: vDSP_Length = 0
                vDSP_maxvi(logits, 1, &best, &index, vDSP_Length(count))
                let token = Int(index)
                guard scored, row >= scoredFrom, row < scoreLimit,
                    scoreOnlyIfToken == nil || token == scoreOnlyIfToken
                else {
                    return Pick(token: token, logProb: 0)
                }
                if shifted.isEmpty {
                    shifted = [Float](repeating: 0, count: count)
                }
                var negativeBest = -best
                var sum: Float = 0
                shifted.withUnsafeMutableBufferPointer { values in
                    vDSP_vsadd(logits, 1, &negativeBest, values.baseAddress!, 1, vDSP_Length(count))
                    var length = Int32(count)
                    vvexpf(values.baseAddress!, values.baseAddress!, &length)
                    vDSP_sve(values.baseAddress!, 1, &sum, vDSP_Length(count))
                }
                return Pick(token: token, logProb: -log(sum))
            }
        }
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
