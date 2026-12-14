#if canImport(CohereV2Metal)
import CohereV2Metal
import Foundation
import Metal

/// The Metal network of Cohere ASR v2 (hand-written kernels, `CohereV2Metal`): the same calls as the Core ML network,
/// on the GPU. Needs macOS 26 or iOS 26 (Metal 4) and an export with `weights.bin` and `index.json` next to the shared
/// host files. Loading checks the export against the model folder's manifest, so a mismatched export fails to load
/// instead of transcribing differently.
@available(macOS 15, iOS 18, *)
final class CohereV2MetalNetwork: CohereV2Network {
    static let requiredFiles = ["weights.bin", "index.json"]

    struct Encoded {
        /// Which `encode` call this is: the engine holds one window at a time, so only the latest is valid.
        let id: Int
        let encoderFrames: Int
        let melFrames: Int
        let timed: Bool
        let commandBuffer: MTLCommandBuffer
    }

    private let engine: CohereMetalEngine
    private let useGPUMel: Bool
    private var lastEncoded = 0

    var hasPreexpandedEncoderWeights: Bool {
        self.engine.hasPreexpandedEncoderWeights
    }

    init(
        folder: URL, manifest: CohereV2Manifest, timing: Bool,
        preexpandEncoderWeights: Bool? = nil, useGPUMel: Bool = true
    ) throws {
        for name in Self.requiredFiles
        where !FileManager.default.fileExists(atPath: folder.appendingPathComponent(name).path) {
            throw CohereV2Error.missingFile(folder.appendingPathComponent(name).path)
        }
        // Core ML feeds positions 0..<cacheLength and keeps the token predicted at the last one, so the Metal engine
        // holds one more token position than the cache.
        try Self.checkHost(manifest)
        let engine = try CohereMetalEngine(
            folder: folder, maxLen: manifest.decoder.cacheLength + 1, timing: timing,
            preexpandEncoderWeights: preexpandEncoderWeights)
        try Self.check(engine.summary, against: manifest, timing: timing)
        self.engine = engine
        self.useGPUMel = useGPUMel
    }

    func encode(
        samples: [Float], timed: Bool, timings: inout CohereV2WindowTranscript.Timings
    ) throws -> (encoded: Encoded, validFrames: Int)? {
        guard self.useGPUMel else { return nil }
        let started = Date()
        // Any earlier window is invalid from here on, also if this encode fails part way: the GPU buffers change.
        self.lastEncoded += 1
        let encoded = try samples.withUnsafeBufferPointer { raw in
            try self.engine.encode(samples: raw, timed: timed)
        }
        timings.encoder = Date().timeIntervalSince(started)
        return (
            Encoded(
                id: self.lastEncoded, encoderFrames: encoded.T3, melFrames: encoded.T, timed: timed,
                commandBuffer: encoded.commandBuffer),
            encoded.T
        )
    }

    func encode(
        _ features: CohereV2FeatureExtractor.Features, timed: Bool, timings: inout CohereV2WindowTranscript.Timings
    ) throws -> Encoded {
        let started = Date()
        let mels = features.values.count / max(features.frames, 1)
        guard mels == 128, features.validFrames <= features.frames else {
            throw CohereV2Error.predictionFailed("features are \(features.frames) x \(mels), the kernels take 128 mels")
        }
        // Any earlier window is invalid from here on, also if this encode fails part way: the GPU buffers change.
        self.lastEncoded += 1
        let encoded = try features.values.withUnsafeBufferPointer { values in
            try self.engine.encode(features: values, frames: features.validFrames, timed: timed)
        }
        // Do not waitUntilCompleted() here: the decoder's command buffers queue behind this one on the
        // same serial MTLCommandQueue, avoiding an idle CPU-GPU sync bubble between encode and decode.
        timings.encoder = Date().timeIntervalSince(started)
        return Encoded(
            id: self.lastEncoded, encoderFrames: encoded.T3, melFrames: features.validFrames, timed: timed,
            commandBuffer: encoded.commandBuffer)
    }

    func validEncoderFrames(_ window: Encoded) -> Int {
        window.encoderFrames
    }

    func decode(
        _ window: Encoded, prompt: [Int], draft: [Int], options: CohereV2DecodeOptions
    ) throws -> CohereV2Decoded {
        try self.checkCurrent(window)
        if let error = window.commandBuffer.error {
            throw CohereV2Error.predictionFailed("Metal encoder failed: \(error.localizedDescription)")
        }
        let decoded: (ids: [Int], logProbs: [Float], steps: Int, ended: Bool, hitCap: Bool)
        do {
            decoded = try self.engine.decode(
                prompt: prompt, T3: window.encoderFrames, draft: draft,
                firstBanned: options.speechOnly ? prompt.first : nil, maxNew: options.maxTokens)
        } catch {
            // Surface encoder failures first if the upstream encoder CB caused the failure.
            window.commandBuffer.waitUntilCompleted()
            if let encError = window.commandBuffer.error {
                throw CohereV2Error.predictionFailed("Metal encoder failed: \(encError.localizedDescription)")
            }
            throw error
        }
        // Decoder waited on a later CB on the same serial queue, so encode is already complete here.
        window.commandBuffer.waitUntilCompleted()
        if let error = window.commandBuffer.error {
            throw CohereV2Error.predictionFailed("Metal encoder failed: \(error.localizedDescription)")
        }
        return CohereV2Decoded(
            tokens: decoded.ids, capped: decoded.hitCap, steps: decoded.steps, ended: decoded.ended,
            logProbs: options.scored ? decoded.logProbs : [])
    }

    func finalizeTimings(_ window: Encoded, timings: inout CohereV2WindowTranscript.Timings) {
        let gpuStart = window.commandBuffer.gpuStartTime
        let gpuEnd = window.commandBuffer.gpuEndTime
        if gpuEnd > gpuStart {
            let encGpu = gpuEnd - gpuStart
            let totalEncDec = timings.encoder + timings.decoder
            timings.encoder = encGpu
            timings.decoder = max(0, totalEncDec - encGpu)
        }
    }

    func timingHeads(_ window: Encoded) throws -> CohereV2HeadLogits {
        try self.checkCurrent(window)
        guard window.timed else {
            throw CohereV2Error.predictionFailed("the window was encoded without word timing")
        }
        if window.commandBuffer.status != .completed {
            window.commandBuffer.waitUntilCompleted()
        }
        if let error = window.commandBuffer.error {
            throw CohereV2Error.predictionFailed("Metal encoder failed: \(error.localizedDescription)")
        }
        let logits = try self.engine.headLogits()
        let boundary = Array(UnsafeBufferPointer(start: logits.boundary, count: window.melFrames * 2))
        let frames = window.encoderFrames
        let classes = logits.classes
        let ctc = logits.ctc
        // The rows live in the engine's GPU buffer: the closure keeps the network (and so the buffer) alive and reads
        // only while this window is still the one on the GPU.
        return CohereV2HeadLogits(
            ctcClasses: classes, boundary: boundary,
            forEachCTCRow: { [self] rows, body in
                try self.checkCurrent(window)
                guard (0...frames).contains(rows) else {
                    throw CohereV2Error.predictionFailed("asked for \(rows) CTC rows, the window has \(frames)")
                }
                for row in 0..<rows {
                    body(UnsafeBufferPointer(start: ctc + row * classes, count: classes))
                }
            })
    }

    var supportsPreviewReuse: Bool { true }

    func isCurrent(_ window: Encoded) -> Bool {
        window.id == self.lastEncoded
    }

    private func checkCurrent(_ window: Encoded) throws {
        guard self.isCurrent(window) else {
            throw CohereV2Error.predictionFailed("a later window replaced this one on the GPU")
        }
    }

    /// The host side the kernels are built for: 16 kHz audio, 10 ms hops, 128 mels, 8x subsampling, 35 s windows.
    static func checkHost(_ manifest: CohereV2Manifest) throws {
        guard manifest.sampleRate == 16_000, manifest.mel.hopLength == 160, manifest.mel.mels == 128,
            manifest.subsamplingFactor == 8, manifest.windowSeconds <= 35
        else {
            throw CohereV2Error.invalidModel("the Metal kernels do not support this model's audio front end")
        }
    }

    /// The export must be the model the manifest describes: same shapes, end token, prompts and timing heads.
    static func check(_ summary: CohereMetalModelSummary, against manifest: CohereV2Manifest, timing: Bool) throws {
        let dec = manifest.decoder
        var mismatches: [String] = []
        func expect(_ name: String, _ metal: Int?, _ expected: Int) {
            if metal != expected { mismatches.append("\(name) \(metal.map(String.init) ?? "none") vs \(expected)") }
        }
        expect("decoder layers", summary.decoderLayers, dec.layers)
        expect("decoder heads", summary.decoderHeads, dec.heads)
        expect("decoder kv heads", summary.decoderKVHeads, dec.kvHeads)
        expect("decoder head dim", summary.decoderHeadDim, dec.headDim)
        expect("vocabulary", summary.vocabSize, dec.vocabSize)
        expect("end token", summary.eos, manifest.tokens.eos)
        if Float(summary.melPreemphasis) != manifest.mel.preemphasis {
            mismatches.append("mel preemphasis \(summary.melPreemphasis) vs \(manifest.mel.preemphasis)")
        }
        if Float(summary.melLogGuard) != Float(manifest.mel.logGuard) {
            mismatches.append("mel log_guard \(summary.melLogGuard) vs \(manifest.mel.logGuard)")
        }
        if Float(summary.melNormEps) != Float(manifest.mel.normalizeEpsilon) {
            mismatches.append("mel norm_eps \(summary.melNormEps) vs \(manifest.mel.normalizeEpsilon)")
        }
        if timing {
            expect("timestamp layer", summary.timestampLayer, manifest.timing.timestampLayer)
            expect("boundary layer", summary.boundaryLayer, manifest.timing.boundaryLayer)
            expect("CTC classes", summary.ctcClasses, manifest.timing.ctcClasses)
            expect("CTC blank", summary.blank, manifest.timing.blank)
        }
        for (language, modes) in summary.prompts {
            for (modeName, tokens) in modes {
                guard let mode = CohereV2TranscriptMode(rawValue: modeName),
                    let ours = try? manifest.promptTokens(language: language, mode: mode)
                else { continue }
                if ours != tokens { mismatches.append("prompt \(language)/\(modeName) \(tokens) vs \(ours)") }
            }
        }
        guard mismatches.isEmpty else {
            throw CohereV2Error.invalidModel(
                "Metal export does not match the manifest: " + mismatches.joined(separator: "; "))
        }
    }
}
#endif
