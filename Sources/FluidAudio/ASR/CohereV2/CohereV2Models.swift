@preconcurrency import CoreML
import Foundation

/// Compute units per Cohere ASR v2 piece. The full-precision Mac build runs fp32 parts, which the Neural Engine does
/// not run, so the default is the GPU everywhere.
public struct CohereV2ComputeUnits: Sendable {
    public var encoder: MLComputeUnits
    public var timingHeads: MLComputeUnits
    public var decoder: MLComputeUnits

    public init(encoder: MLComputeUnits, timingHeads: MLComputeUnits, decoder: MLComputeUnits) {
        self.encoder = encoder
        self.timingHeads = timingHeads
        self.decoder = decoder
    }

    public init(uniform: MLComputeUnits) {
        self.init(encoder: uniform, timingHeads: uniform, decoder: uniform)
    }

    public static let gpu = CohereV2ComputeUnits(uniform: .cpuAndGPU)

    /// `gpu`, `ane`, `cpu` or `all`.
    public static func units(named name: String) -> MLComputeUnits? {
        ["gpu": .cpuAndGPU, "ane": .cpuAndNeuralEngine, "cpu": .cpuOnly, "all": .all][name]
    }

    /// The manifest's defaults (`compute_units`), GPU for any piece it does not name.
    public static func defaults(for manifest: CohereV2Manifest) throws -> CohereV2ComputeUnits {
        let named = manifest.computeUnits ?? [:]
        func units(_ piece: String) throws -> MLComputeUnits {
            guard let name = named[piece] else { return .cpuAndGPU }
            guard let units = Self.units(named: name) else {
                throw CohereV2Error.invalidManifest("unknown compute units \(name) for \(piece)")
            }
            return units
        }
        return CohereV2ComputeUnits(
            encoder: try units("encoder"), timingHeads: try units("timing_heads"), decoder: try units("decoder"))
    }
}

/// The Core ML pieces, manifest, vocabulary and mel filterbank of one Cohere ASR v2 model folder (any size).
///
/// Folder layout (written by `Tools/cohere-v2-coreml/convert.py`): `cohere_v2.json`, `CohereEncoder.mlmodelc`,
/// `CohereTimingHeads.mlmodelc`, `CohereCrossKV.mlmodelc`, `CohereDecoderStep.mlmodelc`, `tokenizer.json`,
/// `tokenizer_config.json`, `ctc_vocab.json`, `mel_filters.bin`.
@available(macOS 15, iOS 18, *)
public struct CohereV2Models {
    public let directory: URL
    public let manifest: CohereV2Manifest
    public let vocabulary: CohereV2Vocabulary
    let wordPieces: CohereV2WordPieces?
    let melFilters: [Float]
    /// The encoder, or its pieces in the order they run.
    let encoderPieces: [MLModel]
    let subsampler: MLModel?
    let cpuSubsampler: ConvSubsampler?
    let timingHeads: MLModel?
    let crossKV: MLModel
    let decoderStep: MLModel?
    let decoderVerify: MLModel?
    /// Tokens `decoderVerify` checks per call.
    let verifyBlock: Int
    /// Decoder positions, read from the decoder's `self_keys` input.
    public let cacheLength: Int
    let decoderCacheType: MLMultiArrayDataType
    /// Element type of the decoder's cross-attention inputs.
    let crossCacheType: MLMultiArrayDataType

    public static func requiredFiles(for manifest: CohereV2Manifest) -> [String] {
        [CohereV2Manifest.fileName] + manifest.files.modelFiles + [
            manifest.tokenizer, "tokenizer_config.json", manifest.timing.ctcVocab, manifest.mel.filters,
        ]
    }

    public static func modelsExist(at directory: URL) -> Bool {
        guard let manifest = try? CohereV2Manifest.load(from: directory) else { return false }
        return Self.requiredFiles(for: manifest).allSatisfy {
            FileManager.default.fileExists(atPath: directory.appendingPathComponent($0).path)
        }
    }

    /// - Parameters:
    ///   - computeUnits: per piece; nil takes the manifest's `compute_units` (GPU where it names none).
    ///   - timing: loads the word timing heads; without them windows only run untimed.
    ///   - progress: the share of the model's bytes loaded so far (0 to 1), after each piece.
    public static func load(
        from directory: URL, computeUnits: CohereV2ComputeUnits? = nil, timing: Bool = true,
        progress: (@Sendable (Double) -> Void)? = nil
    ) async throws -> CohereV2Models {
        let manifest = try CohereV2Manifest.load(from: directory)
        let computeUnits = try computeUnits ?? CohereV2ComputeUnits.defaults(for: manifest)
        guard !manifest.files.encoderFiles.isEmpty else {
            throw CohereV2Error.invalidManifest("no encoder file")
        }
        guard manifest.files.subsampler == nil || manifest.files.cpuSubsampler == nil else {
            throw CohereV2Error.invalidManifest("subsampler and cpu_subsampler are both set")
        }
        guard manifest.files.decoderStep != nil || manifest.files.decoderVerify != nil else {
            throw CohereV2Error.invalidManifest("no decoder file")
        }
        for name in Self.requiredFiles(for: manifest)
        where !FileManager.default.fileExists(atPath: directory.appendingPathComponent(name).path) {
            throw CohereV2Error.missingFile(directory.appendingPathComponent(name).path)
        }
        let melFilters = try CohereV2FeatureExtractor.loadFilters(
            from: directory.appendingPathComponent(manifest.mel.filters))
        let vocabulary = try CohereV2Vocabulary.load(from: directory, manifest: manifest)
        let wordPieces = timing ? try await CohereV2WordPieces.load(from: directory, manifest: manifest) : nil
        let pieceFiles = (manifest.files.subsampler.map { [$0.file] } ?? []) + manifest.files.encoderFiles
            + (timing ? [manifest.files.timingHeads.file] : []) + [manifest.files.crossKV.file]
            + [manifest.files.decoderStep?.file, manifest.files.decoderVerify?.file].compactMap { $0 }
        // Progress follows the first load's Neural Engine compile, which builds a piece once per input shape: the
        // encoder pieces and cross-KV take every window, so their bytes count once per window.
        let windows = max(1, manifest.windowShapes.count)
        let perWindow = Set(manifest.files.encoderFiles + [manifest.files.crossKV.file])
        let pieceWork = Dictionary(
            pieceFiles.map { file in
                let bytes = Self.bytes(of: directory.appendingPathComponent(file))
                return (file, perWindow.contains(file) ? bytes * windows : bytes)
            },
            uniquingKeysWith: { a, _ in a })
        let totalWork = max(1, pieceWork.values.reduce(0, +))
        var doneWork = 0
        progress?(0)
        func load(_ file: String, units: MLComputeUnits) async throws -> MLModel {
            try Task.checkCancellation()
            let model = try await Self.loadModel(file, in: directory, units: units)
            doneWork += pieceWork[file] ?? 0
            progress?(min(1, Double(doneWork) / Double(totalWork)))
            return model
        }
        var cpuSubsampler: ConvSubsampler?
        if let file = manifest.files.cpuSubsampler?.file {
            guard let loaded = ConvSubsampler(url: directory.appendingPathComponent(file)) else {
                throw CohereV2Error.invalidModel("\(file) is not a subsampler weights file")
            }
            cpuSubsampler = loaded
        }
        var subsampler: MLModel?
        if let file = manifest.files.subsampler?.file {
            subsampler = try await load(file, units: computeUnits.encoder)
        }
        var encoderPieces: [MLModel] = []
        for file in manifest.files.encoderFiles {
            encoderPieces.append(try await load(file, units: computeUnits.encoder))
        }
        var timingHeads: MLModel?
        if timing {
            timingHeads = try await load(manifest.files.timingHeads.file, units: computeUnits.timingHeads)
        }
        let crossKV = try await load(manifest.files.crossKV.file, units: computeUnits.decoder)
        var decoderStep: MLModel?
        if let step = manifest.files.decoderStep {
            decoderStep = try await load(step.file, units: computeUnits.decoder)
        }
        var decoderVerify: MLModel?
        if let verify = manifest.files.decoderVerify {
            decoderVerify = try await load(verify.file, units: computeUnits.decoder)
        }
        if let cpuSubsampler {
            guard cpuSubsampler.mels == manifest.mel.mels else {
                throw CohereV2Error.invalidModel(
                    "subsampler takes \(cpuSubsampler.mels) mels, manifest says \(manifest.mel.mels)")
            }
            let accepted = try Self.shapes(of: "hidden_in", in: encoderPieces[0])
            for window in manifest.windowShapes {
                let frames = ConvSubsampler.outputFrames(forInputFrames: window.melFrames)
                guard frames == window.encoderFrames,
                    accepted.contains([1, frames, cpuSubsampler.hiddenSize])
                else {
                    throw CohereV2Error.invalidModel(
                        "encoder takes hidden_in \(accepted), subsampler writes [1, \(frames), \(cpuSubsampler.hiddenSize)]"
                            + " for the \(window.seconds) s window")
                }
            }
        } else if let chunk = manifest.files.subsampler, let subsampler {
            let needed = [1, 8 * (chunk.frames + 2 * chunk.context), manifest.mel.mels]
            guard try Self.shapes(of: "features", in: subsampler) == [needed] else {
                throw CohereV2Error.invalidModel("subsampler does not take features \(needed)")
            }
        } else {
            let accepted = try Self.shapes(of: "features", in: encoderPieces[0])
            for window in manifest.windowShapes where !accepted.contains([1, window.melFrames, manifest.mel.mels]) {
                throw CohereV2Error.invalidModel(
                    "encoder takes features \(accepted), manifest window needs [1, \(window.melFrames), \(manifest.mel.mels)]"
                )
            }
        }
        let decoder = (decoderStep ?? decoderVerify)!
        let crossKeys = try Self.shape(of: "cross_keys", in: decoder)
        guard crossKeys.last == manifest.encoderFrames else {
            throw CohereV2Error.invalidModel(
                "decoder attends to \(crossKeys.last ?? 0) encoder frames, manifest says \(manifest.encoderFrames)")
        }
        let keys = try Self.shape(of: "self_keys", in: decoder)
        let dec = manifest.decoder
        guard keys.count == 4, keys[0] == dec.layers, keys[1] == dec.kvHeads, keys[3] == dec.headDim else {
            throw CohereV2Error.invalidModel("decoder self_keys \(keys) does not match the manifest's decoder")
        }
        guard keys[2] == dec.cacheLength else {
            throw CohereV2Error.invalidModel(
                "decoder cache holds \(keys[2]) positions, manifest says \(dec.cacheLength)")
        }
        let inputs = decoder.modelDescription.inputDescriptionsByName
        let cacheType = inputs["self_keys"]?.multiArrayConstraint?.dataType ?? .float32
        let crossType = inputs["cross_keys"]?.multiArrayConstraint?.dataType ?? .float32
        return CohereV2Models(
            directory: directory, manifest: manifest, vocabulary: vocabulary, wordPieces: wordPieces,
            melFilters: melFilters,
            encoderPieces: encoderPieces, subsampler: subsampler, cpuSubsampler: cpuSubsampler, timingHeads: timingHeads, crossKV: crossKV, decoderStep: decoderStep,
            decoderVerify: decoderVerify, verifyBlock: manifest.files.decoderVerify?.block ?? 1, cacheLength: keys[2],
            decoderCacheType: cacheType, crossCacheType: crossType)
    }

    private static func bytes(of url: URL) -> Int {
        guard let files = FileManager.default.enumerator(at: url, includingPropertiesForKeys: [.fileSizeKey]) else {
            return 0
        }
        return files.compactMap { ($0 as? URL).flatMap { try? $0.resourceValues(forKeys: [.fileSizeKey]).fileSize } }
            .reduce(0, +)
    }

    private static func loadModel(_ name: String, in directory: URL, units: MLComputeUnits) async throws -> MLModel {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = units
        return try await MLModel.load(contentsOf: directory.appendingPathComponent(name), configuration: configuration)
    }

    /// Every shape an input takes: its enumerated shapes, or its one fixed shape.
    private static func shapes(of input: String, in model: MLModel) throws -> [[Int]] {
        guard let constraint = model.modelDescription.inputDescriptionsByName[input]?.multiArrayConstraint else {
            throw CohereV2Error.invalidModel("missing input \(input)")
        }
        let enumerated = constraint.shapeConstraint.enumeratedShapes.map { $0.map(\.intValue) }
        return enumerated.isEmpty ? [constraint.shape.map(\.intValue)] : enumerated
    }

    private static func shape(of input: String, in model: MLModel) throws -> [Int] {
        guard let constraint = model.modelDescription.inputDescriptionsByName[input]?.multiArrayConstraint else {
            throw CohereV2Error.invalidModel("missing input \(input)")
        }
        return constraint.shape.map(\.intValue)
    }
}
