#if os(macOS)
import CoreML
import FluidAudio
import Foundation

/// Options shared by the `cohere-v2-*` commands, and model loading with load time and memory.
@available(macOS 15, *)
struct CohereV2CommandOptions {
    var modelDirectory: URL?
    var size = "2b"
    var language = "en"
    var mode = CohereV2TranscriptMode.verbatim
    /// Compute units per piece name (`encoder`, `timing_heads`, `decoder`) over the model folder's defaults.
    var computeOverrides: [String: MLComputeUnits] = [:]
    var retryRounds = 2
    /// `metal` runs the Metal kernels on a folder with a Metal export; `coreml` (the default) the Core ML pieces.
    var metal = false
    var rest: [String] = []

    static let usage = """
            --model-dir <path>   Model folder (cohere_v2.json + Core ML pieces); default
                                 ~/Library/Application Support/FluidAudio/Models/cohere-asr-v2-<size>
            --size <2b|nano>     Model size when --model-dir is not given (default 2b)
            --language <code>    ar de el en es fr it ja ko nl pl pt vi zh, or auto (default en)
            --mode <verbatim|clean>
            --compute <gpu|cpu|ane|all>  Compute units for every piece (default: the model folder's
                                 compute_units, GPU where it names none)
            --encoder-compute, --heads-compute, --decoder-compute <gpu|cpu|ane|all>  One piece
            --no-retry           Do not decode gaps again (long audio)
            --engine <coreml|metal>  Core ML pieces (default) or the Metal kernels (a folder with a Metal export)
        """

    static func parse(_ arguments: [String]) throws -> CohereV2CommandOptions {
        var options = CohereV2CommandOptions()
        var index = 0
        func value() throws -> String {
            guard index + 1 < arguments.count else {
                throw CohereV2Error.invalidManifest("missing value for \(arguments[index])")
            }
            index += 1
            return arguments[index]
        }
        while index < arguments.count {
            switch arguments[index] {
            case "--model-dir": options.modelDirectory = URL(fileURLWithPath: try value())
            case "--size": options.size = try value()
            case "--language": options.language = try value()
            case "--mode":
                let raw = try value()
                guard let mode = CohereV2TranscriptMode(rawValue: raw) else {
                    throw CohereV2Error.invalidManifest("unknown mode \(raw)")
                }
                options.mode = mode
            case "--compute", "--encoder-compute", "--heads-compute", "--decoder-compute":
                let flag = arguments[index]
                let raw = try value()
                guard let unit = CohereV2ComputeUnits.units(named: raw) else {
                    throw CohereV2Error.invalidManifest("unknown compute \(raw)")
                }
                let pieces: [String: [String]] = [
                    "--compute": ["encoder", "timing_heads", "decoder"], "--encoder-compute": ["encoder"],
                    "--heads-compute": ["timing_heads"], "--decoder-compute": ["decoder"],
                ]
                for piece in pieces[flag] ?? [] {
                    options.computeOverrides[piece] = unit
                }
            case "--no-retry": options.retryRounds = 0
            case "--engine":
                let raw = try value()
                guard raw == "coreml" || raw == "metal" else {
                    throw CohereV2Error.invalidManifest("unknown engine \(raw)")
                }
                options.metal = raw == "metal"
            default: options.rest.append(arguments[index])
            }
            index += 1
        }
        return options
    }

    var resolvedModelDirectory: URL {
        self.modelDirectory
            ?? FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/FluidAudio/Models/cohere-asr-v2-\(self.size)")
    }

    var managerOptions: CohereV2AsrManager.Options {
        CohereV2AsrManager.Options(retryRounds: self.retryRounds)
    }

    struct Loaded {
        let manager: CohereV2AsrManager
        let loadSeconds: Double
        let footprintBeforeLoad: Double
        let footprintAfterLoad: Double
    }

    func load(logger: AppLogger) async throws -> Loaded {
        let directory = self.resolvedModelDirectory
        guard self.metal || CohereV2Models.modelsExist(at: directory) else {
            throw CohereV2Error.missingFile(directory.appendingPathComponent(CohereV2Manifest.fileName).path)
        }
        var units = try CohereV2ComputeUnits.defaults(for: CohereV2Manifest.load(from: directory))
        units.encoder = self.computeOverrides["encoder"] ?? units.encoder
        units.timingHeads = self.computeOverrides["timing_heads"] ?? units.timingHeads
        units.decoder = self.computeOverrides["decoder"] ?? units.decoder
        let before = Self.footprintMegabytes()
        let start = Date()
        let manager = CohereV2AsrManager()
        try await manager.loadModels(from: directory, engine: self.metal ? .metal : .coreML(units))
        let seconds = Date().timeIntervalSince(start)
        let after = Self.footprintMegabytes()
        print(
            String(
                format: "Loaded %@ in %.1f s, footprint %.0f -> %.0f MB", directory.lastPathComponent, seconds, before,
                after))
        return Loaded(manager: manager, loadSeconds: seconds, footprintBeforeLoad: before, footprintAfterLoad: after)
    }

    static func footprintMegabytes() -> Double {
        Double(SystemInfo.physicalFootprintBytes() ?? 0) / 1_048_576
    }

    static func peakFootprintMegabytes() -> Double {
        Double(SystemInfo.peakPhysicalFootprintBytes() ?? 0) / 1_048_576
    }

    /// FLEURS configuration (`en_us`, `cmn_hans_cn`, ...) to the model's language code.
    static func language(forFleurs config: String) -> String {
        if config.hasPrefix("cmn") { return "zh" }
        return String(config.prefix { $0 != "_" })
    }
}
#endif
