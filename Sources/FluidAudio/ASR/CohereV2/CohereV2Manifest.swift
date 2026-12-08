import Foundation

/// `cohere_v2.json`, written by `Tools/cohere-v2-coreml/convert.py` next to the Core ML pieces of one model size.
/// Everything the runtime needs that depends on the size (window, mel settings, decoder shape, prompt tokens, timing
/// head settings) is read from here, so the 2B and nano models share all code.
public struct CohereV2Manifest: Codable, Sendable {
    public struct ModelFile: Codable, Sendable {
        public let file: String
    }

    /// One piece of an encoder shipped in pieces: blocks `[blocks[0], blocks[1])`, run in order.
    public struct VerifyFile: Codable, Sendable {
        public let file: String
        public let block: Int
    }

    public struct EncoderPiece: Codable, Sendable {
        public let file: String
        public let blocks: [Int]
    }

    /// The encoder's subsampler on its own, one fixed chunk per call: `frames` encoder frames from
    /// `8 * (frames + 2 * context)` feature frames, with `context` frames each side that the caller drops.
    public struct SubsamplerFile: Codable, Sendable {
        public let file: String
        public let frames: Int
        public let context: Int
    }

    public struct Files: Codable, Sendable {
        /// The whole encoder in one model, or nil when it ships as `encoderPieces`.
        public let encoder: ModelFile?
        public let encoderPieces: [EncoderPiece]?
        /// Runs before `encoderPieces` when present; the first piece then takes the subsampled frames.
        public let subsampler: SubsamplerFile?
        public let cpuSubsampler: ModelFile?
        public let timingHeads: ModelFile
        public let crossKV: ModelFile
        /// One token per call; nil when `decoderVerify` does every call.
        public let decoderStep: ModelFile?
        /// The decoder checking `block` tokens per call (drafted tokens), sharing `decoderStep`'s cache layout.
        public let decoderVerify: VerifyFile?

        /// The encoder's models after the subsampler, in the order they run.
        public var encoderFiles: [String] {
            if let pieces = self.encoderPieces, !pieces.isEmpty {
                return pieces.map(\.file)
            }
            return self.encoder.map { [$0.file] } ?? []
        }

        /// Every model file, in the order a window runs them.
        public var modelFiles: [String] {
            [self.cpuSubsampler?.file, self.subsampler?.file].compactMap { $0 } + self.encoderFiles
                + [self.timingHeads.file, self.crossKV.file]
                + [self.decoderStep?.file, self.decoderVerify?.file].compactMap { $0 }
        }

        private enum CodingKeys: String, CodingKey {
            case encoder
            case subsampler
            case cpuSubsampler = "cpu_subsampler"
            case encoderPieces = "encoder_pieces"
            case timingHeads = "timing_heads"
            case crossKV = "cross_kv"
            case decoderStep = "decoder_step"
            case decoderVerify = "decoder_verify"
        }
    }

    /// One window length the encoder, timing heads and cross KV take (enumerated shapes when there are several).
    public struct Window: Codable, Sendable, Equatable {
        public let seconds: Double
        public let melFrames: Int
        public let encoderFrames: Int

        private enum CodingKeys: String, CodingKey {
            case seconds
            case melFrames = "mel_frames"
            case encoderFrames = "encoder_frames"
        }
    }

    public struct Precision: Codable, Sendable {
        public let encoder: String
        public let timingHeads: String
        public let decoder: String

        private enum CodingKeys: String, CodingKey {
            case encoder
            case timingHeads = "timing_heads"
            case decoder
        }
    }

    public struct Mel: Codable, Sendable {
        public let nFFT: Int
        public let winLength: Int
        public let hopLength: Int
        public let mels: Int
        public let preemphasis: Float
        public let dither: Float
        public let logGuard: Double
        public let normalizeEpsilon: Double
        public let filters: String

        private enum CodingKeys: String, CodingKey {
            case nFFT = "n_fft"
            case winLength = "win_length"
            case hopLength = "hop_length"
            case mels
            case preemphasis
            case dither
            case logGuard = "log_guard"
            case normalizeEpsilon = "normalize_epsilon"
            case filters
        }
    }

    public struct Decoder: Codable, Sendable {
        public let layers: Int
        public let heads: Int
        public let kvHeads: Int
        public let headDim: Int
        public let cacheLength: Int
        public let vocabSize: Int

        private enum CodingKeys: String, CodingKey {
            case layers
            case heads
            case kvHeads = "kv_heads"
            case headDim = "head_dim"
            case cacheLength = "cache_length"
            case vocabSize = "vocab_size"
        }
    }

    /// One prompt entry: a token id, or a slot (`<|{language}|>`, `<|{transcript_mode}|>`) filled per request.
    public enum PromptEntry: Codable, Sendable, Equatable {
        case token(Int)
        case slot(String)

        public init(from decoder: Swift.Decoder) throws {
            let container = try decoder.singleValueContainer()
            if let id = try? container.decode(Int.self) {
                self = .token(id)
            } else {
                self = .slot(try container.decode(String.self))
            }
        }

        public func encode(to encoder: Encoder) throws {
            var container = encoder.singleValueContainer()
            switch self {
            case .token(let id): try container.encode(id)
            case .slot(let name): try container.encode(name)
            }
        }
    }

    public struct Tokens: Codable, Sendable {
        public let eos: Int
        public let pad: Int
        public let bos: Int
        public let promptTemplate: [PromptEntry]
        public let languages: [String: Int]
        public let transcriptModes: [String: Int]

        private enum CodingKeys: String, CodingKey {
            case eos
            case pad
            case bos
            case promptTemplate = "prompt_template"
            case languages
            case transcriptModes = "transcript_modes"
        }
    }

    public struct Timing: Codable, Sendable {
        public let timestampLayer: Int
        public let boundaryLayer: Int
        public let ctcClasses: Int
        public let blank: Int
        public let ctcVocab: String
        public let boundaryWindowFrames: Int
        public let boundaryPenalty: Double
        public let boundaryMinDurationFrames: Int

        private enum CodingKeys: String, CodingKey {
            case timestampLayer = "timestamp_layer"
            case boundaryLayer = "boundary_layer"
            case ctcClasses = "ctc_classes"
            case blank
            case ctcVocab = "ctc_vocab"
            case boundaryWindowFrames = "boundary_window_frames"
            case boundaryPenalty = "boundary_penalty"
            case boundaryMinDurationFrames = "boundary_min_duration_frames"
        }
    }

    public static let fileName = "cohere_v2.json"

    public let format: Int
    public let size: String
    public let precision: Precision
    public let files: Files
    public let sampleRate: Int
    public let windowSeconds: Double
    public let mel: Mel
    public let melFrames: Int
    public let encoderFrames: Int
    public let subsamplingFactor: Int
    public let decoder: Decoder
    public let tokens: Tokens
    public let timing: Timing
    public let tokenizer: String
    /// Window lengths, shortest first; nil means the one window of `windowSeconds`.
    public let windows: [Window]?
    /// Default compute units per piece (`encoder`, `timing_heads`, `decoder`: `gpu`, `ane`, `cpu` or `all`), used when
    /// the caller passes none.
    public let computeUnits: [String: String]?

    private enum CodingKeys: String, CodingKey {
        case format
        case size
        case precision
        case files
        case sampleRate = "sample_rate"
        case windowSeconds = "window_seconds"
        case mel
        case melFrames = "mel_frames"
        case encoderFrames = "encoder_frames"
        case subsamplingFactor = "subsampling_factor"
        case decoder
        case tokens
        case timing
        case tokenizer
        case windows
        case computeUnits = "compute_units"
    }

    /// Samples in the longest window the encoder takes.
    public var windowSamples: Int { Int((self.windowSeconds * Double(self.sampleRate)).rounded()) }

    /// Every window shape, shortest first.
    public var windowShapes: [Window] {
        if let windows = self.windows, !windows.isEmpty {
            return windows.sorted { $0.melFrames < $1.melFrames }
        }
        return [Window(seconds: self.windowSeconds, melFrames: self.melFrames, encoderFrames: self.encoderFrames)]
    }

    /// The shortest window that holds `melFrames` feature frames.
    public func window(forMelFrames melFrames: Int) -> Window? {
        self.windowShapes.first { $0.melFrames >= melFrames }
    }

    /// Languages the prompt has a token for, plus `auto`.
    public var languages: [String] { self.tokens.languages.keys.sorted() }

    public static func load(from directory: URL) throws -> CohereV2Manifest {
        let url = directory.appendingPathComponent(Self.fileName)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw CohereV2Error.missingFile(url.path)
        }
        do {
            return try JSONDecoder().decode(CohereV2Manifest.self, from: Data(contentsOf: url))
        } catch {
            throw CohereV2Error.invalidManifest("\(url.path): \(error.localizedDescription)")
        }
    }

    /// The decoder prompt for one request: `▁`, start of context, start of transcript, punctuation, mode, language.
    public func promptTokens(language: String, mode: CohereV2TranscriptMode) throws -> [Int] {
        guard let languageToken = self.tokens.languages[language] else {
            throw CohereV2Error.unsupportedLanguage(language, supported: self.languages)
        }
        guard let modeToken = self.tokens.transcriptModes[mode.rawValue] else {
            throw CohereV2Error.invalidManifest("no token for transcript mode \(mode.rawValue)")
        }
        return try self.tokens.promptTemplate.map { entry in
            switch entry {
            case .token(let id):
                return id
            case .slot(let name) where name.contains("{language}"):
                return languageToken
            case .slot(let name) where name.contains("{transcript_mode}"):
                return modeToken
            case .slot(let name):
                throw CohereV2Error.invalidManifest("unknown prompt slot \(name)")
            }
        }
    }
}

/// `verbatim` keeps fillers and repetitions, `clean` removes them.
public enum CohereV2TranscriptMode: String, Sendable, CaseIterable, Codable {
    case verbatim
    case clean
}

public enum CohereV2Error: LocalizedError, Equatable {
    case missingFile(String)
    case invalidManifest(String)
    case invalidModel(String)
    case unsupportedLanguage(String, supported: [String])
    case predictionFailed(String)

    public var errorDescription: String? {
        switch self {
        case .missingFile(let path):
            return "Cohere ASR v2 file not found: \(path)"
        case .invalidManifest(let message):
            return "Invalid Cohere ASR v2 manifest: \(message)"
        case .invalidModel(let message):
            return "Cohere ASR v2 model does not match its manifest: \(message)"
        case .unsupportedLanguage(let language, let supported):
            return "Cohere ASR v2 has no language \(language); supported: \(supported.joined(separator: ", "))"
        case .predictionFailed(let message):
            return "Cohere ASR v2 prediction failed: \(message)"
        }
    }
}
