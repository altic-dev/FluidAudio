@preconcurrency import CoreML
import Foundation

#if canImport(CohereV2Metal)
import CohereV2Metal
#endif

/// The transcript of a recording of any length.
@available(macOS 15, iOS 18, *)
public struct CohereV2Transcription: Sendable {
    public let text: String
    /// Words with times in the recording, from the time-based merge (empty for a single window the aligner could not
    /// time).
    public let words: [MergedWord]
    public let windows: [CohereV2WindowTranscript]
    /// Windows decoded again over gaps where the CTC head heard speech no window wrote down.
    public let retries: [CohereV2WindowTranscript]

    /// Windows that ran out of decoder positions (should always be 0).
    public var cappedWindows: Int { (self.windows + self.retries).filter(\.capped).count }
    /// Windows with text but no word times, so the merge could not use them.
    public var untimedWindows: Int {
        (self.windows + self.retries).filter { !$0.text.isEmpty && $0.words.isEmpty }.count
    }
}

/// Where Cohere ASR v2 runs: Core ML (the Neural Engine or GPU, per the manifest or `computeUnits`), or the Metal
/// kernels on the GPU.
@available(macOS 15, iOS 18, *)
public enum CohereV2Engine: Sendable, CustomStringConvertible {
    case coreML(CohereV2ComputeUnits?)
    case metal

    public var description: String {
        switch self {
        case .coreML: "Core ML"
        case .metal: "Metal"
        }
    }
}

@available(macOS 15, iOS 18, *)
extension CohereV2Engine {
    /// Whether the Metal engine can run on this device (OS, GPU and build); when false, `.metal` loads always fail.
    public static var metalIsSupported: Bool {
        #if canImport(CohereV2Metal)
        CohereMetalEngine.isSupported
        #else
        false
        #endif
    }

    /// Files a Metal model folder holds besides the shared host files.
    public static let metalFiles = ["weights.bin", "index.json"]
}

/// Cohere ASR v2 (2B or nano; the size comes from the model folder) on Core ML or Metal.
///
/// Audio up to the model's window (35 s) is one pass. Longer audio is cut into overlapping windows at quiet points
/// (`LongAudioWindowPlanner`), each window's words are timed, and the windows are joined by word times
/// (`TimedWordMerge`); stretches where the CTC head heard speech that no window wrote down are decoded again (retry
/// windows, two rounds). The rules are in `Documentation/ASR/LongAudioMerge.md`.
@available(macOS 15, iOS 18, *)
public actor CohereV2AsrManager {
    public struct Options: Sendable {
        public var windowPlan: LongAudioWindowPlanner.Options
        public var merge: TimedWordMerge.Options
        /// Rounds of retry windows (0 turns them off).
        public var retryRounds: Int
        /// CTC frames with a non-blank argmax inside a gap that make it worth decoding again.
        public var retrySpeechFrames: Int
        /// Frames this close to a gap's edges do not count (they belong to the words around it).
        public var retryEdgeSeconds: Double
        /// Live transcription skips a partial when no new sample is louder than this (-60 dBFS by default).
        public var partialSilenceLevel: Float

        public init(
            windowPlan: LongAudioWindowPlanner.Options = .init(), merge: TimedWordMerge.Options = .init(),
            retryRounds: Int = 2, retrySpeechFrames: Int = 4, retryEdgeSeconds: Double = 0.24,
            partialSilenceLevel: Float = 0.001
        ) {
            self.windowPlan = windowPlan
            self.merge = merge
            self.retryRounds = retryRounds
            self.retrySpeechFrames = retrySpeechFrames
            self.retryEdgeSeconds = retryEdgeSeconds
            self.partialSilenceLevel = partialSilenceLevel
        }
    }

    let logger = AppLogger(category: "CohereV2AsrManager")
    var runner: (any CohereV2WindowRunning)?
    var stream: CohereV2Stream?
    /// Bumped by every load and unload, so a load that finishes after a newer load or an unload is dropped.
    private var loadGeneration = 0

    public init() {}

    public var isLoaded: Bool { self.runner != nil }

    public var manifest: CohereV2Manifest? { self.runner?.manifest }

    /// - Parameter computeUnits: per piece; nil takes the model folder's own defaults (its manifest's
    ///   `compute_units`, GPU where it names none).
    ///   - timing: loads the word timing heads; without them only untimed windows run (`transcribeWindow(timed: false)`).
    ///   - progress: the share of the model's bytes loaded so far (0 to 1), after each piece.
    public func loadModels(
        from directory: URL, computeUnits: CohereV2ComputeUnits? = nil, timing: Bool = true,
        progress: (@Sendable (Double) -> Void)? = nil
    ) async throws {
        try await self.loadModels(
            from: directory, engine: .coreML(computeUnits), timing: timing, progress: progress)
    }

    /// Loads the model folder on `engine`. Both engines give the same calls and the same kinds of results; a folder
    /// that cannot run on the engine (no export for it, a mismatched export, an OS without Metal 4) throws, and the
    /// caller can load it on the other engine.
    public func loadModels(
        from directory: URL, engine: CohereV2Engine, timing: Bool = true,
        progress: (@Sendable (Double) -> Void)? = nil
    ) async throws {
        self.loadGeneration += 1
        let generation = self.loadGeneration
        self.runner = nil
        self.stream = nil
        let runner: any CohereV2WindowRunning
        switch engine {
        case .coreML(let computeUnits):
            let models = try await CohereV2Models.load(
                from: directory, computeUnits: computeUnits, timing: timing, progress: progress)
            runner = try CohereV2WindowRunner<CohereV2CoreMLNetwork>(models: models)
        case .metal:
            runner = try await self.metalRunner(from: directory, timing: timing)
        }
        // An unload, another load, or cancelling the caller while this one awaited wins: this result is dropped.
        try Task.checkCancellation()
        guard generation == self.loadGeneration else { throw CancellationError() }
        self.runner = runner
        if case .metal = engine { progress?(1) }
        self.logger.info(
            "Loaded Cohere ASR v2 \(runner.manifest.size) on \(engine) from \(directory.path), "
                + "cache \(runner.manifest.decoder.cacheLength) positions")
    }

    public func unload() {
        self.loadGeneration += 1
        self.runner = nil
        self.stream = nil
    }

    private func metalRunner(from directory: URL, timing: Bool) async throws -> any CohereV2WindowRunning {
        #if canImport(CohereV2Metal)
        let manifest = try CohereV2Manifest.load(from: directory)
        let melFilters = try CohereV2FeatureExtractor.loadFilters(
            from: directory.appendingPathComponent(manifest.mel.filters))
        let vocabulary = try CohereV2Vocabulary.load(from: directory, manifest: manifest)
        let wordPieces = timing ? try await CohereV2WordPieces.load(from: directory, manifest: manifest) : nil
        // Compiling the kernels takes seconds: skip it for a load that was already cancelled.
        try Task.checkCancellation()
        let network = try CohereV2MetalNetwork(folder: directory, manifest: manifest, timing: timing)
        return try CohereV2WindowRunner(
            manifest: manifest, vocabulary: vocabulary, melFilters: melFilters, wordPieces: wordPieces,
            network: network)
        #else
        throw CohereV2Error.invalidModel("this build has no Metal engine")
        #endif
    }

    /// Transcribes 16 kHz mono samples of any length.
    /// - Parameters:
    ///   - language: one of the manifest's languages (`en`, `ja`, ...) or `auto`.
    public func transcribe(
        audioSamples: [Float], language: String, mode: CohereV2TranscriptMode = .verbatim,
        options: Options = Options()
    ) throws -> CohereV2Transcription {
        let runner = try self.loadedRunner()
        let plan = Self.windowPlan(options, runner: runner)
        let windows = try LongAudioWindowPlanner.plan(samples: audioSamples, options: plan).map { window in
            try runner.run(
                samples: Array(audioSamples[window.startSample..<window.endSample]), startSample: window.startSample,
                language: language, mode: mode)
        }
        return try self.joined(
            windows: windows, samples: audioSamples, language: language, mode: mode, options: options, runner: runner)
    }

    public func transcribe(
        audioFileAt url: URL, language: String, mode: CohereV2TranscriptMode = .verbatim, options: Options = Options()
    ) throws -> CohereV2Transcription {
        let samples = try AudioConverter().resampleAudioFile(url)
        return try self.transcribe(audioSamples: samples, language: language, mode: mode, options: options)
    }

    /// One window of at most the model's window length, starting at `startSample` in the recording.
    /// - Parameter draft: tokens the window probably produces (for example an earlier decode of the same start);
    ///   checked in blocks when the model has a verify decoder, with the same result as plain greedy decoding.
    ///   `timed: false` skips word times (no timing heads run; `words` and `wordTimes` stay empty).
    public func transcribeWindow(
        samples: [Float], startSample: Int = 0, language: String, mode: CohereV2TranscriptMode = .verbatim,
        draft: [Int] = [], timed: Bool = true
    ) throws -> CohereV2WindowTranscript {
        try self.loadedRunner().run(
            samples: samples, startSample: startSample, language: language, mode: mode, draft: draft, timed: timed)
    }

    /// The model's input features for `samples` (normalized log-mel, `[frames, mels]`), for checks and tools.
    public func features(samples: [Float]) throws -> CohereV2FeatureExtractor.Features {
        try self.loadedRunner().featureExtractor.features(samples: samples)
    }

    /// Joins decoded windows (planned on `samples`) into one transcript, with retry windows over skipped speech.
    func joined(
        windows: [CohereV2WindowTranscript], samples: [Float], language: String, mode: CohereV2TranscriptMode,
        options: Options, runner: any CohereV2WindowRunning
    ) throws -> CohereV2Transcription {
        let sampleRate = Double(runner.manifest.sampleRate)
        let timed = windows.map(Self.timedWindow(sampleRate: sampleRate))
        var retries: [CohereV2WindowTranscript] = []
        var tried = Set<[Double]>()
        var merged = TimedWordMerge.merge(timed, options: options.merge)
        for _ in 0..<options.retryRounds {
            let gaps = TimedWordMerge.gaps(in: merged, windows: timed, options: options.merge)
                .filter { !tried.contains([$0.start, $0.end]) }
            for gap in gaps {
                tried.insert([gap.start, gap.end])
                let frames = windows[gap.window].speechFrameCenters.filter {
                    $0 >= gap.start + options.retryEdgeSeconds && $0 <= gap.end - options.retryEdgeSeconds
                }
                guard frames.count >= options.retrySpeechFrames else { continue }
                var start = gap.start
                var end = gap.end
                if end - start > runner.manifest.windowSeconds {
                    let middle = (start + end) / 2
                    start = middle - runner.manifest.windowSeconds / 2
                    end = middle + runner.manifest.windowSeconds / 2
                }
                let first = max(0, Int((start * sampleRate).rounded()))
                let last = min(samples.count, Int((end * sampleRate).rounded()))
                guard last > first else { continue }
                retries.append(
                    try runner.run(
                        samples: Array(samples[first..<last]), startSample: first, language: language, mode: mode))
            }
            retries.sort { $0.startSample < $1.startSample }
            merged = TimedWordMerge.merge(
                timed, retries: retries.map(Self.timedWindow(sampleRate: sampleRate)), options: options.merge)
        }
        let text: String
        if windows.count == 1 && retries.isEmpty {
            text = windows[0].text
        } else {
            text = merged.text
        }
        for window in windows + retries where !window.text.isEmpty && window.words.isEmpty {
            self.logger.warning(
                "Window \(window.startSample)-\(window.endSample) has text but no word times "
                    + "(\(window.alignmentError ?? "no timed word")): \(window.text.prefix(40))")
        }
        return CohereV2Transcription(text: text, words: merged.words, windows: windows, retries: retries)
    }

    static func windowPlan(_ options: Options, runner: any CohereV2WindowRunning) -> LongAudioWindowPlanner.Options {
        var plan = options.windowPlan
        plan.sampleRate = runner.manifest.sampleRate
        plan.maxWindowSeconds = min(plan.maxWindowSeconds, runner.manifest.windowSeconds)
        return plan
    }

    static func timedWindow(sampleRate: Double) -> (CohereV2WindowTranscript) -> TimedWindow {
        { window in
            TimedWindow(
                start: Double(window.startSample) / sampleRate, end: Double(window.endSample) / sampleRate,
                words: window.words)
        }
    }

    func loadedRunner() throws -> any CohereV2WindowRunning {
        guard let runner = self.runner else {
            throw CohereV2Error.predictionFailed("models are not loaded; call loadModels(from:) first")
        }
        return runner
    }
}
