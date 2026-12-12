#if os(macOS)
import FluidAudio
import Foundation

/// `cohere-v2-parity`: runs the Swift pipeline on the parity clips (`Tools/cohere-v2-coreml/reference.py clips`) and on
/// long files, writing what `Tools/cohere-v2-coreml/swift_check.py` compares with the PyTorch reference.
@available(macOS 15, *)
enum CohereV2ParityCommand {
    private static let logger = AppLogger(category: "CohereV2Parity")

    private struct Clip: Decodable {
        let id: String
        let set: String
        let language: String
        let audio: String
        let startSample: Int
        let endSample: Int
        let reference: String?

        private enum CodingKeys: String, CodingKey {
            case id, set, language, audio, reference
            case startSample = "start_sample"
            case endSample = "end_sample"
        }
    }

    private struct ClipResult: Encodable {
        let id: String
        let set: String
        let language: String
        let reference: String?
        let seconds: Double
        let text: String
        /// The clip's one window; nil for a clip longer than a window, which is windowed and merged instead.
        let window: CohereV2WindowTranscript?
        let elapsed: Double
    }

    private struct LongResult: Encodable {
        let id: String
        let language: String
        let seconds: Double
        let text: String
        let words: [MergedWord]
        let windows: [CohereV2WindowTranscript]
        let retries: [CohereV2WindowTranscript]
        let elapsed: Double
    }

    static func run(arguments: [String]) async {
        do {
            let options = try CohereV2CommandOptions.parse(arguments)
            var clipsPath: String?
            var outPath: String?
            var featuresDir: String?
            var only: [String] = []
            var shard: String?
            var longFiles: [String] = []
            var longOut: String?
            var draftCheck = false
            var index = 0
            let rest = options.rest
            while index < rest.count {
                let next = index + 1 < rest.count ? rest[index + 1] : nil
                switch rest[index] {
                case "--clips":
                    clipsPath = next
                    index += 1
                case "--out":
                    outPath = next
                    index += 1
                case "--features-dir":
                    featuresDir = next
                    index += 1
                case "--only":
                    only.append(next ?? "")
                    index += 1
                case "--shard":
                    shard = next
                    index += 1
                case "--long-out":
                    longOut = next
                    index += 1
                case "--long":
                    longFiles.append(next ?? "")
                    index += 1
                case "--draft-check":
                    draftCheck = true
                default: break
                }
                index += 1
            }
            let loaded = try await options.load(logger: Self.logger)
            if let clipsPath, let outPath {
                try await Self.runClips(
                    clipsPath: clipsPath, outPath: outPath, featuresDir: featuresDir, only: only, shard: shard,
                    manager: loaded.manager, options: options, draftCheck: draftCheck)
            }
            if let longOut, !longFiles.isEmpty {
                try await Self.runLong(files: longFiles, outDir: longOut, manager: loaded.manager, options: options)
            }
            print(
                String(
                    format: "load %.1f s, footprint after load %.0f MB, peak %.0f MB", loaded.loadSeconds,
                    loaded.footprintAfterLoad, CohereV2CommandOptions.peakFootprintMegabytes()))
        } catch {
            Self.logger.error("cohere-v2-parity failed: \(error.localizedDescription)")
            exit(1)
        }
    }

    private static func runClips(
        clipsPath: String, outPath: String, featuresDir: String?, only: [String], shard: String?,
        manager: CohereV2AsrManager,
        options: CohereV2CommandOptions, draftCheck: Bool = false
    ) async throws {
        var draftStats = DraftStats()
        defer { if draftCheck { print(draftStats.summary) } }
        let decoder = JSONDecoder()
        var clips = try String(contentsOfFile: clipsPath, encoding: .utf8).split(separator: "\n").map {
            try decoder.decode(Clip.self, from: Data($0.utf8))
        }
        if !only.isEmpty {
            clips = clips.filter { clip in only.contains { clip.set.hasPrefix($0) || clip.id == $0 } }
        }
        if let shard, let slash = shard.firstIndex(of: "/"), let part = Int(shard[..<slash]),
            let parts = Int(shard[shard.index(after: slash)...]), parts > 0
        {
            clips = clips.enumerated().filter { $0.offset % parts == part }.map(\.element)
        }
        var finished = Set<String>()
        if let existing = try? String(contentsOfFile: outPath, encoding: .utf8) {
            for line in existing.split(separator: "\n") {
                guard let row = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any],
                    let id = row["id"] as? String
                else { continue }
                finished.insert(id)
            }
        } else {
            FileManager.default.createFile(atPath: outPath, contents: nil)
        }
        clips = clips.filter { !finished.contains($0.id) }
        let handle = try FileHandle(forWritingTo: URL(fileURLWithPath: outPath))
        try handle.seekToEnd()
        defer { try? handle.close() }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.withoutEscapingSlashes]
        var audioCache: (path: String, samples: [Float])?
        for clip in clips {
            if audioCache?.path != clip.audio {
                audioCache = (clip.audio, try AudioConverter().resampleAudioFile(path: clip.audio))
            }
            let samples = Array(audioCache!.samples[clip.startSample..<clip.endSample])
            if let featuresDir {
                try await Self.writeFeatures(samples: samples, to: "\(featuresDir)/\(clip.id).f32", manager: manager)
            }
            let start = Date()
            let window: CohereV2WindowTranscript?
            let text: String
            if samples.count > (await manager.manifest?.windowSamples ?? 0) {
                window = nil
                text = try await manager.transcribe(
                    audioSamples: samples, language: clip.language, mode: options.mode, options: options.managerOptions
                ).text
            } else {
                let single = try await manager.transcribeWindow(
                    samples: samples, startSample: 0, language: clip.language, mode: options.mode)
                window = single
                text = single.text
                if draftCheck {
                    try await draftStats.check(
                        single, samples: samples, language: clip.language, mode: options.mode, manager: manager)
                }
            }
            let elapsed = Date().timeIntervalSince(start)
            let row = ClipResult(
                id: clip.id, set: clip.set, language: clip.language, reference: clip.reference,
                seconds: Double(samples.count) / 16_000, text: text, window: window, elapsed: elapsed)
            handle.write(try encoder.encode(row))
            handle.write(Data("\n".utf8))
            print(
                String(
                    format: "%@: %d tokens, %.2f s%@", clip.id, window?.tokens.count ?? -1, elapsed,
                    window?.capped == true ? " CAPPED" : ""))
        }
    }

    /// Decodes each window again from a draft shaped like a previous live update (the first 75% of its own tokens
    /// with one token changed at 40%) and checks the result is the same tokens, with the decoder time and calls.
    struct DraftStats {
        var windows = 0
        var identical = 0
        var plainDecoder = 0.0
        var draftedDecoder = 0.0
        var plainCalls = 0
        var draftedCalls = 0
        var differing: [String] = []

        mutating func check(
            _ plain: CohereV2WindowTranscript, samples: [Float], language: String, mode: CohereV2TranscriptMode,
            manager: CohereV2AsrManager
        ) async throws {
            guard plain.tokens.count >= 4 else { return }
            var draft = Array(plain.tokens.prefix(plain.tokens.count * 3 / 4))
            let changed = draft.count * 2 / 5
            draft[changed] = draft[changed] == 1 ? 2 : 1
            let drafted = try await manager.transcribeWindow(
                samples: samples, startSample: 0, language: language, mode: mode, draft: draft)
            self.windows += 1
            if drafted.tokens == plain.tokens && drafted.capped == plain.capped {
                self.identical += 1
            } else {
                self.differing.append(drafted.text)
            }
            self.plainDecoder += plain.timings.decoder
            self.draftedDecoder += drafted.timings.decoder
            self.plainCalls += plain.timings.decoderSteps
            self.draftedCalls += drafted.timings.decoderSteps
        }

        var summary: String {
            String(
                format: "draft check: %d/%d windows identical; decoder %.1f s -> %.1f s (%.1fx), calls %d -> %d",
                self.identical, self.windows, self.plainDecoder, self.draftedDecoder,
                self.plainDecoder / max(self.draftedDecoder, 1e-9), self.plainCalls, self.draftedCalls)
        }
    }

    private static func writeFeatures(samples: [Float], to path: String, manager: CohereV2AsrManager) async throws {
        let features = try await manager.features(samples: samples)
        let data = features.values.withUnsafeBufferPointer { Data(buffer: $0) }
        try data.write(to: URL(fileURLWithPath: path))
    }

    private static func runLong(
        files: [String], outDir: String, manager: CohereV2AsrManager, options: CohereV2CommandOptions
    ) async throws {
        try FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .withoutEscapingSlashes]
        for file in files {
            let url = URL(fileURLWithPath: file)
            let id = url.deletingPathExtension().lastPathComponent
            let metaURL = url.deletingPathExtension().appendingPathExtension("json")
            var language = options.language
            if let data = try? Data(contentsOf: metaURL),
                let meta = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                let fileLanguage = meta["language"] as? String
            {
                language = fileLanguage
            }
            let samples = try AudioConverter().resampleAudioFile(url)
            let start = Date()
            let result = try await manager.transcribe(
                audioSamples: samples, language: language, mode: options.mode, options: options.managerOptions)
            let elapsed = Date().timeIntervalSince(start)
            let output = LongResult(
                id: id, language: language, seconds: Double(samples.count) / 16_000, text: result.text,
                words: result.words, windows: result.windows, retries: result.retries, elapsed: elapsed)
            try encoder.encode(output).write(to: URL(fileURLWithPath: outDir).appendingPathComponent("\(id).json"))
            print(
                String(
                    format: "%@: %d windows, %d retries, %d capped, %.1f s", id, result.windows.count,
                    result.retries.count, result.cappedWindows, elapsed))
        }
    }
}
#endif
