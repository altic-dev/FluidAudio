#if os(macOS)
import FluidAudio
import Foundation

/// `cohere-v2-stream <audio> ...`: plays files into the live transcription in real-time-sized chunks (as fast as the
/// model allows) and measures it: delay to the first partial, delay to the final text after the last sample, words
/// of each partial the next one rewrites (all words, and the stable ones), and whether the final text equals
/// `transcribe` on the whole file.
@available(macOS 15, *)
enum CohereV2StreamCommand {
    private static let logger = AppLogger(category: "CohereV2Stream")

    private struct PartialRecord: Encodable {
        let audioSeconds: Double
        let processingSeconds: Double
        let committedWindows: Int
        let text: String
        let changedWords: Int
        let comparedWords: Int
        let changedStableWords: Int
    }

    private struct FileReport: Encodable {
        let file: String
        let seconds: Double
        let partials: [PartialRecord]
        let firstPartialDelay: Double
        let meanPartialProcessing: Double
        let maxPartialProcessing: Double
        let finalDelay: Double
        let changedWordRate: Double
        let changedStableWords: Int
        let finalText: String
        let offlineText: String
        let finalMatchesOffline: Bool
    }

    static func run(arguments: [String]) async {
        do {
            let options = try CohereV2CommandOptions.parse(arguments)
            var files: [String] = []
            var interval = 2.0
            var chunk = 0.5
            var outputPath: String?
            var index = 0
            let rest = options.rest
            while index < rest.count {
                let next = index + 1 < rest.count ? rest[index + 1] : nil
                switch rest[index] {
                case "--interval":
                    interval = next.flatMap(Double.init) ?? interval
                    index += 1
                case "--chunk":
                    chunk = next.flatMap(Double.init) ?? chunk
                    index += 1
                case "--output":
                    outputPath = next
                    index += 1
                default: files.append(rest[index])
                }
                index += 1
            }
            guard !files.isEmpty else {
                print(
                    """
                    Usage: fluidaudiocli cohere-v2-stream <audio>... [options]

                    \(CohereV2CommandOptions.usage)
                        --interval <s>   Seconds of new audio between partials (default 2)
                        --chunk <s>      Seconds per appended chunk (default 0.5)
                        --output <path>  JSON report
                    """)
                exit(1)
            }
            let loaded = try await options.load(logger: Self.logger)
            var reports: [FileReport] = []
            for file in files {
                let url = URL(fileURLWithPath: file)
                var language = options.language
                let metaURL = url.deletingPathExtension().appendingPathExtension("json")
                if let data = try? Data(contentsOf: metaURL),
                    let meta = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                    let fileLanguage = meta["language"] as? String
                {
                    language = fileLanguage
                }
                reports.append(
                    try await Self.stream(
                        file: file, language: language, interval: interval, chunk: chunk, manager: loaded.manager,
                        options: options))
            }
            if let outputPath {
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .withoutEscapingSlashes]
                try encoder.encode(reports).write(to: URL(fileURLWithPath: outputPath))
            }
        } catch {
            Self.logger.error("cohere-v2-stream failed: \(error.localizedDescription)")
            exit(1)
        }
    }

    private static func stream(
        file: String, language: String, interval: Double, chunk: Double, manager: CohereV2AsrManager,
        options: CohereV2CommandOptions
    ) async throws -> FileReport {
        let samples = try AudioConverter().resampleAudioFile(path: file)
        let chunkSamples = max(1, Int(chunk * 16_000))
        try await manager.startStream(
            language: language, mode: options.mode, partialIntervalSeconds: interval, options: options.managerOptions)
        var partials: [CohereV2Partial] = []
        var offset = 0
        while offset < samples.count {
            let end = min(samples.count, offset + chunkSamples)
            if let partial = try await manager.appendStream(Array(samples[offset..<end])) {
                partials.append(partial)
            }
            offset = end
        }
        let finishStart = Date()
        let final = try await manager.finishStream()
        let finalDelay = Date().timeIntervalSince(finishStart)
        let offline = try await manager.transcribe(
            audioSamples: samples, language: language, mode: options.mode, options: options.managerOptions)
        let texts = partials.map { $0.text.split(separator: " ") } + [final.text.split(separator: " ")]
        let records = partials.enumerated().map { index, partial -> PartialRecord in
            let mine = texts[index]
            let next = texts[index + 1]
            let kept = zip(mine, next).prefix { $0 == $1 }.count
            let stable = partial.stableText.split(separator: " ").count
            return PartialRecord(
                audioSeconds: partial.audioSeconds, processingSeconds: partial.processingSeconds,
                committedWindows: partial.committedWindows, text: partial.text, changedWords: mine.count - kept,
                comparedWords: mine.count, changedStableWords: max(0, stable - kept))
        }
        let processing = partials.map(\.processingSeconds)
        let changed = records.map(\.changedWords).reduce(0, +)
        let compared = records.map(\.comparedWords).reduce(0, +)
        let report = FileReport(
            file: URL(fileURLWithPath: file).lastPathComponent, seconds: Double(samples.count) / 16_000,
            partials: records, firstPartialDelay: (partials.first?.processingSeconds ?? 0),
            meanPartialProcessing: processing.isEmpty ? 0 : processing.reduce(0, +) / Double(processing.count),
            maxPartialProcessing: processing.max() ?? 0, finalDelay: finalDelay,
            changedWordRate: compared > 0 ? Double(changed) / Double(compared) : 0,
            changedStableWords: records.map(\.changedStableWords).reduce(0, +), finalText: final.text,
            offlineText: offline.text, finalMatchesOffline: final.text == offline.text)
        print(
            String(
                format:
                    "%@: %.0f s, %d partials, first partial %.2f s after %.1f s of audio, mean %.2f s, final %.2f s, "
                    + "rewritten words %.1f%%, stable words rewritten %d, final == offline %@",
                report.file, report.seconds, partials.count, report.firstPartialDelay, interval,
                report.meanPartialProcessing, finalDelay, report.changedWordRate * 100, report.changedStableWords,
                report.finalMatchesOffline ? "yes" : "NO"))
        return report
    }
}
#endif
