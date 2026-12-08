#if os(macOS)
import FluidAudio
import Foundation

/// `cohere-v2-transcribe <audio> [options]`: one recording of any length through Cohere ASR v2.
@available(macOS 15, *)
enum CohereV2TranscribeCommand {
    private static let logger = AppLogger(category: "CohereV2Transcribe")

    struct Output: Encodable {
        let text: String
        let words: [MergedWord]
        let windows: [CohereV2WindowTranscript]
        let retries: [CohereV2WindowTranscript]
        let seconds: Double
        let elapsed: Double
        let loadSeconds: Double
        let footprintAfterLoadMB: Double
        let peakFootprintMB: Double
    }

    static func run(arguments: [String]) async {
        do {
            var options = try CohereV2CommandOptions.parse(arguments)
            var outputPath: String?
            if let index = options.rest.firstIndex(of: "--output"), index + 1 < options.rest.count {
                outputPath = options.rest[index + 1]
                options.rest.removeSubrange(index...(index + 1))
            }
            guard let audioPath = options.rest.first else {
                Self.printUsage()
                exit(1)
            }
            let loaded = try await options.load(logger: Self.logger)
            let samples = try AudioConverter().resampleAudioFile(path: audioPath)
            let start = Date()
            let result = try await loaded.manager.transcribe(
                audioSamples: samples, language: options.language, mode: options.mode,
                options: options.managerOptions)
            let elapsed = Date().timeIntervalSince(start)
            let seconds = Double(samples.count) / 16_000
            print(result.text)
            print(
                String(
                    format: "%.1f s audio in %.2f s (RTFx %.1f), %d windows, %d retries, %d capped, peak %.0f MB",
                    seconds, elapsed, seconds / max(elapsed, 1e-9), result.windows.count, result.retries.count,
                    result.cappedWindows, CohereV2CommandOptions.peakFootprintMegabytes()))
            if let outputPath {
                let output = Output(
                    text: result.text, words: result.words, windows: result.windows, retries: result.retries,
                    seconds: seconds, elapsed: elapsed, loadSeconds: loaded.loadSeconds,
                    footprintAfterLoadMB: loaded.footprintAfterLoad,
                    peakFootprintMB: CohereV2CommandOptions.peakFootprintMegabytes())
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .withoutEscapingSlashes]
                try encoder.encode(output).write(to: URL(fileURLWithPath: outputPath))
            }
        } catch {
            Self.logger.error("cohere-v2-transcribe failed: \(error.localizedDescription)")
            exit(1)
        }
    }

    private static func printUsage() {
        print(
            """
            Usage: fluidaudiocli cohere-v2-transcribe <audio> [options]

            \(CohereV2CommandOptions.usage)
                --output <path>      Write text, words, windows and timings as JSON
            """)
    }
}
#endif
