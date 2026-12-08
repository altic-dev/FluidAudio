#if os(macOS)
import FluidAudio
import Foundation

/// `cohere-v2-benchmark`: Cohere ASR v2 on FLEURS (any of its 14 languages) or LibriSpeech, with the shared dataset
/// loaders (`BenchmarkDatasets`) and scoring (`WERCalculator`). Reports WER, CER, RTFx and memory.
@available(macOS 15, *)
enum CohereV2BenchmarkCommand {
    private static let logger = AppLogger(category: "CohereV2Benchmark")

    private struct FileResult: Encodable {
        let file: String
        let language: String
        let reference: String
        let hypothesis: String
        let wer: Double
        let cer: Double
        let seconds: Double
        let elapsed: Double
        let windows: Int
        let retries: Int
        let capped: Int
    }

    private struct SetSummary: Encodable {
        let name: String
        let files: Int
        let wer: Double
        let cer: Double
        let rtfx: Double
        let cappedWindows: Int
    }

    private struct Report: Encodable {
        let model: String
        let sets: [SetSummary]
        let loadSeconds: Double
        let footprintAfterLoadMB: Double
        let peakFootprintMB: Double
        let files: [FileResult]
    }

    static func run(arguments: [String]) async {
        do {
            let options = try CohereV2CommandOptions.parse(arguments)
            var dataset = "fleurs"
            var languages = ["en_us"]
            var subset = "test-clean"
            var maxFiles: Int?
            var fleursDir: String?
            var outputPath = "cohere_v2_benchmark.json"
            var index = 0
            let rest = options.rest
            while index < rest.count {
                let next = index + 1 < rest.count ? rest[index + 1] : nil
                switch rest[index] {
                case "--dataset":
                    dataset = next ?? dataset
                    index += 1
                case "--languages":
                    languages = (next ?? "").split(separator: ",").map(String.init)
                    index += 1
                case "--subset":
                    subset = next ?? subset
                    index += 1
                case "--max-files":
                    maxFiles = next.flatMap(Int.init)
                    index += 1
                case "--fleurs-dir":
                    fleursDir = next
                    index += 1
                case "--output":
                    outputPath = next ?? outputPath
                    index += 1
                case "--help", "-h":
                    Self.printUsage()
                    return
                default: break
                }
                index += 1
            }
            let loaded = try await options.load(logger: Self.logger)
            var sets: [(name: String, language: String, files: [BenchmarkAudioFile])] = []
            switch dataset {
            case "fleurs":
                for config in languages {
                    let files = try await BenchmarkDatasets.fleursFiles(
                        language: config, fleursDir: fleursDir, maxFiles: maxFiles)
                    sets.append(("fleurs-\(config)", CohereV2CommandOptions.language(forFleurs: config), files))
                }
            case "librispeech":
                let benchmark = ASRBenchmark()
                try await benchmark.downloadLibriSpeech(subset: subset)
                let files = try BenchmarkDatasets.libriSpeechFiles(
                    in: benchmark.getLibriSpeechDirectory().appendingPathComponent(subset))
                sets.append(("librispeech-\(subset)", "en", Array(files.prefix(maxFiles ?? files.count))))
            default:
                throw CohereV2Error.invalidManifest("unknown dataset \(dataset)")
            }
            var all: [FileResult] = []
            var summaries: [SetSummary] = []
            for set in sets {
                var results: [FileResult] = []
                for file in set.files {
                    let samples = try AudioConverter().resampleAudioFile(file.audioPath)
                    let start = Date()
                    let result = try await loaded.manager.transcribe(
                        audioSamples: samples, language: set.language, mode: options.mode,
                        options: options.managerOptions)
                    let elapsed = Date().timeIntervalSince(start)
                    let score = WERCalculator.calculateWERAndCER(hypothesis: result.text, reference: file.transcript)
                    results.append(
                        FileResult(
                            file: file.fileName, language: set.language, reference: file.transcript,
                            hypothesis: result.text, wer: score.wer, cer: score.cer,
                            seconds: Double(samples.count) / 16_000, elapsed: elapsed, windows: result.windows.count,
                            retries: result.retries.count, capped: result.cappedWindows))
                }
                let summary = Self.summarize(name: set.name, results)
                summaries.append(summary)
                all += results
                print(
                    String(
                        format: "%@: %d files, WER %.2f%%, CER %.2f%%, RTFx %.1f, capped %d", set.name, summary.files,
                        summary.wer * 100, summary.cer * 100, summary.rtfx, summary.cappedWindows))
            }
            let report = Report(
                model: options.resolvedModelDirectory.lastPathComponent, sets: summaries,
                loadSeconds: loaded.loadSeconds, footprintAfterLoadMB: loaded.footprintAfterLoad,
                peakFootprintMB: CohereV2CommandOptions.peakFootprintMegabytes(), files: all)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .withoutEscapingSlashes]
            try encoder.encode(report).write(to: URL(fileURLWithPath: outputPath))
            print("Wrote \(outputPath)")
        } catch {
            Self.logger.error("cohere-v2-benchmark failed: \(error.localizedDescription)")
            exit(1)
        }
    }

    private static func summarize(name: String, _ results: [FileResult]) -> SetSummary {
        let count = Double(max(results.count, 1))
        let audio = results.map(\.seconds).reduce(0, +)
        let elapsed = results.map(\.elapsed).reduce(0, +)
        return SetSummary(
            name: name, files: results.count, wer: results.map(\.wer).reduce(0, +) / count,
            cer: results.map(\.cer).reduce(0, +) / count, rtfx: elapsed > 0 ? audio / elapsed : 0,
            cappedWindows: results.map(\.capped).reduce(0, +))
    }

    private static func printUsage() {
        print(
            """
            Usage: fluidaudiocli cohere-v2-benchmark [options]

            \(CohereV2CommandOptions.usage)
                --dataset <fleurs|librispeech>  (default fleurs)
                --languages <list>   FLEURS configurations, e.g. en_us,ja_jp,cmn_hans_cn (default en_us)
                --subset <name>      LibriSpeech subset (default test-clean)
                --max-files <n>      Files per set
                --fleurs-dir <path>  FLEURS folder (default ~/Library/Application Support/FluidAudio/FLEURS)
                --output <path>      JSON report (default cohere_v2_benchmark.json)
            """)
    }
}
#endif
