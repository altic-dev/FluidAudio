#if os(macOS)
import AVFoundation
import FluidAudio
import Foundation
import MachTaskSelfWrapper

// Using @main instead of main.swift for Swift 6 compatibility.
// This provides an explicit async context and clear isolation semantics.
@main
struct FluidAudioCLI {
    static let cliLogger = AppLogger(category: "Main")

    // swiftlint:disable:next cyclomatic_complexity function_body_length
    static func main() async {
        let arguments = CommandLine.arguments

        guard arguments.count > 1 else {
            printUsage()
            exitWithPeakMemory(1)
        }

        // Log system information once at application startup
        await SystemInfo.logOnce(using: cliLogger)

        let command = arguments[1]

        defer {
            logPeakMemoryUsage()
        }

        switch command {
        case "vad-benchmark":
            await VadBenchmark.runVadBenchmark(arguments: Array(arguments.dropFirst(2)))
        case "vad-analyze":
            await VadAnalyzeCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "asr-benchmark":
            await ASRBenchmark.runASRBenchmark(arguments: Array(arguments.dropFirst(2)))
        case "fleurs-benchmark":
            await FLEURSBenchmark.runCLI(arguments: Array(arguments.dropFirst(2)))
        case "transcribe":
            await TranscribeCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "word-audio-probe":
            await WordAudioProbeCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "pronunciation-benchmark":
            await PronunciationBenchmarkCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "multi-stream":
            await MultiStreamCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "tts":
            await TTS.run(arguments: Array(arguments.dropFirst(2)))
        case "diarization-benchmark":
            await StreamDiarizationBenchmark.run(arguments: Array(arguments.dropFirst(2)))
        case "process":
            await ProcessCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "download":
            await DownloadCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "parakeet-eou":
            await ParakeetEouCommand.main(Array(arguments.dropFirst(2)))
        case "ctc-earnings-benchmark":
            await CtcEarningsBenchmark.runCLI(arguments: Array(arguments.dropFirst(2)))
        case "sortformer":
            await SortformerCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "sortformer-benchmark":
            await SortformerBenchmark.run(arguments: Array(arguments.dropFirst(2)))
        case "lseend":
            await LSEENDCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "lseend-benchmark":
            await LSEENDBenchmark.run(arguments: Array(arguments.dropFirst(2)))
        case "qwen3-benchmark":
            await Qwen3AsrBenchmark.runCLI(arguments: Array(arguments.dropFirst(2)))
        case "qwen3-transcribe":
            await Qwen3TranscribeCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "merge-windows":
            if #available(macOS 15, *) {
                await MergeWindowsCommand.run(arguments: Array(arguments.dropFirst(2)))
            } else {
                cliLogger.error("merge-windows requires macOS 15 or later")
                exitWithPeakMemory(1)
            }
        case "cohere-v2-transcribe", "cohere-v2-benchmark", "cohere-v2-parity", "cohere-v2-stream":
            guard #available(macOS 15, *) else {
                cliLogger.error("\(command) requires macOS 15 or later")
                exitWithPeakMemory(1)
            }
            let rest = Array(arguments.dropFirst(2))
            switch command {
            case "cohere-v2-transcribe": await CohereV2TranscribeCommand.run(arguments: rest)
            case "cohere-v2-benchmark": await CohereV2BenchmarkCommand.run(arguments: rest)
            case "cohere-v2-stream": await CohereV2StreamCommand.run(arguments: rest)
            default: await CohereV2ParityCommand.run(arguments: rest)
            }
        case "granite-transcribe":
            await GraniteTranscribeCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "g2p-benchmark":
            await G2PBenchmark.run(arguments: Array(arguments.dropFirst(2)))
        case "nemotron-benchmark":
            await NemotronBenchmark.run(arguments: Array(arguments.dropFirst(2)))
        case "nemotron-commonvoice-benchmark":
            await NemotronCommonVoiceBenchmark.run(arguments: Array(arguments.dropFirst(2)))
        case "nemotron-transcribe":
            await NemotronTranscribe.run(arguments: Array(arguments.dropFirst(2)))
        case "help", "--help", "-h":
            printUsage()
        default:
            cliLogger.error("Unknown command: \(command)")
            printUsage()
            exit(1)
        }
    }

    // swiftlint:disable:next function_body_length
    static func printUsage() {
        cliLogger.info(
            """
            FluidAudio CLI

            Usage: fluidaudio <command> [options]

            Commands:
                process                 Process a single audio file for diarization
                diarization-benchmark   Run diarization benchmark
                vad-benchmark           Run VAD-specific benchmark
                vad-analyze             Inspect VAD segmentation and streaming events
                asr-benchmark           Run ASR benchmark on LibriSpeech
                fleurs-benchmark        Run multilingual ASR benchmark on FLEURS dataset
                transcribe              Transcribe audio file using streaming ASR
                word-audio-probe        Extract and play one transcribed word's audio span
                pronunciation-benchmark
                                        Benchmark pronunciation matching with up to 100 prototypes
                multi-stream            Transcribe multiple audio files in parallel
                tts                     Synthesize speech from text using Kokoro TTS
                parakeet-eou            Run Parakeet EOU Streaming ASR on a single file
                ctc-earnings-benchmark  Run CTC keyword spotting benchmark on Earnings22
                sortformer              Run Sortformer streaming diarization
                sortformer-benchmark    Run Sortformer benchmark on AMI dataset
                lseend                  Run LS-EEND diarization on a single file
                lseend-benchmark        Run LS-EEND benchmark on AMI dataset
                qwen3-benchmark         Run Qwen3 ASR benchmark
                qwen3-transcribe        Transcribe using Qwen3 ASR
                granite-transcribe      Transcribe using Granite NAR CoreML
                cohere-v2-transcribe    Transcribe using Cohere ASR v2 (2B or nano, any length, word times)
                cohere-v2-benchmark     Run Cohere ASR v2 on FLEURS or LibriSpeech (WER, CER, RTFx, memory)
                cohere-v2-parity        Run Cohere ASR v2 on parity clips and long files for the PyTorch checks
                cohere-v2-stream        Live Cohere ASR v2 on files: partial delay, final delay, changed words
                merge-windows           Merge timed window transcripts of long audio by word times
                g2p-benchmark           Run multilingual G2P benchmark
                nemotron-benchmark      Run Nemotron 0.6B streaming ASR benchmark
                nemotron-commonvoice-benchmark
                                        Run Nemotron on Mozilla Common Voice TSV splits
                nemotron-transcribe     Transcribe custom audio files with Nemotron
                download                Download evaluation datasets
                help                    Show this help message

            Run 'fluidaudio <command> --help' for command-specific options.

            Examples:
                fluidaudio process audio.wav --output results.json

                fluidaudio diarization-benchmark --single-file ES2004a

                fluidaudio asr-benchmark --subset test-clean --max-files 100

                fluidaudio fleurs-benchmark --languages en_us,fr_fr --samples 10

                fluidaudio transcribe audio.wav --low-latency

                fluidaudio multi-stream audio1.wav audio2.wav

                fluidaudio tts "Hello world" --output hello.wav

                fluidaudio vad-analyze audio.wav --streaming

                fluidaudio download --dataset ami-sdm
            """
        )
    }

    static func fetchPeakMemoryUsageBytes() -> UInt64? {
        var info = task_vm_info_data_t()
        var count =
            mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size)
            / mach_msg_type_number_t(MemoryLayout<natural_t>.size)

        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(
                    get_current_task_port(),
                    task_flavor_t(TASK_VM_INFO),
                    $0,
                    &count)
            }
        }

        guard result == KERN_SUCCESS else {
            return nil
        }

        return info.resident_size_peak
    }

    static func logPeakMemoryUsage() {
        guard let peakBytes = fetchPeakMemoryUsageBytes() else {
            cliLogger.error("Unable to determine peak memory usage")
            return
        }

        let peakGigabytes = Double(peakBytes) / 1024.0 / 1024.0 / 1024.0
        let formatted = String(format: "%.3f", peakGigabytes)
        cliLogger.info(
            "Peak memory usage (process-wide): \(formatted) GB"
        )
    }

    static func exitWithPeakMemory(_ code: Int32) -> Never {
        logPeakMemoryUsage()
        exit(code)
    }
}
#else
#error("FluidAudioCLI is only supported on macOS")
#endif
