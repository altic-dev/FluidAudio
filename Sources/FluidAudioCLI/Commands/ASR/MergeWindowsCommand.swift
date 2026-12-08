#if os(macOS)
import AVFoundation
import FluidAudio
import Foundation

/// Merges timed window transcripts (`TimedWordMerge`) from a JSON file and, given the audio, checks the window plan.
@available(macOS 15, *)
enum MergeWindowsCommand {
    private static let logger = AppLogger(category: "MergeWindows")

    private struct Input: Decodable {
        struct Window: Decodable {
            let start: Double
            let end: Double
            let words: [TimedWord]
            let startSample: Int?
            let endSample: Int?

            private enum CodingKeys: String, CodingKey {
                case start, end, words
                case startSample = "start_sample"
                case endSample = "end_sample"
            }
        }

        let windows: [Window]
        let retries: [Window]?
    }

    private struct GapOutput: Encodable {
        let start: Double
        let end: Double
        let window: Int
    }

    private struct Output: Encodable {
        let merged: MergedTranscript
        let gaps: [GapOutput]
        let plannedWindows: [[Int]]?
        let planMatches: Bool?

        private enum CodingKeys: String, CodingKey {
            case merged, gaps
            case plannedWindows = "planned_windows"
            case planMatches = "plan_matches"
        }
    }

    static func run(arguments: [String]) async {
        guard let inputPath = arguments.first, inputPath.hasPrefix("-") == false else {
            self.printUsage()
            exit(1)
        }
        var audioPath: String?
        var outputPath: String?
        var index = 1
        while index < arguments.count {
            switch arguments[index] {
            case "--audio" where index + 1 < arguments.count:
                audioPath = arguments[index + 1]
                index += 1
            case "--output" where index + 1 < arguments.count:
                outputPath = arguments[index + 1]
                index += 1
            case "--help", "-h":
                self.printUsage()
                exit(0)
            default:
                self.logger.warning("Unknown option: \(arguments[index])")
            }
            index += 1
        }

        do {
            let input = try JSONDecoder().decode(Input.self, from: Data(contentsOf: URL(fileURLWithPath: inputPath)))
            let windows = input.windows.map { TimedWindow(start: $0.start, end: $0.end, words: $0.words) }
            let retries = (input.retries ?? []).map { TimedWindow(start: $0.start, end: $0.end, words: $0.words) }
            let merged = TimedWordMerge.merge(windows, retries: retries)
            let gaps = TimedWordMerge.gaps(in: merged, windows: windows).map {
                GapOutput(start: $0.start, end: $0.end, window: $0.window)
            }

            var planned: [[Int]]?
            var matches: Bool?
            if let audioPath {
                let samples = try self.readPCM16Mono(path: audioPath)
                let plan = LongAudioWindowPlanner.plan(samples: samples)
                planned = plan.map { [$0.startSample, $0.endSample] }
                let given = input.windows.compactMap { window -> [Int]? in
                    guard let start = window.startSample, let end = window.endSample else { return nil }
                    return [start, end]
                }
                matches = given == planned
            }

            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
            let data = try encoder.encode(
                Output(merged: merged, gaps: gaps, plannedWindows: planned, planMatches: matches))
            if let outputPath {
                try data.write(to: URL(fileURLWithPath: outputPath))
            } else {
                print(merged.text)
            }
            if matches == false {
                self.logger.error("The window plan differs from the windows in \(inputPath)")
                exit(2)
            }
        } catch {
            self.logger.error("merge-windows failed: \(error.localizedDescription)")
            exit(1)
        }
    }

    private static func readPCM16Mono(path: String) throws -> [Float] {
        let file = try AVAudioFile(
            forReading: URL(fileURLWithPath: path), commonFormat: .pcmFormatFloat32, interleaved: false)
        guard file.fileFormat.channelCount == 1, file.fileFormat.sampleRate == 16_000 else {
            throw NSError(
                domain: "MergeWindows", code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Expected 16 kHz mono audio: \(path)"])
        }
        let frames = AVAudioFrameCount(file.length)
        guard let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: frames) else {
            return []
        }
        try file.read(into: buffer)
        guard let channel = buffer.floatChannelData?[0] else { return [] }
        return Array(UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength)))
    }

    private static func printUsage() {
        self.logger.info(
            """
            Usage: fluidaudio merge-windows <windows.json> [--audio file.wav] [--output merged.json]

            Merges timed window transcripts ({"windows": [{"start", "end", "words": [{"text", "start", "end",
            "space"}]}], "retries": [...]}) by word times and prints the text, or writes text, word times and the
            gaps with no words to --output.
            With --audio (16 kHz mono), also plans the windows and checks them against start_sample/end_sample.
            """
        )
    }
}
#endif
