import Foundation
import XCTest

@testable import FluidAudio

/// The Swift word-time aligner against PyTorch (`CohereAsrV2Processor.align_word_timestamps`) on real clips: FLEURS
/// zh and ja (byte pieces), en, de, el and ar, built by `Tools/cohere-v2-coreml/aligner_cases.py` from the nano
/// model's reference run. The cases hold each word's labels and the CTC log-probabilities of only those labels, so
/// no tokenizer or model is needed.
@available(macOS 15, iOS 18, *)
final class CohereV2WordTimerTests: XCTestCase {
    private struct Cases: Decodable {
        let cases: [Case]
    }

    private struct Case: Decodable {
        struct Word: Decodable {
            let pieces: [String]
            let text: String
            let labels: [Int]
        }

        struct ExpectedWord: Decodable {
            let text: String
            let start: Double
            let end: Double
            let space: Bool
        }

        struct Settings: Decodable {
            let subsamplingFactor: Int
            let hopSeconds: Double
            let windowFrames: Int
            let penalty: Double
            let minDurationFrames: Int

            private enum CodingKeys: String, CodingKey {
                case subsamplingFactor = "subsampling_factor"
                case hopSeconds = "hop_seconds"
                case windowFrames = "window_frames"
                case penalty
                case minDurationFrames = "min_duration_frames"
            }
        }

        let id: String
        let language: String
        let text: String
        let validMelFrames: Int
        let words: [Word]
        let classes: Int
        let logProbabilities: String
        let boundaryLogits: String
        let expectedBoundary: [[TimeEntry]]
        let expectedCtc: [[TimeEntry]]
        let expectedWords: [ExpectedWord]
        let settings: Settings

        private enum CodingKeys: String, CodingKey {
            case id, language, text, words, classes, settings
            case validMelFrames = "valid_mel_frames"
            case logProbabilities = "log_probabilities"
            case boundaryLogits = "boundary_logits"
            case expectedBoundary = "expected_boundary"
            case expectedCtc = "expected_ctc"
            case expectedWords = "expected_words"
        }
    }

    private enum TimeEntry: Decodable {
        case text(String)
        case time(Double)

        init(from decoder: Decoder) throws {
            let container = try decoder.singleValueContainer()
            if let value = try? container.decode(Double.self) {
                self = .time(value)
            } else {
                self = .text(try container.decode(String.self))
            }
        }
    }

    private func loadCases() throws -> [Case] {
        let url = try XCTUnwrap(Bundle.module.url(forResource: "aligner_cases", withExtension: "json"))
        return try JSONDecoder().decode(Cases.self, from: Data(contentsOf: url)).cases
    }

    private static func floats(_ base64: String) throws -> [Float] {
        let data = try XCTUnwrap(Data(base64Encoded: base64))
        return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }

    private static func expected(_ rows: [[TimeEntry]]) -> [(String, Double, Double)] {
        rows.compactMap { row in
            guard row.count == 3, case .text(let text) = row[0], case .time(let start) = row[1],
                case .time(let end) = row[2]
            else { return nil }
            return (text, start, end)
        }
    }

    private func run(_ testCase: Case, mode: CohereV2WordTimer.Mode) throws -> CohereV2WordTimer.Result {
        let classes = testCase.classes
        let settings = CohereV2WordTimer.Settings(
            classes: classes, blank: classes - 1, subsamplingFactor: testCase.settings.subsamplingFactor,
            hopSeconds: testCase.settings.hopSeconds, boundaryWindowFrames: testCase.settings.windowFrames,
            boundaryPenalty: testCase.settings.penalty,
            boundaryMinDurationFrames: testCase.settings.minDurationFrames)
        let words = testCase.words.map {
            CohereV2WordTimer.LabelledWord(pieces: $0.pieces, text: $0.text, labels: $0.labels)
        }
        return CohereV2WordTimer.time(
            words: words, missing: [],
            logProbabilities: CohereV2WordTimer.CTCColumns(
                classes: Array(0..<classes), logProbabilities: try Self.floats(testCase.logProbabilities)),
            boundaryLogits: try Self.floats(testCase.boundaryLogits), validMelFrames: testCase.validMelFrames,
            mode: mode, offset: 0, settings: settings)
    }

    func testBoundaryHeadTimesMatchPyTorch() throws {
        let cases = try self.loadCases()
        XCTAssertEqual(cases.count, 6)
        for testCase in cases {
            let result = try self.run(testCase, mode: .boundaryHead)
            XCTAssertNil(result.error, testCase.id)
            let expected = Self.expected(testCase.expectedBoundary)
            XCTAssertEqual(result.times.count, expected.count, testCase.id)
            for (got, want) in zip(result.times, expected) {
                XCTAssertEqual(got.text, want.0, testCase.id)
                XCTAssertEqual(got.start, want.1, accuracy: 1e-9, "\(testCase.id) \(want.0)")
                XCTAssertEqual(got.end, want.2, accuracy: 1e-9, "\(testCase.id) \(want.0)")
            }
        }
    }

    func testCtcTimesMatchPyTorch() throws {
        for testCase in try self.loadCases() {
            let result = try self.run(testCase, mode: .ctc)
            let expected = Self.expected(testCase.expectedCtc)
            XCTAssertEqual(result.times.count, expected.count, testCase.id)
            for (got, want) in zip(result.times, expected) {
                XCTAssertEqual(got.text, want.0, testCase.id)
                XCTAssertEqual(got.start, want.1, accuracy: 1e-9, "\(testCase.id) \(want.0)")
                XCTAssertEqual(got.end, want.2, accuracy: 1e-9, "\(testCase.id) \(want.0)")
            }
        }
    }

    func testMergeWordsJoinBytePiecesAndRebuildTheText() throws {
        for testCase in try self.loadCases() {
            let words = try self.run(testCase, mode: .boundaryHead).words
            XCTAssertEqual(words.count, testCase.expectedWords.count, testCase.id)
            for (got, want) in zip(words, testCase.expectedWords) {
                XCTAssertEqual(got.text, want.text, testCase.id)
                XCTAssertEqual(got.start, want.start, accuracy: 1e-9, testCase.id)
                XCTAssertEqual(got.end, want.end, accuracy: 1e-9, testCase.id)
                XCTAssertEqual(got.spaceBefore, want.space, testCase.id)
            }
            let rebuilt = words.enumerated().map {
                ($0.offset > 0 && $0.element.spaceBefore ? " " : "") + $0.element.text
            }
            .joined()
            XCTAssertEqual(rebuilt, testCase.text, testCase.id)
        }
    }

    func testBytePiecesFormWholeCharacters() {
        XCTAssertEqual(CohereV2Vocabulary.joinPieces(["▁東", "<0xE6>", "<0x9D>", "<0xB1>", "京"]), "東東京")
        XCTAssertEqual(CohereV2Vocabulary.joinPieces(["<0xE6>", "<0x9D>"]), "\u{FFFD}\u{FFFD}")
        XCTAssertEqual(CohereV2Vocabulary.joinPieces(["▁Hello", "▁world", "."]), "Hello world.")
        XCTAssertEqual(CohereV2WordTimer.utf8Missing(["<0xE6>"]), 2)
        XCTAssertEqual(CohereV2WordTimer.utf8Missing(["<0xE6>", "<0x9D>", "<0xB1>"]), 0)
    }

    func testCtcNormalizationMatchesTheProcessor() {
        let cases: [(String, String, String)] = [
            ("Straße, 3.5 Mio. €!", "de", "strasse 3.5 mio"),
            ("ΣΟΦΟΣ λόγος;", "el", "σοφοσ λόγοσ"),
            ("Ｈｅｌｌｏ  World…", "en", "hello world"),
            ("東京、2.5キロ。", "ja", "東京2.5キロ"),
            ("İstanbul's (RockTiv, 2002)", "en", "i̇stanbuls rocktiv 2002"),
            ("٣٫٥ كيلو", "ar", "٣.٥ كيلو"),
        ]
        for (text, language, expected) in cases {
            XCTAssertEqual(CohereV2TextNormalizer.ctcText(text, keepSpaces: true, language: language), expected, text)
        }
        let pieces: [(String, String)] = [
            ("▁Straße,", "▁strasse"), ("<0xE6>", "<0xE6>"), ("▁(", ""), ("ΣΟΦΟΣ", "σοφοσ"), ("2.5", "2.5"),
        ]
        for (piece, expected) in pieces {
            XCTAssertEqual(CohereV2TextNormalizer.ctcPiece(piece), expected, piece)
        }
    }

    /// Same draws as `torch.randn` after `manual_seed`; PyTorch's vector math can round the last bit differently.
    func testDitherNoiseMatchesTorchRandn() {
        let expected: [Int: ([Float], [Float])] = [
            16: (
                [-0.339642196893692, -0.7702327966690063, 1.7878248691558838, -0.6213029623031616],
                [0.07512757927179337, -0.7602769732475281, -1.1504848003387451]
            ),
            37: (
                [-0.09384752064943314, -0.49599066376686096, 0.9621384143829346, 0.39399170875549316],
                [0.8080454468727112, 2.526301622390747, 2.527747392654419]
            ),
            160_000: (
                [-0.30941399931907654, 0.7495893836021423, 1.1550102233886719, 0.7309852242469788],
                [-2.0969324111938477, 1.2653168439865112, -0.6998823285102844]
            ),
        ]
        for (count, values) in expected {
            let noise = TorchCpuRandom.randn(count: count, seed: UInt64(count))
            for (got, want) in zip(Array(noise.prefix(4)) + Array(noise.suffix(3)), values.0 + values.1) {
                XCTAssertEqual(got, want, accuracy: 2 * want.ulp, "\(count)")
            }
        }
    }
}
