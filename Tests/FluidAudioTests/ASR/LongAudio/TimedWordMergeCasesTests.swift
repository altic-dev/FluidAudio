import Foundation
import XCTest

@testable import FluidAudio

/// Runs every line of the shared `cases.jsonl` (spec: `Documentation/ASR/LongAudioMerge.md`, section 6).
@available(macOS 15, iOS 18, *)
final class TimedWordMergeCasesTests: XCTestCase {

    private struct Case: Decodable {
        struct Expected: Decodable {
            let text: String
            let words: [MergedWord]
        }

        let id: String
        let windows: [TimedWindow]
        let retries: [TimedWindow]?
        let expected: Expected
    }

    private func loadCases() throws -> [Case] {
        let url = try XCTUnwrap(Bundle.module.url(forResource: "cases", withExtension: "jsonl"))
        let decoder = JSONDecoder()
        return try String(contentsOf: url, encoding: .utf8)
            .split(separator: "\n", omittingEmptySubsequences: true)
            .map { try decoder.decode(Case.self, from: Data($0.utf8)) }
    }

    func testEverySharedCase() throws {
        let cases = try self.loadCases()
        XCTAssertGreaterThanOrEqual(cases.count, 50)

        for testCase in cases {
            let merged = TimedWordMerge.merge(testCase.windows, retries: testCase.retries ?? [])
            XCTAssertEqual(merged.text, testCase.expected.text, testCase.id)
            XCTAssertEqual(merged.words.count, testCase.expected.words.count, testCase.id)
            for (got, want) in zip(merged.words, testCase.expected.words) {
                XCTAssertEqual(got.text, want.text, testCase.id)
                XCTAssertEqual(got.start, want.start, accuracy: 1e-9, testCase.id)
                XCTAssertEqual(got.end, want.end, accuracy: 1e-9, testCase.id)
                XCTAssertEqual(got.window, want.window, testCase.id)
            }
        }
    }

    func testCasesCoverEveryEdgeTheSpecNames() throws {
        let ids = Set(try self.loadCases().map(\.id))
        let required = [
            "boundaries-disagree-slightly", "heard-twice-at-cut", "heard-once-restored", "edge-word-not-restored",
            "cjk-join-without-space", "korean-join-with-space", "mixed-script-joins", "lowercase-from-earlier-window",
            "capital-after-sentence-end", "empty-middle-window", "retry-fills-skipped-sentence", "clamp-and-skip-empty",
        ]
        for id in required {
            XCTAssertTrue(ids.contains(id), id)
        }
    }
}
