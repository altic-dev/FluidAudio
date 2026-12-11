import CoreML
import Foundation
import XCTest

@testable import FluidAudio

/// A "no speech" answer (the decoder start token first) is checked only when the decoder is not near-certain of it,
/// and replaced only by a long transcript the decoder is sure of, which never starts with the start token.
@available(macOS 15, iOS 18, *)
final class CohereV2NoSpeechCheckTests: XCTestCase {
    private let probeOptions = CohereV2DecodeOptions(
        speechOnly: true, maxTokens: CohereV2NoSpeechCheck.tokens, scored: true)
    private let probeTokens = Array(100..<(100 + CohereV2NoSpeechCheck.tokens))

    /// The plain decode's "no speech" answer, with `probability` for the start token and 0.9 for the end token.
    private func noSpeech(_ probability: Float) -> CohereV2Decoded {
        CohereV2Decoded(tokens: [13764], capped: false, steps: 2, ended: true, logProbs: [log(probability), log(0.9)])
    }

    private func decoded(_ tokens: [Int], ended: Bool, logProbs: [Float], steps: Int = 3) -> CohereV2Decoded {
        CohereV2Decoded(tokens: tokens, capped: false, steps: steps, ended: ended, logProbs: logProbs)
    }

    func testNearCertainAnswerIsKeptUnchecked() throws {
        var calls = 0
        let result = try CohereV2NoSpeechCheck.check(self.noSpeech(0.9995), draft: []) { _, _ in
            calls += 1
            return self.decoded(self.probeTokens, ended: false, logProbs: Array(repeating: 0, count: 16))
        }
        XCTAssertEqual(calls, 0)
        XCTAssertEqual(result.tokens, [13764])
        XCTAssertEqual(result.steps, 2)
    }

    func testLongSureProbeIsDecodedToTheEnd() throws {
        // vi_vn_0071 on Metal: p(no speech) 0.59, then 16 forced tokens with a mean log-probability of -0.004.
        var calls: [([Int], CohereV2DecodeOptions)] = []
        let result = try CohereV2NoSpeechCheck.check(self.noSpeech(0.59), draft: [9]) { draft, options in
            calls.append((draft, options))
            if calls.count == 1 {
                return self.decoded(self.probeTokens, ended: false, logProbs: Array(repeating: -0.01, count: 16))
            }
            return self.decoded(self.probeTokens + [200, 201], ended: true, logProbs: [], steps: 4)
        }
        XCTAssertEqual(result.tokens, self.probeTokens + [200, 201])
        XCTAssertTrue(result.ended)
        XCTAssertEqual(result.steps, 2 + 3 + 4)
        XCTAssertEqual(calls.count, 2)
        XCTAssertEqual(calls[0].0, [9])
        XCTAssertEqual(calls[0].1, self.probeOptions)
        XCTAssertEqual(calls[1].0, self.probeTokens)
        XCTAssertEqual(calls[1].1, CohereV2DecodeOptions(speechOnly: true, scored: true))
    }

    func testShortStockPhraseKeepsTheAnswer() throws {
        // A gap of steady room noise on Metal: p(no speech) 0.70, forced "Yeah." with a mean of -0.008.
        let result = try CohereV2NoSpeechCheck.check(self.noSpeech(0.70), draft: []) { _, _ in
            self.decoded([1678, 13785], ended: true, logProbs: [-0.008, -0.010, -0.006])
        }
        XCTAssertEqual(result.tokens, [13764])
        XCTAssertEqual(result.steps, 5)
    }

    func testUnsureProbeKeepsTheAnswer() throws {
        // Lyrics written over a quiet stretch: 16 tokens with a mean of -0.24.
        let result = try CohereV2NoSpeechCheck.check(self.noSpeech(0.43), draft: []) { _, _ in
            self.decoded(self.probeTokens, ended: false, logProbs: Array(repeating: -0.24, count: 16))
        }
        XCTAssertEqual(result.tokens, [13764])
    }

    func testThresholdsAreInclusive() throws {
        let edge = CohereV2NoSpeechCheck.minMeanLogProb
        let sure = [edge * 16] + Array(repeating: 0, count: 15)
        let kept = try CohereV2NoSpeechCheck.check(
            self.noSpeech(CohereV2NoSpeechCheck.maxNoSpeechProbability), draft: []
        ) { _, options in
            options.maxTokens == nil
                ? self.decoded(self.probeTokens, ended: true, logProbs: [])
                : self.decoded(self.probeTokens, ended: false, logProbs: sure)
        }
        XCTAssertEqual(kept.tokens, self.probeTokens)
        let dropped = try CohereV2NoSpeechCheck.check(self.noSpeech(0.5), draft: []) { _, _ in
            self.decoded(self.probeTokens, ended: false, logProbs: [edge * 16 - 0.1] + Array(repeating: 0, count: 15))
        }
        XCTAssertEqual(dropped.tokens, [13764])
    }

    func testUnscoredAnswerIsKeptUnchecked() throws {
        let unscored = CohereV2Decoded(tokens: [13764], capped: false, steps: 2, ended: true, logProbs: [])
        let result = try CohereV2NoSpeechCheck.check(unscored, draft: []) { _, _ in
            XCTFail("an unscored answer is never checked")
            return self.decoded(self.probeTokens, ended: false, logProbs: Array(repeating: 0, count: 16))
        }
        XCTAssertEqual(result.tokens, [13764])
    }

    // MARK: - Core ML token picks

    private func logits(_ rows: [[Float]]) throws -> MLMultiArray {
        let array = try MLMultiArray(
            shape: [1, NSNumber(value: rows.count), NSNumber(value: rows[0].count)], dataType: .float32)
        for (r, row) in rows.enumerated() {
            for (i, value) in row.enumerated() {
                array[[0, NSNumber(value: r), NSNumber(value: i)]] = NSNumber(value: value)
            }
        }
        return array
    }

    private func logSoftmax(_ row: [Float], at index: Int) -> Float {
        let top = row.max()!
        return row[index] - top - log(row.map { exp($0 - top) }.reduce(0, +))
    }

    func testPickScoresTheChosenToken() throws {
        let row: [Float] = [0.5, 3, 1, -2]
        let picks = try CohereV2CoreMLNetwork.pickRows(self.logits([row]), rows: 1, count: 4, scored: true)
        XCTAssertEqual(picks[0].token, 1)
        XCTAssertEqual(picks[0].logProb, self.logSoftmax(row, at: 1), accuracy: 1e-5)
    }

    func testBannedTokenIsSkippedAndLeavesTheDistribution() throws {
        let rows: [[Float]] = [[0.5, 3, 1, -2], [0.5, 3, 1, -2]]
        let picks = try CohereV2CoreMLNetwork.pickRows(
            self.logits(rows), rows: 2, count: 4, banned: (row: 1, token: 1), scored: true)
        XCTAssertEqual(picks[0].token, 1, "only the banned row changes")
        XCTAssertEqual(picks[1].token, 2)
        XCTAssertEqual(picks[1].logProb, self.logSoftmax([0.5, 1, -2], at: 1), accuracy: 1e-5)
    }

    func testRowsBeforeScoredFromAreNotScored() throws {
        let rows: [[Float]] = [[0, 1], [1, 0]]
        let picks = try CohereV2CoreMLNetwork.pickRows(
            self.logits(rows), rows: 2, count: 2, scored: true, scoredFrom: 1)
        XCTAssertEqual(picks.map(\.token), [1, 0])
        XCTAssertEqual(picks[0].logProb, 0)
        XCTAssertEqual(picks[1].logProb, self.logSoftmax([1, 0], at: 0), accuracy: 1e-5)
    }

    func testUnscoredPicksMatchPlainArgmax() throws {
        let rows: [[Float]] = [[0, 2, 2, 1], [5, -1, 0, 5]]
        let picks = try CohereV2CoreMLNetwork.pickRows(self.logits(rows), rows: 2, count: 4)
        XCTAssertEqual(picks.map(\.token), [1, 0], "ties go to the lowest index, as before")
        XCTAssertEqual(picks.map(\.logProb), [0, 0])
    }

    func testBannedTokenOutsideTheVocabularyThrows() throws {
        XCTAssertThrowsError(
            try CohereV2CoreMLNetwork.pickRows(self.logits([[0, 1]]), rows: 1, count: 2, banned: (row: 0, token: 2)))
    }
}
