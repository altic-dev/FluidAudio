import XCTest

@testable import FluidAudio

/// Long audio is decoded in overlapping windows and merged in text order. The merged order must survive: sorting by
/// timestamp afterwards scrambled words at window seams ("clicked the button" -> "click theed button"; upstream
/// FluidInference/FluidAudio#825, FluidVoice#1533).
final class ChunkSeamTokenOrderTests: XCTestCase {
    private typealias TokenWindow = AsrChunkTokenMerger.TokenWindow

    private func tok(_ id: Int, _ frame: Int, confidence: Float = 0.9, duration: Int = 1) -> TokenWindow {
        (token: id, timestamp: frame, confidence: confidence, duration: duration)
    }

    /// Two windows that overlap at about 12.6 s. The merge keeps the left window's copy of the matched tokens
    /// ("click", "ed", "button"), then appends the right window's suffix. The right window numbers its frames one
    /// lower, so its first suffix token ("several", frame 159) comes before the left window's last match ("button",
    /// frame 160) in time.
    func testSeamKeepsTextOrder() {
        let (the, click, ed, button, several) = (10, 11, 12, 13, 14)
        let left = [tok(the, 150), tok(click, 158), tok(ed, 159), tok(button, 160)]
        let right = [tok(click, 157), tok(ed, 158), tok(button, 159), tok(several, 159), tok(15, 161)]

        let merged = AsrChunkTokenMerger.merge([left, right], sampleRate: 16_000, overlapSeconds: 2.0)

        XCTAssertEqual(merged.map(\.token), [the, click, ed, button, several, 15])
        XCTAssertEqual(merged.map(\.timestamp), [150, 158, 159, 160, 160, 161])
        // The old post-merge sort moved the right window's token ahead of the left window's last match.
        let sorted = AsrChunkTokenMerger.mergePair(left, right, sampleRate: 16_000, overlapSeconds: 2.0)
            .sorted { $0.timestamp < $1.timestamp }
        XCTAssertEqual(sorted.map(\.token), [the, click, ed, several, button, 15])
    }

    func testMonotonicTimestampsClampWithoutReordering() {
        let merged = [tok(11, 160), tok(12, 159), tok(13, 161), tok(14, 158), tok(15, 170)]
        let result = AsrChunkTokenMerger.monotonicTimestamps(merged)
        XCTAssertEqual(result.map(\.token), [11, 12, 13, 14, 15])
        XCTAssertEqual(result.map(\.timestamp), [160, 160, 161, 161, 170])
    }

    func testSameFrameTokensKeepEmissionOrder() {
        let merged = [tok(100, 40), tok(101, 40), tok(102, 40), tok(103, 41)]
        let result = AsrChunkTokenMerger.monotonicTimestamps(merged)
        XCTAssertEqual(result.map(\.token), [100, 101, 102, 103])
        XCTAssertEqual(result.map(\.timestamp), [40, 40, 40, 41])
    }

    func testConfidenceAndDurationAreKept() {
        let merged = [tok(1, 30, confidence: 0.8, duration: 3), tok(2, 28, confidence: 0.6, duration: 2)]
        let result = AsrChunkTokenMerger.monotonicTimestamps(merged)
        XCTAssertEqual(result[1].timestamp, 30)
        XCTAssertEqual(result[1].confidence, 0.6)
        XCTAssertEqual(result[1].duration, 2)
    }

    func testEmptyAndSingleWindowAreUnchanged() {
        XCTAssertTrue(AsrChunkTokenMerger.merge([], sampleRate: 16_000, overlapSeconds: 2.0).isEmpty)
        let single = [tok(1, 3), tok(2, 3), tok(3, 7)]
        let result = AsrChunkTokenMerger.merge([single], sampleRate: 16_000, overlapSeconds: 2.0)
        XCTAssertEqual(result.map(\.token), [1, 2, 3])
        XCTAssertEqual(result.map(\.timestamp), [3, 3, 7])
    }
}
