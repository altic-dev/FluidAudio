import Foundation
import XCTest

@testable import FluidAudio

@available(macOS 15, iOS 18, *)
final class LongAudioWindowPlannerTests: XCTestCase {

    func testEmptyAudioHasNoWindows() {
        XCTAssertEqual(LongAudioWindowPlanner.plan(samples: []), [])
    }

    func testAudioUpToOneWindowIsOneWindow() {
        let samples = [Float](repeating: 0.2, count: 35 * 16_000)
        XCTAssertEqual(LongAudioWindowPlanner.plan(samples: samples), [.init(startSample: 0, endSample: samples.count)])
    }

    func testEdgesMoveToTheQuietestFrameNearThem() {
        var samples = [Float](repeating: 0.5, count: 50 * 16_000)
        let quietEnd = 34 * 16_000
        let quietStart = 30 * 16_000 + 800
        for index in quietEnd..<(quietEnd + 1_600) { samples[index] = 0.01 }
        for index in quietStart..<(quietStart + 1_600) { samples[index] = 0.01 }

        let windows = LongAudioWindowPlanner.plan(samples: samples)

        XCTAssertEqual(windows.count, 2)
        XCTAssertEqual(windows[0], .init(startSample: 0, endSample: quietEnd + 800))
        XCTAssertEqual(windows[1], .init(startSample: quietStart + 800, endSample: samples.count))
    }

    func testOverlapStaysBetweenThreeAndFiveSeconds() {
        let samples = (0..<(200 * 16_000)).map { Float(($0 * 7_919) % 1_000) / 1_000 - 0.5 }
        let windows = LongAudioWindowPlanner.plan(samples: samples)

        XCTAssertEqual(windows.first?.startSample, 0)
        XCTAssertEqual(windows.last?.endSample, samples.count)
        for (earlier, later) in zip(windows, windows.dropFirst()) {
            let overlap = earlier.endSample - later.startSample
            XCTAssertGreaterThanOrEqual(overlap, 3 * 16_000 - 800)
            XCTAssertLessThanOrEqual(overlap, 5 * 16_000)
            XCTAssertLessThanOrEqual(earlier.endSample - earlier.startSample, 35 * 16_000)
        }
    }

    func testWindowsClosedWhileAudioArrivesMatchThePlanOfTheWholeRecording() {
        let samples = (0..<(130 * 16_000)).map { Float(($0 * 7_919) % 1_000) / 1_000 - 0.5 }
        var closed: [LongAudioWindowPlanner.Window] = []
        var start = 0
        var received = 0
        while received < samples.count {
            received = min(samples.count, received + 8_000)
            let prefix = Array(samples[0..<received])
            while let next = LongAudioWindowPlanner.closedWindow(in: prefix, from: start) {
                closed.append(next.window)
                start = next.nextStart
            }
        }
        closed.append(.init(startSample: start, endSample: samples.count))
        XCTAssertEqual(closed, LongAudioWindowPlanner.plan(samples: samples))
        XCTAssertGreaterThan(closed.count, 3)
    }

    func testEqualFramesGoToTheEarliest() {
        let samples = [Float](repeating: 0, count: 10_000)
        XCTAssertEqual(LongAudioWindowPlanner.quietestPoint(in: samples, from: 1_000, to: 9_000, frame: 1_600), 1_800)
    }

    func testRangeShorterThanAFrameUsesItsMiddle() {
        let samples = [Float](repeating: 0.3, count: 1_000)
        XCTAssertEqual(LongAudioWindowPlanner.quietestPoint(in: samples, from: 100, to: 900, frame: 1_600), 500)
    }

    func testDecoderCacheNeverBelow256() {
        XCTAssertEqual(
            LongAudioWindowPlanner.decoderCacheLength(windowSeconds: 35, peakTokensPerSecond: 2, promptTokens: 6), 256)
        XCTAssertEqual(
            LongAudioWindowPlanner.decoderCacheLength(windowSeconds: 35, peakTokensPerSecond: 6.5, promptTokens: 6), 348
        )
    }
}
