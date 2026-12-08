import Foundation
import XCTest

@testable import FluidAudio

@available(macOS 15, iOS 18, *)
final class TimedWordMergeTests: XCTestCase {

    private func word(_ text: String, _ start: Double, _ end: Double, space: Bool = true) -> TimedWord {
        TimedWord(text: text, start: start, end: end, spaceBefore: space)
    }

    func testNoWindowsGiveEmptyTranscript() {
        XCTAssertEqual(TimedWordMerge.merge([]), MergedTranscript(text: "", words: []))
    }

    func testSingleWindowKeepsItsOwnSpacing() {
        let window = TimedWindow(
            start: 0, end: 5,
            words: [
                self.word("Hi,", 0.1, 0.3, space: false), self.word("you", 0.4, 0.6),
                self.word("!", 0.6, 0.7, space: false),
            ]
        )
        XCTAssertEqual(TimedWordMerge.merge([window]).text, "Hi, you!")
    }

    func testCutPrefersAPauseOverTheOverlapMiddle() {
        let earlier = TimedWindow(
            start: 0, end: 10, words: [self.word("left", 7.2, 8.2, space: false), self.word("right", 8.3, 9.4)])
        let later = TimedWindow(start: 7, end: 17, words: [self.word("right", 8.32, 9.4, space: false)])
        let cut = TimedWordMerge.cut(between: earlier, and: later, options: .init())
        XCTAssertEqual(cut, 8.3, accuracy: 1e-12)
    }

    func testCutIsOverlapMiddleWhenOverlapIsShorterThanTwoMargins() {
        let earlier = TimedWindow(start: 0, end: 10, words: [])
        let later = TimedWindow(start: 8.5, end: 18, words: [])
        XCTAssertEqual(TimedWordMerge.cut(between: earlier, and: later, options: .init()), 9.25, accuracy: 1e-12)
    }

    func testConflictNeedsHalfOfTheShorterWord() {
        let options = TimedWordMerge.Options()
        XCTAssertTrue(TimedWordMerge.conflict(self.word("a", 1.0, 1.4), self.word("a", 1.2, 1.6), options: options))
        XCTAssertFalse(TimedWordMerge.conflict(self.word("a", 1.0, 1.4), self.word("b", 1.35, 1.8), options: options))
        XCTAssertFalse(TimedWordMerge.conflict(self.word("a", 1.0, 1.4), self.word("b", 1.4, 1.8), options: options))
    }

    func testZeroLengthWordsAtTheSameMomentConflict() {
        let options = TimedWordMerge.Options()
        XCTAssertTrue(TimedWordMerge.conflict(self.word("a", 2.0, 2.0), self.word("a", 2.0, 2.0), options: options))
    }

    func testGapsReportTheWindowThatReturnedNothing() {
        let windows = [
            TimedWindow(
                start: 0, end: 10, words: [self.word("alpha", 1.0, 1.5, space: false), self.word("bravo", 8.0, 8.4)]),
            TimedWindow(start: 7, end: 17, words: []),
            TimedWindow(start: 14, end: 24, words: [self.word("delta", 15.2, 15.6, space: false)]),
        ]
        let merged = TimedWordMerge.merge(windows)
        let gaps = TimedWordMerge.gaps(in: merged, windows: windows)

        XCTAssertEqual(gaps.map(\.window), [0, 1, 2])
        XCTAssertEqual(gaps[1].start, 8.4, accuracy: 1e-12)
        XCTAssertEqual(gaps[1].end, 15.2, accuracy: 1e-12)
        XCTAssertEqual(gaps[2].start, 15.6, accuracy: 1e-12)
        XCTAssertEqual(gaps[2].end, 24, accuracy: 1e-12)
    }

    func testRetryWordsNeverReplaceKeptWords() {
        let window = TimedWindow(start: 0, end: 20, words: [self.word("one", 1.0, 1.4, space: false)])
        let retry = TimedWindow(start: 0, end: 20, words: [self.word("won", 1.05, 1.4, space: false)])
        let merged = TimedWordMerge.merge([window], retries: [retry])
        XCTAssertEqual(merged.text, "one")
        XCTAssertEqual(merged.words.map(\.window), [0])
    }

    func testSentenceEndSkipsClosingQuotes() {
        XCTAssertTrue(TimedWordText.endsSentence("said.\u{201D}"))
        XCTAssertTrue(TimedWordText.endsSentence("です。」"))
        XCTAssertFalse(TimedWordText.endsSentence("Mr"))
    }

    func testUnspacedScriptCoversKanaHanAndFullwidthPunctuation() {
        XCTAssertTrue(TimedWordText.isUnspacedScript("。"))
        XCTAssertTrue(TimedWordText.isUnspacedScript("カ"))
        XCTAssertTrue(TimedWordText.isUnspacedScript("漢"))
        XCTAssertTrue(TimedWordText.isUnspacedScript("！"))
        XCTAssertFalse(TimedWordText.isUnspacedScript("한"))
        XCTAssertFalse(TimedWordText.isUnspacedScript("a"))
    }
}
