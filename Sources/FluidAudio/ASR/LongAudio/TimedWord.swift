import Foundation

/// One word of a window transcript, with absolute times in seconds.
///
/// `text` is the word as written, including any punctuation that follows it. `spaceBefore` says whether the window's
/// transcript has a space before this word. The JSON keys match `Documentation/ASR/LongAudioMerge.md`
/// (`text`, `start`, `end`, `space`).
@available(macOS 15, iOS 18, *)
public struct TimedWord: Sendable, Equatable, Codable {
    public var text: String
    public var start: Double
    public var end: Double
    public var spaceBefore: Bool

    public init(text: String, start: Double, end: Double, spaceBefore: Bool) {
        self.text = text
        self.start = start
        self.end = end
        self.spaceBefore = spaceBefore
    }

    private enum CodingKeys: String, CodingKey {
        case text
        case start
        case end
        case spaceBefore = "space"
    }
}

/// The transcript of one window of long audio: its span in the recording and its words, in order.
@available(macOS 15, iOS 18, *)
public struct TimedWindow: Sendable, Equatable, Codable {
    public var start: Double
    public var end: Double
    public var words: [TimedWord]

    public init(start: Double, end: Double, words: [TimedWord]) {
        self.start = start
        self.end = end
        self.words = words
    }
}

/// A word of the merged transcript and the window it was taken from.
@available(macOS 15, iOS 18, *)
public struct MergedWord: Sendable, Equatable, Codable {
    public let text: String
    public let start: Double
    public let end: Double
    public let window: Int

    public init(text: String, start: Double, end: Double, window: Int) {
        self.text = text
        self.start = start
        self.end = end
        self.window = window
    }
}

/// The merged transcript of long audio: its text and its words with times.
@available(macOS 15, iOS 18, *)
public struct MergedTranscript: Sendable, Equatable, Codable {
    public let text: String
    public let words: [MergedWord]

    public init(text: String, words: [MergedWord]) {
        self.text = text
        self.words = words
    }
}
