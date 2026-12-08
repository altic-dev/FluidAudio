import Foundation

/// Joins the transcripts of overlapping windows of long audio by word times, not by matching text.
///
/// Each pair of neighbouring windows gets one cut inside their overlap, placed where it splits the fewest words.
/// Every window keeps the words whose middle falls between its two cuts, so each word comes from the window where
/// it sits furthest from an edge. Around each cut, a word heard twice is kept once and a word only the other window
/// heard is put back. The rules are in `Documentation/ASR/LongAudioMerge.md`; `cases.jsonl` next to the tests checks
/// them.
@available(macOS 15, iOS 18, *)
public enum TimedWordMerge {

    public struct Options: Sendable, Equatable {
        /// The cut keeps at least this many seconds from both edges of the overlap.
        public var cutMargin: Double
        /// A word whose middle is closer than this to an edge it shares with another window is never put back.
        public var edgeMargin: Double
        /// Shorter words are widened to this length, around their middle, when comparing times.
        public var minimumWordSeconds: Double
        /// Stretches without words at least this long are reported by `gaps(in:windows:options:)`.
        public var minimumGapSeconds: Double

        public init(
            cutMargin: Double = 1.0, edgeMargin: Double = 0.5, minimumWordSeconds: Double = 0.02,
            minimumGapSeconds: Double = 2.0
        ) {
            self.cutMargin = cutMargin
            self.edgeMargin = edgeMargin
            self.minimumWordSeconds = minimumWordSeconds
            self.minimumGapSeconds = minimumGapSeconds
        }
    }

    /// A stretch of the merged transcript with no words, and the window whose stretch holds its middle.
    public struct Gap: Sendable, Equatable {
        public let start: Double
        public let end: Double
        public let window: Int

        public init(start: Double, end: Double, window: Int) {
            self.start = start
            self.end = end
            self.window = window
        }
    }

    struct Placed {
        let window: Int
        let index: Int
        let word: TimedWord

        var center: Double { (self.word.start + self.word.end) / 2 }
    }

    /// Merges window transcripts given in time order (each window starts after the previous one starts, and at most
    /// two windows cover any moment). `retries` are windows decoded again over gaps where speech was skipped
    /// (see `gaps(in:windows:options:)`); their words only fill stretches no other word covers.
    public static func merge(
        _ windows: [TimedWindow], retries: [TimedWindow] = [], options: Options = Options()
    ) -> MergedTranscript {
        let windows = windows.map(self.clamped)
        guard windows.isEmpty == false else { return MergedTranscript(text: "", words: []) }
        let retries = retries.map(self.clamped)

        var kept = self.keptWords(of: windows, options: options).flatMap { $0 }
        let recording = (start: windows[0].start, end: windows[windows.count - 1].end)
        for (offset, retry) in retries.enumerated() {
            for (index, word) in retry.words.enumerated() {
                let placed = Placed(window: windows.count + offset, index: index, word: word)
                let lower = retry.start <= recording.start ? -Double.infinity : retry.start + options.edgeMargin
                let upper = retry.end >= recording.end ? Double.infinity : retry.end - options.edgeMargin
                guard placed.center >= lower, placed.center <= upper else { continue }
                guard kept.allSatisfy({ self.conflict($0.word, word, options: options) == false }) else { continue }
                kept.append(placed)
            }
        }
        return TimedWordText.assemble(self.ordered(kept), windows: windows + retries, options: options)
    }

    /// Stretches of at least `minimumGapSeconds` with no merged word, from the first window's start to the last
    /// window's end. A runtime checks each one for skipped speech and decodes it again as a retry window.
    public static func gaps(
        in transcript: MergedTranscript, windows: [TimedWindow], options: Options = Options()
    ) -> [Gap] {
        guard let first = windows.first, let last = windows.last else { return [] }
        let cuts = zip(windows, windows.dropFirst()).map {
            self.cut(between: self.clamped($0), and: self.clamped($1), options: options)
        }
        var edges = [first.start]
        for word in transcript.words {
            edges.append(word.start)
            edges.append(word.end)
        }
        edges.append(last.end)

        return stride(from: 0, to: edges.count, by: 2).compactMap { position -> Gap? in
            let start = edges[position]
            let end = edges[position + 1]
            guard end - start >= options.minimumGapSeconds else { return nil }
            let middle = (start + end) / 2
            let owner = cuts.firstIndex { middle < $0 } ?? cuts.count
            return Gap(start: start, end: end, window: owner)
        }
    }

    static func keptWords(of windows: [TimedWindow], options: Options) -> [[Placed]] {
        let cuts = zip(windows, windows.dropFirst()).map { self.cut(between: $0, and: $1, options: options) }
        var kept = windows.indices.map { self.ownedWords(of: $0, in: windows, cuts: cuts) }
        for (seam, cut) in cuts.enumerated() {
            self.removeDuplicates(at: seam, in: windows, kept: &kept, options: options)
            self.restoreMissing(at: seam, cut: cut, in: windows, kept: &kept, options: options)
        }
        return kept
    }

    static func ordered(_ words: [Placed]) -> [Placed] {
        words.sorted { lhs, rhs in
            if lhs.center != rhs.center { return lhs.center < rhs.center }
            if lhs.window != rhs.window { return lhs.window < rhs.window }
            return lhs.index < rhs.index
        }
    }

    static func clamped(_ window: TimedWindow) -> TimedWindow {
        let words = window.words.compactMap { word -> TimedWord? in
            let text = word.text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard text.isEmpty == false else { return nil }
            let start = min(max(word.start, window.start), window.end)
            let end = min(max(word.end, start), window.end)
            return TimedWord(text: text, start: start, end: end, spaceBefore: word.spaceBefore)
        }
        return TimedWindow(start: window.start, end: window.end, words: words)
    }

    static func cut(between earlier: TimedWindow, and later: TimedWindow, options: Options) -> Double {
        let overlapStart = later.start
        let overlapEnd = earlier.end
        guard overlapEnd > overlapStart else { return (earlier.end + later.start) / 2 }

        let middle = (overlapStart + overlapEnd) / 2
        let zoneStart = overlapStart + options.cutMargin
        let zoneEnd = overlapEnd - options.cutMargin
        guard zoneStart < zoneEnd else { return middle }

        let words = earlier.words + later.words
        let edges = words.flatMap { [$0.start, $0.end] }.filter { $0 >= zoneStart && $0 <= zoneEnd }

        var best = middle
        var bestSplit = self.splitSeconds(at: middle, words: words)
        for candidate in edges {
            let split = self.splitSeconds(at: candidate, words: words)
            let closer = abs(candidate - middle) < abs(best - middle)
            let sameDistanceEarlier = abs(candidate - middle) == abs(best - middle) && candidate < best
            if split < bestSplit || (split == bestSplit && (closer || sameDistanceEarlier)) {
                best = candidate
                bestSplit = split
            }
        }
        return best
    }

    static func splitSeconds(at time: Double, words: [TimedWord]) -> Double {
        words.reduce(0) { total, word in total + max(0, min(time - word.start, word.end - time)) }
    }

    static func ownedWords(of window: Int, in windows: [TimedWindow], cuts: [Double]) -> [Placed] {
        let lower = window == 0 ? -Double.infinity : cuts[window - 1]
        let upper = window == windows.count - 1 ? Double.infinity : cuts[window]
        return windows[window].words.enumerated().compactMap { index, word in
            let placed = Placed(window: window, index: index, word: word)
            return placed.center >= lower && placed.center < upper ? placed : nil
        }
    }

    static func trust(of placed: Placed, in windows: [TimedWindow]) -> Double {
        var distance = Double.infinity
        if placed.window > 0 {
            distance = min(distance, placed.center - windows[placed.window].start)
        }
        if placed.window < windows.count - 1 {
            distance = min(distance, windows[placed.window].end - placed.center)
        }
        return distance
    }

    static func removeDuplicates(at seam: Int, in windows: [TimedWindow], kept: inout [[Placed]], options: Options) {
        while let last = kept[seam].last, let first = kept[seam + 1].first,
            self.conflict(last.word, first.word, options: options)
        {
            if self.trust(of: first, in: windows) > self.trust(of: last, in: windows) {
                kept[seam].removeLast()
            } else {
                kept[seam + 1].removeFirst()
            }
        }
    }

    static func restoreMissing(
        at seam: Int, cut: Double, in windows: [TimedWindow], kept: inout [[Placed]], options: Options
    ) {
        let keptIndices = [seam, seam + 1].map { window in Set(kept[window].map(\.index)) }
        let earlierLeftovers = windows[seam].words.enumerated().compactMap { index, word -> Placed? in
            let placed = Placed(window: seam, index: index, word: word)
            return keptIndices[0].contains(index) == false && placed.center >= cut ? placed : nil
        }
        let laterLeftovers = windows[seam + 1].words.enumerated().compactMap { index, word -> Placed? in
            let placed = Placed(window: seam + 1, index: index, word: word)
            return keptIndices[1].contains(index) == false && placed.center < cut ? placed : nil
        }
        let candidates = (earlierLeftovers + laterLeftovers)
            .map { (placed: $0, trust: self.trust(of: $0, in: windows)) }
            .filter { $0.trust >= options.edgeMargin }
            .sorted { lhs, rhs in
                if lhs.trust != rhs.trust { return lhs.trust > rhs.trust }
                if lhs.placed.window != rhs.placed.window { return lhs.placed.window < rhs.placed.window }
                return lhs.placed.index < rhs.placed.index
            }

        for candidate in candidates.map(\.placed) {
            let neighbours = kept[seam] + kept[seam + 1]
            guard neighbours.allSatisfy({ self.conflict($0.word, candidate.word, options: options) == false }) else {
                continue
            }
            let side = candidate.window
            let position = kept[side].firstIndex { $0.index > candidate.index } ?? kept[side].count
            kept[side].insert(candidate, at: position)
        }
    }

    static func conflict(_ lhs: TimedWord, _ rhs: TimedWord, options: Options) -> Bool {
        let left = self.widened(lhs, options: options)
        let right = self.widened(rhs, options: options)
        let shared = min(left.end, right.end) - max(left.start, right.start)
        let shorter = min(left.end - left.start, right.end - right.start)
        return shared > 0 && shared >= shorter / 2
    }

    static func widened(_ word: TimedWord, options: Options) -> (start: Double, end: Double) {
        guard word.end - word.start < options.minimumWordSeconds else { return (word.start, word.end) }
        let center = (word.start + word.end) / 2
        return (center - options.minimumWordSeconds / 2, center + options.minimumWordSeconds / 2)
    }
}
