import Accelerate
import Foundation

/// Word times for one Cohere ASR v2 window, as `CohereAsrV2Processor.align_word_timestamps` computes them: each word
/// is mapped to the word timestamp (CTC) head's labels, the labels are force-aligned on the head's 80 ms frames, then
/// the word boundary head moves every start and end to its 10 ms frames with a dynamic program.
///
/// The result is the merge's words (`Documentation/ASR/LongAudioMerge.md` section 2): timed units with the untimed
/// text after them (punctuation), byte pieces joined into whole characters.
@available(macOS 15, iOS 18, *)
public struct CohereV2WordTimer {
    public enum Mode: String, Sendable {
        /// Word boundary head times (10 ms), the default.
        case boundaryHead
        /// The CTC head's own times (80 ms).
        case ctc
    }

    /// One word of the transcript, its CTC labels (none for punctuation only) and its tokenizer pieces.
    struct LabelledWord: Equatable {
        let pieces: [String]
        let text: String
        let labels: [Int]
    }

    /// Timed result of a window: `times` has one entry per labelled word, `words` are the merge's words.
    public struct Result {
        public let times: [(text: String, start: Double, end: Double)]
        public let words: [TimedWord]
        public let error: String?
    }

    /// The model numbers the alignment needs.
    struct Settings {
        let classes: Int
        let blank: Int
        let subsamplingFactor: Int
        let hopSeconds: Double
        let boundaryWindowFrames: Int
        let boundaryPenalty: Double
        let boundaryMinDurationFrames: Int
    }

    static let noSpaceLanguages: Set<String> = ["ja", "zh"]

    let pieces: CohereV2WordPieces
    let settings: Settings

    public init(pieces: CohereV2WordPieces, manifest: CohereV2Manifest) {
        self.pieces = pieces
        self.settings = Settings(
            classes: manifest.timing.ctcClasses, blank: manifest.timing.blank,
            subsamplingFactor: manifest.subsamplingFactor,
            hopSeconds: Double(manifest.mel.hopLength) / Double(manifest.sampleRate),
            boundaryWindowFrames: manifest.timing.boundaryWindowFrames,
            boundaryPenalty: manifest.timing.boundaryPenalty,
            boundaryMinDurationFrames: manifest.timing.boundaryMinDurationFrames)
    }

    /// The CTC head's float32 log-softmax (as PyTorch computes it, over every class) kept only for `classes`, the
    /// classes an alignment can visit: the transcript's labels and blank. Row-major `[frames, classes.count]`.
    struct CTCColumns {
        let classes: [Int]
        private(set) var logProbabilities: [Float] = []
        private var scratch: [Float] = []

        init(classes: [Int], frames: Int) {
            self.classes = classes
            self.logProbabilities.reserveCapacity(frames * classes.count)
        }

        init(classes: [Int], logProbabilities: [Float]) {
            self.classes = classes
            self.logProbabilities = logProbabilities
        }

        mutating func append(row: UnsafeBufferPointer<Float>) {
            var maximum: Float = 0
            vDSP_maxv(row.baseAddress!, 1, &maximum, vDSP_Length(row.count))
            // Use one row of workspace, never a second frames × vocabulary matrix.
            if scratch.count != row.count { scratch = Array(repeating: 0, count: row.count) }
            var shift = -maximum
            var count = Int32(row.count)
            scratch.withUnsafeMutableBufferPointer { buffer in
                guard let base = buffer.baseAddress, let input = row.baseAddress else { return }
                vDSP_vsadd(input, 1, &shift, base, 1, vDSP_Length(row.count))
                vvexpf(base, base, &count)
            }
            var sum: Float = 0
            for value in scratch { sum += value }
            let logSum = logf(sum)
            for column in self.classes {
                self.logProbabilities.append(row[column] - maximum - logSum)
            }
        }

        func column(of label: Int) -> Int {
            self.classes.firstIndex(of: label)!
        }
    }

    /// - Parameters:
    ///   - ctcColumns: the CTC head's columns for the classes it is given, at least `ceil(validMelFrames / 8)` rows.
    ///   - boundaryLogits: row-major `[melFrames, 2]` raw start and end logits, at least `validMelFrames` rows.
    ///   - offset: seconds added to every time (the window's start in the recording).
    func time(
        text: String, language: String, ctcColumns: (_ classes: [Int]) throws -> CTCColumns, boundaryLogits: [Float],
        validMelFrames: Int, mode: Mode = .boundaryHead, offset: Double = 0
    ) rethrows -> Result {
        let words = self.labelledWords(text: text, language: language)
        let classes = Set(words.words.flatMap(\.labels)).union([self.settings.blank]).sorted()
        return Self.time(
            words: words.words, missing: words.missing, logProbabilities: try ctcColumns(classes),
            boundaryLogits: boundaryLogits, validMelFrames: validMelFrames, mode: mode, offset: offset,
            settings: self.settings)
    }

    /// The alignment from labelled words and the CTC head's log-probabilities.
    static func time(
        words: [LabelledWord], missing: [String], logProbabilities: CTCColumns, boundaryLogits: [Float],
        validMelFrames: Int, mode: Mode, offset: Double, settings: Settings
    ) -> Result {
        var error = missing.isEmpty ? nil : "Pieces outside the CTC vocabulary: \(missing)."
        let labels = words.flatMap(\.labels)
        let frames = (validMelFrames + settings.subsamplingFactor - 1) / settings.subsamplingFactor
        let repeats = zip(labels, labels.dropFirst()).filter { $0 == $1 }.count
        if error == nil && frames < max(1, labels.count + repeats) {
            error = "\(frames) frames are too few for \(labels.count) CTC labels with \(repeats) adjacent repeats."
        }
        guard error == nil, !labels.isEmpty else {
            return Result(times: [], words: [], error: error)
        }
        let path = Self.forcedAlign(
            logProbabilities: logProbabilities.logProbabilities, frames: frames,
            classes: logProbabilities.classes.count, targets: labels.map(logProbabilities.column(of:)),
            blank: logProbabilities.column(of: settings.blank))
        let spans = Self.mergeTokens(path, blank: logProbabilities.column(of: settings.blank))
        var spanIndex = 0
        var wordSpans: [(text: String, start: Int, end: Int)] = []
        for word in words where !word.labels.isEmpty {
            let first = spans[spanIndex]
            let last = spans[spanIndex + word.labels.count - 1]
            spanIndex += word.labels.count
            wordSpans.append((word.text, first.start, last.end))
        }
        var times: [(text: String, start: Double, end: Double)]
        let frameSeconds = Double(settings.subsamplingFactor) * settings.hopSeconds
        let duration = Double(validMelFrames) * settings.hopSeconds
        let ctcTimes = wordSpans.map { span in
            (
                text: span.text, start: Double(span.start) * frameSeconds,
                end: min(Double(span.end) * frameSeconds, duration)
            )
        }
        switch mode {
        case .ctc:
            times = ctcTimes
        case .boundaryHead:
            let anchors = wordSpans.map {
                (Double($0.start * settings.subsamplingFactor), Double($0.end * settings.subsamplingFactor))
            }
            let scores = Self.boundaryScores(boundaryLogits, rows: validMelFrames)
            if let placed = Self.placeWordBoundaries(
                startScores: scores.start, endScores: scores.end, anchors: anchors,
                window: Double(settings.boundaryWindowFrames), penalty: settings.boundaryPenalty,
                minDuration: settings.boundaryMinDurationFrames)
            {
                times = zip(wordSpans, placed).map { span, frames in
                    (
                        text: span.text, start: Double(frames.0) * settings.hopSeconds,
                        end: Double(frames.1) * settings.hopSeconds
                    )
                }
            } else {
                error =
                    "Infeasible word boundary placement: \(wordSpans.count) words in \(validMelFrames) spectrogram "
                    + "frames; CTC times used."
                times = ctcTimes
            }
        }
        times = times.map { (text: $0.text, start: Self.centiseconds($0.start), end: Self.centiseconds($0.end)) }
        let merged = Self.mergeWords(words: words, times: times, offset: offset)
        return Result(times: times, words: merged, error: error)
    }

    static func centiseconds(_ value: Double) -> Double {
        (value * 100).rounded() / 100
    }

    // MARK: - Labels

    func labelledWords(text: String, language: String) -> (words: [LabelledWord], missing: [String]) {
        let groups = Self.groupWordPieces(self.pieces.tokenize(text), language: language)
        var words: [LabelledWord] = []
        var missing: [String] = []
        for pieces in groups {
            let word = CohereV2Vocabulary.joinPieces(pieces)
            let normalized = CohereV2TextNormalizer.ctcText(word, keepSpaces: true, language: language)
            var labels: [Int] = []
            for piece in normalized.isEmpty ? [] : self.pieces.tokenize(normalized) {
                let ctcPiece =
                    piece == CohereV2Vocabulary.unknownPiece
                    ? CohereV2Vocabulary.unknownPiece : CohereV2TextNormalizer.ctcPiece(piece)
                if let label = self.pieces.ctcLabel(of: ctcPiece) {
                    labels.append(label)
                } else if !ctcPiece.isEmpty {
                    missing.append(ctcPiece)
                }
            }
            words.append(LabelledWord(pieces: pieces, text: word, labels: labels))
        }
        return (words, missing)
    }

    static func groupWordPieces(_ pieces: [String], language: String) -> [[String]] {
        if Self.noSpaceLanguages.contains(language) {
            return pieces.map { [$0] }
        }
        var groups: [[String]] = []
        for piece in pieces {
            if !groups.isEmpty && !piece.hasPrefix(CohereV2Vocabulary.wordStart) {
                groups[groups.count - 1].append(piece)
            } else {
                groups.append([piece])
            }
        }
        return groups
    }

    // MARK: - CTC alignment

    /// Viterbi CTC alignment (`torchaudio.functional.forced_align`, same tie-breaking): the label of every frame.
    static func forcedAlign(
        logProbabilities: [Float], frames: Int, classes: Int, targets: [Int], blank: Int
    ) -> [Int] {
        let states = 2 * targets.count + 1
        let negativeInfinity = -Float.infinity
        func label(_ state: Int) -> Int { state % 2 == 0 ? blank : targets[state / 2] }
        var previous = [Float](repeating: negativeInfinity, count: states)
        var current = [Float](repeating: negativeInfinity, count: states)
        var back = [Int8](repeating: -1, count: frames * states)
        for state in 0..<min(2, states) {
            previous[state] = logProbabilities[label(state)]
        }
        for t in 1..<max(frames, 1) {
            let row = t * classes
            for state in 0..<states {
                let stay = previous[state]
                let step = state >= 1 ? previous[state - 1] : negativeInfinity
                var skip = negativeInfinity
                if state % 2 == 1 && state != 1 && targets[state / 2] != targets[state / 2 - 1] {
                    skip = previous[state - 2]
                }
                let best: Float
                let pointer: Int8
                if skip > step && skip > stay {
                    best = skip
                    pointer = 2
                } else if step > stay && step > skip {
                    best = step
                    pointer = 1
                } else {
                    best = stay
                    pointer = 0
                }
                current[state] = best + logProbabilities[row + label(state)]
                back[t * states + state] = pointer
            }
            swap(&previous, &current)
        }
        var state = states > 1 && previous[states - 1] <= previous[states - 2] ? states - 2 : states - 1
        var path = [Int](repeating: blank, count: frames)
        for t in stride(from: frames - 1, through: 0, by: -1) {
            path[t] = label(state)
            if t > 0 {
                state -= Int(back[t * states + state])
            }
        }
        return path
    }

    /// `torchaudio.functional.merge_tokens`: one span `[start, end)` per run of a non-blank label.
    static func mergeTokens(_ path: [Int], blank: Int) -> [(label: Int, start: Int, end: Int)] {
        var spans: [(label: Int, start: Int, end: Int)] = []
        var start = 0
        for t in 1...path.count {
            if t == path.count || path[t] != path[start] {
                if path[start] != blank {
                    spans.append((path[start], start, t))
                }
                start = t
            }
        }
        return spans
    }

    // MARK: - Word boundary head

    /// Log-sigmoid of the start and end logits in float32, widened to double, plus one position past the last frame
    /// repeating its scores (where the last word can end).
    static func boundaryScores(_ logits: [Float], rows: Int) -> (start: [Double], end: [Double]) {
        func logSigmoid(_ x: Float) -> Double {
            Double(min(x, 0) - log1pf(expf(-abs(x))))
        }
        var start = (0..<rows).map { logSigmoid(logits[2 * $0]) }
        var end = (0..<rows).map { logSigmoid(logits[2 * $0 + 1]) }
        start.append(start[rows - 1])
        end.append(end[rows - 1])
        return (start, end)
    }

    /// `_place_word_boundaries`: places `start_1 < end_1 <= start_2 < end_2 <= ...`, each word at least
    /// `minDuration` frames, each boundary within `window` frames of its anchor, maximizing the boundary scores minus
    /// `penalty` per frame moved. Same tie-breaking as the reference (latest running maximum, first final maximum).
    static func placeWordBoundaries(
        startScores: [Double], endScores: [Double], anchors: [(Double, Double)], window: Double, penalty: Double,
        minDuration: Int
    ) -> [(Int, Int)]? {
        guard !anchors.isEmpty else { return [] }
        let positionsCount = startScores.count
        let unreachable = -1e18
        var previousStart = 0
        var previousValues: [Double] = []
        var previousBest: [Double] = []
        var previousBestIndex: [Int] = []
        var backpointers: [(start: Int, index: [Int])?] = []
        for boundary in 0..<(2 * anchors.count) {
            let anchor = boundary % 2 == 0 ? anchors[boundary / 2].0 : anchors[boundary / 2].1
            let low = Int(max(0, (anchor - window).rounded(.down)))
            let high = Int(min(Double(positionsCount - 1), (anchor + window).rounded(.up)))
            guard low <= high else { return nil }
            let source = boundary % 2 == 0 ? startScores : endScores
            var values = [Double](repeating: 0, count: high - low + 1)
            for (i, position) in (low...high).enumerated() {
                values[i] = source[position] - penalty * abs(Double(position) - anchor)
            }
            if boundary == 0 {
                backpointers.append(nil)
            } else {
                let gap = boundary % 2 == 1 ? minDuration : 0
                var index = [Int](repeating: 0, count: values.count)
                for (i, position) in (low...high).enumerated() {
                    let latest = min(position - gap, previousStart + previousValues.count - 1) - previousStart
                    let best = latest >= 0 ? previousBest[latest] : unreachable
                    values[i] = best > unreachable / 2 ? values[i] + best : unreachable
                    index[i] = latest >= 0 ? previousBestIndex[latest] : 0
                }
                backpointers.append((previousStart, index))
            }
            guard let maximum = values.max(), maximum >= unreachable / 2 else { return nil }
            previousStart = low
            previousValues = values
            previousBest = values
            previousBestIndex = [Int](repeating: 0, count: values.count)
            var running = -Double.infinity
            var runningIndex = 0
            for i in 0..<values.count {
                running = max(running, values[i])
                previousBest[i] = running
                runningIndex = max(runningIndex, values[i] >= running ? i : 0)
                previousBestIndex[i] = runningIndex
            }
        }
        var argmax = 0
        for i in 1..<previousValues.count where previousValues[i] > previousValues[argmax] {
            argmax = i
        }
        var position = previousStart + argmax
        var path = [position]
        var windowStart = previousStart
        for boundary in stride(from: 2 * anchors.count - 1, to: 0, by: -1) {
            guard let pointer = backpointers[boundary] else { break }
            position = pointer.start + pointer.index[position - windowStart]
            windowStart = pointer.start
            path.append(position)
        }
        path.reverse()
        return (0..<anchors.count).map { (path[2 * $0], path[2 * $0 + 1]) }
    }

    // MARK: - Merge words

    /// Continuation bytes still missing at the end of a run of byte pieces.
    static func utf8Missing(_ pieces: [String]) -> Int {
        var need = 0
        for piece in pieces {
            guard let byte = CohereV2Vocabulary.byteValue(of: piece) else {
                need = 0
                continue
            }
            if need > 0 && (0x80..<0xC0).contains(byte) {
                need -= 1
            } else if byte >= 0xF0 {
                need = 3
            } else if byte >= 0xE0 {
                need = 2
            } else if byte >= 0xC0 {
                need = 1
            } else {
                need = 0
            }
        }
        return need
    }

    /// Timed units (byte pieces joined until whole characters) with the untimed text after them attached.
    static func mergeWords(
        words: [LabelledWord], times: [(text: String, start: Double, end: Double)], offset: Double
    ) -> [TimedWord] {
        guard !times.isEmpty else { return [] }
        var timed = times.makeIterator()
        var units: [(pieces: [String], span: (Double, Double)?)] = []
        for word in words {
            var span: (Double, Double)?
            if !word.labels.isEmpty, let next = timed.next() {
                span = (next.start, next.end)
            }
            if let last = units.last, Self.utf8Missing(last.pieces) > 0 {
                var unit = units.removeLast()
                unit.pieces += word.pieces
                if let span {
                    if let existing = unit.span {
                        unit.span = (min(existing.0, span.0), max(existing.1, span.1))
                    } else {
                        unit.span = span
                    }
                }
                units.append(unit)
            } else {
                units.append((word.pieces, span))
            }
        }
        var out: [TimedWord] = []
        var pending: [(text: String, space: Bool)] = []
        for (k, unit) in units.enumerated() {
            let surface = CohereV2Vocabulary.joinPieces(unit.pieces).trimmingCharacters(in: .whitespacesAndNewlines)
            let space = unit.pieces[0].hasPrefix(CohereV2Vocabulary.wordStart) && k > 0
            guard !surface.isEmpty else { continue }
            if let span = unit.span {
                var word = TimedWord(
                    text: surface, start: Self.centiseconds(span.0 + offset), end: Self.centiseconds(span.1 + offset),
                    spaceBefore: space)
                for item in pending.reversed() {
                    word.text = item.text + (word.spaceBefore ? " " : "") + word.text
                    word.spaceBefore = item.space
                }
                pending = []
                out.append(word)
            } else if !out.isEmpty {
                out[out.count - 1].text += (space ? " " : "") + surface
            } else {
                pending.append((surface, space))
            }
        }
        return out
    }
}
