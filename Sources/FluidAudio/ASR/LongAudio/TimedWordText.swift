import Foundation

/// Builds the merged text: spaces and capital letters where words from different windows meet.
@available(macOS 15, iOS 18, *)
enum TimedWordText {

    static func assemble(
        _ ordered: [TimedWordMerge.Placed], windows: [TimedWindow], options: TimedWordMerge.Options
    ) -> MergedTranscript {
        var text = ""
        var words: [MergedWord] = []
        words.reserveCapacity(ordered.count)

        for (position, placed) in ordered.enumerated() {
            var wordText = placed.word.text
            if position > 0 {
                let previous = ordered[position - 1]
                let previousText = words[position - 1].text
                if previous.window == placed.window && previous.index == placed.index - 1 {
                    text += placed.word.spaceBefore ? " " : ""
                } else {
                    wordText = self.joinedCase(
                        of: placed, after: previous, previousText: previousText, windows: windows, options: options)
                    text += self.needsSpace(between: previousText, and: wordText) ? " " : ""
                }
            }
            text += wordText
            words.append(
                MergedWord(text: wordText, start: placed.word.start, end: placed.word.end, window: placed.window))
        }
        return MergedTranscript(text: text, words: words)
    }

    static func joinedCase(
        of placed: TimedWordMerge.Placed, after previous: TimedWordMerge.Placed, previousText: String,
        windows: [TimedWindow], options: TimedWordMerge.Options
    ) -> String {
        let folded = self.folded(placed.word.text)
        let copies = windows[previous.window].words.filter { candidate in
            TimedWordMerge.conflict(candidate, placed.word, options: options) && self.folded(candidate.text) == folded
        }
        let copy = copies.min { lhs, rhs in
            abs((lhs.start + lhs.end) / 2 - placed.center) < abs((rhs.start + rhs.end) / 2 - placed.center)
        }
        if let copy {
            guard let copyLetter = self.firstLetter(of: copy.text) else { return placed.word.text }
            let letter = String(copyLetter)
            if letter == letter.uppercased() && letter != letter.lowercased() {
                return self.withFirstLetter(of: placed.word.text, uppercased: true)
            }
            if letter == letter.lowercased() && letter != letter.uppercased() {
                return self.withFirstLetter(of: placed.word.text, uppercased: false)
            }
            return placed.word.text
        }
        if self.endsSentence(previousText) {
            return self.withFirstLetter(of: placed.word.text, uppercased: true)
        }
        return placed.word.text
    }

    static func needsSpace(between previous: String, and next: String) -> Bool {
        guard let last = previous.unicodeScalars.last, let first = next.unicodeScalars.first else { return false }
        return self.isUnspacedScript(last) == false && self.isUnspacedScript(first) == false
    }

    static func isUnspacedScript(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar.value {
        case 0x3000...0x303F, 0x3040...0x30FF, 0x31F0...0x31FF, 0x3400...0x4DBF, 0x4E00...0x9FFF,
            0xF900...0xFAFF, 0xFF00...0xFFEF, 0x20000...0x2FA1F:
            return true
        default:
            return false
        }
    }

    static let sentenceEnds: Set<Unicode.Scalar> = [
        ".", "!", "?", "\u{2026}", "\u{3002}", "\u{FF01}", "\u{FF1F}", "\u{FF0E}", "\u{061F}",
    ]

    static func endsSentence(_ text: String) -> Bool {
        let closing = text.unicodeScalars.reversed().drop { scalar in
            switch scalar.properties.generalCategory {
            case .closePunctuation, .finalPunctuation: return true
            default: return scalar == "\"" || scalar == "'"
            }
        }
        guard let last = closing.first else { return false }
        return self.sentenceEnds.contains(last)
    }

    static func folded(_ text: String) -> String {
        let scalars = text.lowercased().unicodeScalars.filter { scalar in
            switch scalar.properties.generalCategory {
            case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter,
                .nonspacingMark, .spacingMark, .enclosingMark, .decimalNumber, .letterNumber, .otherNumber:
                return true
            default:
                return false
            }
        }
        return String(String.UnicodeScalarView(scalars))
    }

    static func isLetter(_ character: Character) -> Bool {
        switch character.unicodeScalars.first?.properties.generalCategory {
        case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter:
            return true
        default:
            return false
        }
    }

    static func firstLetter(of text: String) -> Character? {
        text.first(where: self.isLetter)
    }

    static func withFirstLetter(of text: String, uppercased: Bool) -> String {
        guard let index = text.firstIndex(where: self.isLetter) else { return text }
        let letter = text[index]
        let changed = uppercased ? letter.uppercased() : letter.lowercased()
        return String(text[..<index]) + changed + String(text[text.index(after: index)...])
    }
}
