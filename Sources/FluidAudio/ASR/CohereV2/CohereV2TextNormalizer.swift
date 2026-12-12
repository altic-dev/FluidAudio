import Foundation

/// Text normalization of the word timestamp head's CTC vocabulary (`_normalize_ctc_text` and `_normalize_ctc_piece` in
/// the Transformers processor): NFKC, case folding, no control characters, punctuation or symbols except a decimal
/// point between digits, single spaces (none in Chinese and Japanese).
@available(macOS 15, iOS 18, *)
enum CohereV2TextNormalizer {
    static func ctcText(_ text: String, keepSpaces: Bool, language: String?) -> String {
        let keepSpaces = keepSpaces && !CohereV2WordTimer.noSpaceLanguages.contains(language ?? "")
        let scalars = Array(text.precomposedStringWithCompatibilityMapping.unicodeScalars)
        var out = String.UnicodeScalarView()
        var lastWasSpace = false
        for (index, scalar) in scalars.enumerated() {
            if Self.isPythonSpace(scalar) {
                if keepSpaces && !out.isEmpty && !lastWasSpace {
                    out.append(" ")
                    lastWasSpace = true
                }
                continue
            }
            lastWasSpace = false
            switch Self.majorCategory(scalar) {
            case "C":
                continue
            case "P", "S":
                let betweenDigits =
                    index > 0 && index < scalars.count - 1 && Self.isPythonDigit(scalars[index - 1])
                    && Self.isPythonDigit(scalars[index + 1])
                if (scalar == "." || scalar == "\u{066B}") && (betweenDigits || !keepSpaces) {
                    out.append(".")
                }
                continue
            default:
                out.append(contentsOf: Self.caseFolded(scalar).unicodeScalars)
            }
        }
        let normalized = String(out).trimmingCharacters(in: .whitespacesAndNewlines)
        return keepSpaces ? normalized : normalized.replacingOccurrences(of: " ", with: "")
    }

    static func ctcPiece(_ piece: String) -> String {
        if CohereV2Vocabulary.byteValue(of: piece) != nil {
            return piece
        }
        let prefix = piece.hasPrefix(CohereV2Vocabulary.wordStart) ? CohereV2Vocabulary.wordStart : ""
        let body = self.ctcText(String(piece.dropFirst(prefix.isEmpty ? 0 : 1)), keepSpaces: false, language: nil)
        return body.isEmpty ? "" : prefix + body
    }

    static func majorCategory(_ scalar: Unicode.Scalar) -> Character {
        switch scalar.properties.generalCategory {
        case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter: return "L"
        case .nonspacingMark, .spacingMark, .enclosingMark: return "M"
        case .decimalNumber, .letterNumber, .otherNumber: return "N"
        case .connectorPunctuation, .dashPunctuation, .openPunctuation, .closePunctuation, .initialPunctuation,
            .finalPunctuation, .otherPunctuation:
            return "P"
        case .mathSymbol, .currencySymbol, .modifierSymbol, .otherSymbol: return "S"
        case .spaceSeparator, .lineSeparator, .paragraphSeparator: return "Z"
        case .control, .format, .surrogate, .privateUse, .unassigned: return "C"
        @unknown default: return "C"
        }
    }

    /// Python's `str.isspace`: bidirectional class WS, B or S, or category Zs.
    static func isPythonSpace(_ scalar: Unicode.Scalar) -> Bool {
        if scalar.properties.generalCategory == .spaceSeparator {
            return true
        }
        switch scalar.value {
        case 0x09...0x0D, 0x1C...0x1F, 0x85, 0x2028, 0x2029: return true
        default: return false
        }
    }

    /// Python's `str.isdigit`: numeric type decimal or digit.
    static func isPythonDigit(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar.properties.numericType {
        case .decimal, .digit: return true
        default: return false
        }
    }

    /// Python's `str.casefold` for one code point (full case folding).
    static func caseFolded(_ scalar: Unicode.Scalar) -> String {
        String(Character(scalar)).folding(options: [.caseInsensitive], locale: nil)
    }
}
