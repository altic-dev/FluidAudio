import Foundation
@preconcurrency import Tokenizers

/// Text side of Cohere ASR v2: token ids to text (the tokenizer's decoder chain: `▁` to space, byte fallback, fuse,
/// one leading space stripped), text to pieces (the shipped `tokenizer.json` through swift-transformers), and the word
/// timestamp head's CTC vocabulary.
public struct CohereV2Vocabulary {
    public static let wordStart = "▁"
    public static let unknownPiece = "<unk>"

    let pieces: [String]
    let specialIDs: Set<Int>

    public static func load(from directory: URL, manifest: CohereV2Manifest) throws -> CohereV2Vocabulary {
        let tokenizerURL = directory.appendingPathComponent(manifest.tokenizer)
        guard FileManager.default.fileExists(atPath: tokenizerURL.path) else {
            throw CohereV2Error.missingFile(tokenizerURL.path)
        }
        let json = try JSONSerialization.jsonObject(with: Data(contentsOf: tokenizerURL)) as? [String: Any]
        guard let model = json?["model"] as? [String: Any], let vocab = model["vocab"] as? [String: Int] else {
            throw CohereV2Error.invalidManifest("\(manifest.tokenizer) has no model vocabulary")
        }
        var pieces = [String](repeating: "", count: manifest.decoder.vocabSize)
        for (piece, id) in vocab where id < pieces.count {
            pieces[id] = piece
        }
        var specialIDs = Set<Int>()
        for added in (json?["added_tokens"] as? [[String: Any]]) ?? [] {
            guard let id = added["id"] as? Int, let content = added["content"] as? String, id < pieces.count else {
                continue
            }
            pieces[id] = content
            if (added["special"] as? Bool) == true {
                specialIDs.insert(id)
            }
        }
        return CohereV2Vocabulary(pieces: pieces, specialIDs: specialIDs)
    }

    /// Text of generated tokens without special tokens, trimmed, as `processor.decode(..., skip_special_tokens=True)`.
    public func text(of tokens: [Int]) -> String {
        let kept = tokens.filter { !self.specialIDs.contains($0) && $0 >= 0 && $0 < self.pieces.count }
        return Self.joinPieces(kept.map { self.pieces[$0] }).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// The decoder chain of `tokenizer.json`: `▁` becomes a space, runs of byte pieces become UTF-8 text (one U+FFFD
    /// per byte when invalid), everything is joined and one leading space is removed.
    static func joinPieces(_ pieces: [String]) -> String {
        var out = ""
        var bytes: [UInt8] = []
        func flush() {
            guard !bytes.isEmpty else { return }
            if let decoded = String(bytes: bytes, encoding: .utf8), Array(decoded.utf8) == bytes {
                out += decoded
            } else {
                out += String(repeating: "\u{FFFD}", count: bytes.count)
            }
            bytes.removeAll()
        }
        for piece in pieces {
            if let byte = Self.byteValue(of: piece) {
                bytes.append(byte)
                continue
            }
            flush()
            out += piece.replacingOccurrences(of: Self.wordStart, with: " ")
        }
        flush()
        if out.hasPrefix(" ") {
            out.removeFirst()
        }
        return out
    }

    static func byteValue(of piece: String) -> UInt8? {
        guard piece.utf8.count == 6, piece.hasPrefix("<0x"), piece.hasSuffix(">") else { return nil }
        let hex = piece.dropFirst(3).prefix(2)
        return UInt8(hex, radix: 16)
    }
}

public struct CohereV2WordPieces {
    let ctcLabels: [String: Int]
    let tokenizer: any Tokenizers.Tokenizer

    public static func load(from directory: URL, manifest: CohereV2Manifest) async throws -> CohereV2WordPieces {
        let ctcURL = directory.appendingPathComponent(manifest.timing.ctcVocab)
        guard FileManager.default.fileExists(atPath: ctcURL.path) else {
            throw CohereV2Error.missingFile(ctcURL.path)
        }
        let ctcPieces = try JSONDecoder().decode([String].self, from: Data(contentsOf: ctcURL))
        guard ctcPieces.count == manifest.timing.blank else {
            throw CohereV2Error.invalidManifest(
                "CTC vocabulary has \(ctcPieces.count) pieces, the head has \(manifest.timing.blank) before the blank")
        }
        var ctcLabels: [String: Int] = [:]
        for (index, piece) in ctcPieces.enumerated() {
            ctcLabels[piece] = index
        }
        let tokenizer = try await AutoTokenizer.from(modelFolder: directory)
        return CohereV2WordPieces(ctcLabels: ctcLabels, tokenizer: tokenizer)
    }

    public func tokenize(_ text: String) -> [String] {
        self.tokenizer.tokenize(text: text)
    }

    func ctcLabel(of piece: String) -> Int? {
        self.ctcLabels[piece]
    }
}
