import Foundation
import XCTest

@testable import CohereV2Metal

final class CohereV2AlignmentTests: XCTestCase {
    private struct Index: Decodable {
        struct Config: Decodable {
            let align: AlignmentHeads.Config
            let encoder: Model.Config.Encoder
        }
        let config: Config
        let tensors: [String: Model.Entry]
    }

    func testCompactEncoderRequiresAllBlockScales() throws {
        guard let path = ProcessInfo.processInfo.environment["COHERE_2B_METAL"] else {
            throw XCTSkip("Set COHERE_2B_METAL to the compact export directory")
        }
        struct Export: Decodable {
            let config: Model.Config
            let tensors: [String: Model.Entry]
        }
        let folder = URL(fileURLWithPath: path)
        let index = try JSONDecoder().decode(
            Export.self, from: Data(contentsOf: folder.appendingPathComponent("index.json")))
        let size = try XCTUnwrap(
            folder.appendingPathComponent("weights.bin").resourceValues(forKeys: [.fileSizeKey]).fileSize)
        let key = "enc.0.ff1.gu.w.blocks"
        var entries = index.tensors
        let blocks = try XCTUnwrap(entries[key])
        try Model.check(config: index.config, entries: entries, fileLength: size)
        entries["enc.100.extra"] = entries["enc.0.ff1.gu.w"]
        XCTAssertThrowsError(try Model.check(config: index.config, entries: entries, fileLength: size))
        entries.removeValue(forKey: "enc.100.extra")
        entries[key] = Model.Entry(offset: blocks.offset, shape: [7680, 79], dtype: "u8")
        XCTAssertThrowsError(try Model.check(config: index.config, entries: entries, fileLength: size))
        entries.removeValue(forKey: key)
        XCTAssertThrowsError(try Model.check(config: index.config, entries: entries, fileLength: size))
    }

    /// Exercise real exports without bundling any weights with the tests.
    func testTimingProjectionsMatchTheirOwnEncoder() throws {
        for (key, width, boundary) in [("COHERE_NANO_METAL", 768, 18), ("COHERE_2B_METAL", 1280, 24)] {
            guard let path = ProcessInfo.processInfo.environment[key] else {
                throw XCTSkip("Set COHERE_NANO_METAL and COHERE_2B_METAL to local export directories")
            }
            let url = URL(fileURLWithPath: path).appendingPathComponent("index.json")
            let index = try JSONDecoder().decode(Index.self, from: Data(contentsOf: url))
            let config = index.config.align
            XCTAssertEqual(index.config.encoder.dim, width)
            XCTAssertEqual(config.boundary_layer, boundary)
            XCTAssertEqual(config.ctc_layer, 8)
            try AlignmentHeads.checkTensors(index.tensors, encoderWidth: width, config: config)
            for key in ["align.ctc.w", "align.proj.enc.w"] {
                var entries = index.tensors
                let original = try XCTUnwrap(entries[key])
                let wrongWidth = width == 1280 ? 768 : 1280
                entries[key] = Model.Entry(
                    offset: original.offset, shape: [original.shape[0], wrongWidth], dtype: original.dtype)
                XCTAssertThrowsError(try AlignmentHeads.checkTensors(entries, encoderWidth: width, config: config))
                entries[key] = Model.Entry(offset: original.offset, shape: original.shape, dtype: "i8")
                XCTAssertThrowsError(try AlignmentHeads.checkTensors(entries, encoderWidth: width, config: config))
                entries.removeValue(forKey: key)
                XCTAssertThrowsError(try AlignmentHeads.checkTensors(entries, encoderWidth: width, config: config))
            }
        }
    }
}
