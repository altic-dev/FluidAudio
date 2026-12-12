import CoreML
import Foundation
import XCTest

@testable import FluidAudio

@available(macOS 15, iOS 18, *)
final class CohereV2ManifestTests: XCTestCase {
    private let manifestJSON = """
        {"format": 1, "size": "nano", "precision": {"encoder": "fp32", "timing_heads": "fp32", "decoder": "fp32"},
         "files": {"encoder": {"file": "CohereEncoder.mlmodelc"}, "timing_heads": {"file": "CohereTimingHeads.mlmodelc"},
                   "cross_kv": {"file": "CohereCrossKV.mlmodelc"}, "decoder_step": {"file": "CohereDecoderStep.mlmodelc"}},
         "sample_rate": 16000, "window_seconds": 35,
         "mel": {"n_fft": 512, "win_length": 400, "hop_length": 160, "mels": 128, "preemphasis": 0.97,
                 "dither": 1e-05, "log_guard": 5.960464477539063e-08, "normalize_epsilon": 1e-05,
                 "filters": "mel_filters.bin"},
         "mel_frames": 3501, "encoder_frames": 438, "subsampling_factor": 8,
         "decoder": {"layers": 4, "heads": 8, "kv_heads": 4, "head_dim": 128, "cache_length": 352, "vocab_size": 16384},
         "tokens": {"eos": 3, "pad": 2, "bos": 4,
                    "prompt_template": [13764, 7, 4, 5, "<|{transcript_mode}|>", "<|{language}|>"],
                    "languages": {"en": 62, "ja": 113, "auto": 21}, "transcript_modes": {"verbatim": 221, "clean": 222}},
         "timing": {"timestamp_layer": 8, "boundary_layer": 18, "ctc_classes": 14965, "blank": 14964,
                    "ctc_vocab": "ctc_vocab.json", "boundary_window_frames": 48, "boundary_penalty": 0.05,
                    "boundary_min_duration_frames": 6},
         "tokenizer": "tokenizer.json"}
        """

    private func manifest() throws -> CohereV2Manifest {
        try JSONDecoder().decode(CohereV2Manifest.self, from: Data(self.manifestJSON.utf8))
    }

    func testPromptFillsModeAndLanguageSlots() throws {
        let manifest = try self.manifest()
        XCTAssertEqual(try manifest.promptTokens(language: "ja", mode: .verbatim), [13764, 7, 4, 5, 221, 113])
        XCTAssertEqual(try manifest.promptTokens(language: "auto", mode: .clean), [13764, 7, 4, 5, 222, 21])
    }

    func testUnknownLanguageIsAnError() throws {
        XCTAssertThrowsError(try self.manifest().promptTokens(language: "xx", mode: .verbatim)) { error in
            XCTAssertEqual(error as? CohereV2Error, .unsupportedLanguage("xx", supported: ["auto", "en", "ja"]))
        }
    }

    func testWindowSamplesComeFromTheManifest() throws {
        XCTAssertEqual(try self.manifest().windowSamples, 560_000)
    }

    /// The phone build: the encoder in pieces, two window lengths and compute units per piece.
    private func phoneManifest() throws -> CohereV2Manifest {
        let phone = self.manifestJSON
            .replacingOccurrences(
                of: #""encoder": {"file": "CohereEncoder.mlmodelc"},"#,
                with: #""encoder_pieces": [{"file": "CohereEncoder1.mlmodelc", "blocks": [0, 12]}, "#
                    + #"{"file": "CohereEncoder2.mlmodelc", "blocks": [12, 24]}],"#
            )
            .replacingOccurrences(
                of: #""tokenizer": "tokenizer.json"}"#,
                with: #""tokenizer": "tokenizer.json", "#
                    + #""windows": [{"seconds": 35, "mel_frames": 3501, "encoder_frames": 438}, "#
                    + #"{"seconds": 15, "mel_frames": 1501, "encoder_frames": 188}], "#
                    + #""compute_units": {"encoder": "ane", "timing_heads": "cpu"}}"#)
        return try JSONDecoder().decode(CohereV2Manifest.self, from: Data(phone.utf8))
    }

    func testOneWindowWhenTheManifestListsNone() throws {
        let manifest = try self.manifest()
        XCTAssertEqual(manifest.windowShapes, [.init(seconds: 35, melFrames: 3501, encoderFrames: 438)])
        XCTAssertEqual(manifest.files.encoderFiles, ["CohereEncoder.mlmodelc"])
        XCTAssertEqual(manifest.window(forMelFrames: 3502), nil)
    }

    func testShortestWindowThatHoldsTheFeatures() throws {
        let manifest = try self.phoneManifest()
        XCTAssertEqual(manifest.windowShapes.map(\.seconds), [15, 35])
        XCTAssertEqual(manifest.window(forMelFrames: 301)?.melFrames, 1501)
        XCTAssertEqual(manifest.window(forMelFrames: 1501)?.melFrames, 1501)
        XCTAssertEqual(manifest.window(forMelFrames: 1502)?.melFrames, 3501)
    }

    func testEncoderPiecesRunInManifestOrder() throws {
        XCTAssertEqual(
            try self.phoneManifest().files.encoderFiles, ["CohereEncoder1.mlmodelc", "CohereEncoder2.mlmodelc"])
    }

    func testComputeUnitsComeFromTheManifestWithGPUForTheRest() throws {
        let units = try CohereV2ComputeUnits.defaults(for: self.phoneManifest())
        XCTAssertEqual(units.encoder, .cpuAndNeuralEngine)
        XCTAssertEqual(units.timingHeads, .cpuOnly)
        XCTAssertEqual(units.decoder, .cpuAndGPU)
        XCTAssertEqual(try CohereV2ComputeUnits.defaults(for: self.manifest()).encoder, .cpuAndGPU)
    }

    func testPaddingKeepsRowsAndZeroesTheRest() throws {
        let source = try MLMultiArray(shape: [2, 1, 3], dataType: .float16)
        for index in 0..<6 {
            source[index] = NSNumber(value: Float(index + 1))
        }
        let target = try MLMultiArray(shape: [2, 2, 4], dataType: .float16)
        for index in 0..<16 {
            target[index] = 9
        }
        try CohereV2CoreMLNetwork.copyPadded(source, into: target)
        let values = (0..<16).map { target[$0].floatValue }
        XCTAssertEqual(values, [1, 2, 3, 0, 0, 0, 0, 0, 4, 5, 6, 0, 0, 0, 0, 0])
    }
}
