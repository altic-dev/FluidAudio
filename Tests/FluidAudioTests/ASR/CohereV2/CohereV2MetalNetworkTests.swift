@testable import CohereV2Metal
import Foundation
import XCTest

@testable import FluidAudio

/// The Metal export check: an export that differs from the manifest in any way the shared steps rely on must fail to
/// load (and the caller falls back to Core ML) instead of transcribing differently.
@available(macOS 15, iOS 18, *)
final class CohereV2MetalNetworkTests: XCTestCase {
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

    private func summary(
        eos: Int = 3, vocab: Int = 16384, prompt: [Int] = [13764, 7, 4, 5, 221, 62], heads: Bool = true,
        melPreemphasis: Double = 0.97, melLogGuard: Double = 5.960464477539063e-08, melNormEps: Double = 1e-05
    ) -> CohereMetalModelSummary {
        CohereMetalModelSummary(
            encoderLayers: 24, encoderDim: 768, decoderLayers: 4, decoderDim: 1024, decoderHeads: 8, decoderKVHeads: 4,
            decoderHeadDim: 128, vocabSize: vocab, eos: eos, prompts: ["en": ["verbatim": prompt]],
            timestampLayer: heads ? 8 : nil, boundaryLayer: heads ? 18 : nil, ctcClasses: heads ? 14965 : nil,
            blank: heads ? 14964 : nil,
            melPreemphasis: melPreemphasis, melLogGuard: melLogGuard, melNormEps: melNormEps)
    }

    func testQ8DecoderRowCountPreservesTheHeadAndOtherHardware() {
        for profile in GPUProfile.allCases {
            for layers in [4, 8] {
                for role in CohereMetalEngine.Role.allCases {
                    let rows = CohereMetalEngine.q8Rows(for: role, profile: profile, decoderLayers: layers)
                    switch (profile, layers, role) {
                    case (_, _, .head): XCTAssertEqual(rows, 4)
                    case (.apple10Wide, 8, _): XCTAssertEqual(rows, 1)
                    case (_, _, .gateUp): XCTAssertEqual(rows, 2)
                    default: XCTAssertEqual(rows, 4)
                    }
                }
            }
        }
    }

    func testMatchingExportLoads() throws {
        XCTAssertNoThrow(try CohereV2MetalNetwork.check(self.summary(), against: self.manifest(), timing: true))
    }

    func testDifferentEndTokenFails() throws {
        XCTAssertThrowsError(
            try CohereV2MetalNetwork.check(self.summary(eos: 2), against: self.manifest(), timing: true))
    }

    func testDifferentVocabularyFails() throws {
        XCTAssertThrowsError(
            try CohereV2MetalNetwork.check(self.summary(vocab: 16000), against: self.manifest(), timing: true))
    }

    func testDifferentPromptFails() throws {
        XCTAssertThrowsError(
            try CohereV2MetalNetwork.check(
                self.summary(prompt: [13764, 7, 4, 5, 222, 62]), against: self.manifest(), timing: true))
    }

    func testExportWithoutTimingHeadsFailsOnlyWhenTimingIsNeeded() throws {
        let manifest = try self.manifest()
        XCTAssertThrowsError(
            try CohereV2MetalNetwork.check(self.summary(heads: false), against: manifest, timing: true))
        XCTAssertNoThrow(try CohereV2MetalNetwork.check(self.summary(heads: false), against: manifest, timing: false))
    }

    func testFrontEndTheKernelsDoNotSupportFails() throws {
        XCTAssertNoThrow(try CohereV2MetalNetwork.checkHost(self.manifest()))
        let eightyMels = try JSONDecoder().decode(
            CohereV2Manifest.self,
            from: Data(self.manifestJSON.replacingOccurrences(of: #""mels": 128"#, with: #""mels": 80"#).utf8))
        XCTAssertThrowsError(try CohereV2MetalNetwork.checkHost(eightyMels))
    }

    func testDifferentMelParametersFail() throws {
        let manifest = try self.manifest()
        XCTAssertThrowsError(
            try CohereV2MetalNetwork.check(self.summary(melPreemphasis: 0.95), against: manifest, timing: true))
        XCTAssertThrowsError(
            try CohereV2MetalNetwork.check(self.summary(melLogGuard: 1e-6), against: manifest, timing: true))
        XCTAssertThrowsError(
            try CohereV2MetalNetwork.check(self.summary(melNormEps: 1e-4), against: manifest, timing: true))
    }
}
