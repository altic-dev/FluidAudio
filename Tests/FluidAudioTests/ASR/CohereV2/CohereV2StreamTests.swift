import Foundation
import XCTest

@testable import FluidAudio

@available(macOS 15, iOS 18, *)
final class CohereV2StreamTests: XCTestCase {
    func testWordTimingColumnsKeepLogSoftmaxAcrossRows() {
        var columns = CohereV2WordTimer.CTCColumns(classes: [0, 2], frames: 3)
        var expected: [Float] = []
        for row: [Float] in [[3, -41, 3, 2], [10, 9, -1, 0], [0, 0, 0, 0]] {
            let maximum = row.max() ?? 0
            let sum = row.reduce(Float.zero) { $0 + expf($1 - maximum) }
            expected += [0, 2].map { row[$0] - maximum - logf(sum) }
            row.withUnsafeBufferPointer { columns.append(row: $0) }
        }
        XCTAssertEqual(columns.logProbabilities.count, expected.count)
        for (a, b) in zip(columns.logProbabilities, expected) {
            XCTAssertEqual(a, b, accuracy: 0.000001)
        }
    }

    #if canImport(CohereV2Metal)
    @MainActor
    func testPreviewReuseNeedsTheSameAudioAndCurrentGPUWindow() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let folder = env["COHERE_2B_METAL"], let file = env["COHERE_STREAM_WAV"],
            CohereV2Engine.metalIsSupported
        else {
            throw XCTSkip("Set COHERE_2B_METAL and COHERE_STREAM_WAV to a model and English speech clip on Metal")
        }
        let audio = try AudioConverter().resampleAudioFile(URL(fileURLWithPath: file))
        guard audio.count >= 96_000 else { throw XCTSkip("The speech clip needs at least six seconds") }
        let prefix = Array(audio.prefix(80_000))
        let manager = CohereV2AsrManager()
        try await manager.loadModels(from: URL(fileURLWithPath: folder), engine: .metal, timing: true)
        let reference = try await manager.transcribe(audioSamples: prefix, language: "en")
        XCTAssertFalse(reference.text.isEmpty)
        try await manager.startStream(language: "en", partialIntervalSeconds: 1)
        let partial = try await manager.appendStream(prefix)
        XCTAssertEqual(partial?.text, reference.windows.first?.text)
        let finished = try await manager.finishStream()
        XCTAssertEqual(finished.text, reference.text)
        XCTAssertEqual(finished.windows.map(\.wordTimes), reference.windows.map(\.wordTimes))
        XCTAssertEqual(finished.windows.map(\.tokens), reference.windows.map(\.tokens))

        // A short final append must bypass the cached result even without another scheduled preview.
        try await manager.startStream(language: "en", partialIntervalSeconds: 1)
        _ = try await manager.appendStream(prefix)
        let tail = Array(audio[80_000..<87_360])
        let skipped = try await manager.appendStream(tail)
        XCTAssertNil(skipped)
        let extended = try await manager.finishStream()
        let fresh = try await manager.transcribe(audioSamples: prefix + tail, language: "en")
        XCTAssertEqual(extended.windows.last?.endSample, 87_360)
        XCTAssertEqual(extended.text, fresh.text)
        XCTAssertEqual(extended.windows.map(\.wordTimes), fresh.windows.map(\.wordTimes))

        // A file transcription between preview and Stop replaces the GPU timing inputs.
        try await manager.startStream(language: "en", partialIntervalSeconds: 1)
        _ = try await manager.appendStream(prefix)
        _ = try await manager.transcribeWindow(samples: Array(audio.suffix(32_000)), language: "en")
        let recovered = try await manager.finishStream()
        XCTAssertEqual(recovered.windows.map(\.wordTimes), reference.windows.map(\.wordTimes))
        XCTAssertEqual(recovered.text, reference.text)

        try await manager.startStream(language: "en", partialIntervalSeconds: 1)
        _ = try await manager.appendStream(prefix)
        await manager.cancelStream()
        do {
            _ = try await manager.finishStream()
            XCTFail("A cancelled preview was reused")
        } catch CohereV2Error.predictionFailed {
            // No active recording.
        }
        try await manager.startStream(language: "en", partialIntervalSeconds: 1)
        for chunk in stride(from: 0, to: prefix.count, by: 1_600) {
            _ = try await manager.appendStream(Array(prefix[chunk..<(chunk + 1_600)]))
        }
        let restarted = try await manager.finishStream()
        XCTAssertEqual(restarted.text, reference.text)
        XCTAssertEqual(restarted.windows.map(\.wordTimes), reference.windows.map(\.wordTimes))
    }

    @MainActor
    func testMetalDraftVerificationParityAndSpeed() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let folder = env["COHERE_2B_METAL"], let file = env["COHERE_STREAM_WAV"],
            CohereV2Engine.metalIsSupported
        else {
            throw XCTSkip("Set COHERE_2B_METAL and COHERE_STREAM_WAV to a model and English speech clip on Metal")
        }
        let audio = try AudioConverter().resampleAudioFile(URL(fileURLWithPath: file))
        guard audio.count >= 96_000 else { throw XCTSkip("The speech clip needs at least six seconds") }
        let manager = CohereV2AsrManager()
        try await manager.loadModels(from: URL(fileURLWithPath: folder), engine: .metal, timing: true)

        // Warmup
        let baseline = try await manager.transcribeWindow(
            samples: audio, language: "en", draft: [], timed: false)
        XCTAssertGreaterThan(baseline.tokens.count, 10)

        // 1. Exact full draft -> must match baseline tokens & text 100%
        let exact = try await manager.transcribeWindow(
            samples: audio, language: "en", draft: baseline.tokens, timed: false)
        XCTAssertEqual(exact.tokens, baseline.tokens, "Exact draft diverged from plain greedy")
        XCTAssertEqual(exact.text, baseline.text)

        // 2. Prefix draft (simulating key-up with 1.5s new tail audio)
        let prefixAudio = Array(audio.prefix(max(32_000, audio.count - 24_000)))
        let prefixPreview = try await manager.transcribeWindow(
            samples: prefixAudio, language: "en", draft: [], timed: false)
        let prefixDrafted = try await manager.transcribeWindow(
            samples: audio, language: "en", draft: prefixPreview.tokens, timed: false)
        XCTAssertEqual(prefixDrafted.tokens, baseline.tokens, "Prefix draft diverged from plain greedy")
        XCTAssertEqual(prefixDrafted.text, baseline.text)

        // 3. Single-token substitution inside draft
        var substituted = baseline.tokens
        substituted[substituted.count / 2] = (substituted[substituted.count / 2] + 7) % 1000
        let subResult = try await manager.transcribeWindow(
            samples: audio, language: "en", draft: substituted, timed: false)
        XCTAssertEqual(subResult.tokens, baseline.tokens, "Substituted draft diverged from plain greedy")

        // 4. Inserted token (shifted draft)
        var shifted = baseline.tokens
        shifted.insert(42, at: 3)
        let shiftResult = try await manager.transcribeWindow(
            samples: audio, language: "en", draft: shifted, timed: false)
        XCTAssertEqual(shiftResult.tokens, baseline.tokens, "Shifted draft diverged from plain greedy")

        // 5. Completely wrong draft (falls back to tail cleanly)
        let garbage = [Int](repeating: 17, count: 24)
        let garbageResult = try await manager.transcribeWindow(
            samples: audio, language: "en", draft: garbage, timed: false)
        XCTAssertEqual(garbageResult.tokens, baseline.tokens, "Garbage draft diverged from plain greedy")

        // 5b. Silence / no-speech check with draft (exercises `firstBanned` and EOS inside verify)
        let silence = [Float](repeating: 0, count: 32_000)
        let silentPlain = try await manager.transcribeWindow(
            samples: silence, language: "en", draft: [], timed: false)
        let silentDrafted = try await manager.transcribeWindow(
            samples: silence, language: "en", draft: baseline.tokens, timed: false)
        XCTAssertEqual(silentDrafted.tokens, silentPlain.tokens, "Silence + draft diverged from plain greedy")
        XCTAssertEqual(silentDrafted.text, silentPlain.text)

        // 6. finishStream(timed: false) skips word timing while matching text & tokens 100%
        try await manager.startStream(language: "en", partialIntervalSeconds: 2)
        _ = try await manager.appendStream(prefixAudio)
        let tail = Array(audio[prefixAudio.count...])
        _ = try await manager.appendStream(tail)
        let untimedStart = Date()
        let untimed = try await manager.finishStream(timed: false)
        let untimedMs = Date().timeIntervalSince(untimedStart) * 1000
        XCTAssertEqual(untimed.text, baseline.text)
        XCTAssertEqual(untimed.windows.first?.tokens, baseline.tokens)
        XCTAssertTrue(untimed.words.isEmpty, "finishStream(timed: false) should skip word timings")

        try await manager.startStream(language: "en", partialIntervalSeconds: 2)
        _ = try await manager.appendStream(prefixAudio)
        _ = try await manager.appendStream(tail)
        let timedStart = Date()
        let timed = try await manager.finishStream(timed: true)
        let timedMs = Date().timeIntervalSince(timedStart) * 1000
        XCTAssertEqual(timed.text, baseline.text)
        XCTAssertFalse(timed.words.isEmpty, "finishStream(timed: true) should produce word timings")

        // 7. Timing comparison (3 runs median)
        var plainDecodeMs: [Double] = []
        var draftDecodeMs: [Double] = []
        for _ in 0..<3 {
            let p = try await manager.transcribeWindow(samples: audio, language: "en", draft: [], timed: false)
            let d = try await manager.transcribeWindow(
                samples: audio, language: "en", draft: prefixPreview.tokens, timed: false)
            XCTAssertEqual(d.tokens, p.tokens)
            plainDecodeMs.append(p.timings.decoder * 1000)
            draftDecodeMs.append(d.timings.decoder * 1000)
        }
        plainDecodeMs.sort()
        draftDecodeMs.sort()
        let t = untimed.windows.first?.timings
        let tt = timed.windows.first?.timings
        let exactBench = try await manager.transcribeWindow(
            samples: audio, language: "en", draft: baseline.tokens, timed: false)
        let exactDecMs = exactBench.timings.decoder * 1000
        let firstDiff = zip(prefixPreview.tokens, baseline.tokens).enumerated().first(where: { $0.element.0 != $0.element.1 })?.offset ?? min(prefixPreview.tokens.count, baseline.tokens.count)
        print("[METAL_DETAIL] firstPrefixDiff=\(firstDiff)/\(prefixPreview.tokens.count) exactDec=\(String(format: "%.1f", exactDecMs))ms")
        print(
            String(
                format: "[METAL_BENCH] tokens=%d prefTok=%d plainDec=%.1fms draftDec=%.1fms (%.2fx) | untimed=%.1fms (feat=%.1f enc=%.1f ckv=%.1f dec=%.1f) | timed=%.1fms (heads=%.1f align=%.1f)",
                baseline.tokens.count, prefixPreview.tokens.count, plainDecodeMs[1], draftDecodeMs[1],
                plainDecodeMs[1] / max(draftDecodeMs[1], 0.01), untimedMs,
                (t?.features ?? 0) * 1000, (t?.encoder ?? 0) * 1000, (t?.crossKV ?? 0) * 1000, (t?.decoder ?? 0) * 1000,
                timedMs, (tt?.timingHeads ?? 0) * 1000, (tt?.alignment ?? 0) * 1000))
    }
    #endif

    @MainActor
    func testCoreMLFinishStreamDraftAndUntimedParity() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let folder = env["COHERE_COREML"], let file = env["COHERE_STREAM_WAV"] else {
            throw XCTSkip("Set COHERE_COREML and COHERE_STREAM_WAV to test Core ML streaming parity")
        }
        let audio = try AudioConverter().resampleAudioFile(URL(fileURLWithPath: file))
        guard audio.count >= 96_000 else { throw XCTSkip("The speech clip needs at least six seconds") }
        let manager = CohereV2AsrManager()
        try await manager.loadModels(from: URL(fileURLWithPath: folder), engine: .coreML(nil), timing: true)

        let baseline = try await manager.transcribe(audioSamples: audio, language: "en")
        let prefixAudio = Array(audio.prefix(max(32_000, audio.count - 24_000)))
        let tail = Array(audio[prefixAudio.count...])

        try await manager.startStream(language: "en", partialIntervalSeconds: 2)
        _ = try await manager.appendStream(prefixAudio)
        _ = try await manager.appendStream(tail)
        let untimedStart = Date()
        let untimed = try await manager.finishStream(timed: false)
        let untimedMs = Date().timeIntervalSince(untimedStart) * 1000
        XCTAssertEqual(untimed.text, baseline.text)
        XCTAssertEqual(untimed.windows.first?.tokens, baseline.windows.first?.tokens)
        XCTAssertTrue(untimed.words.isEmpty)

        try await manager.startStream(language: "en", partialIntervalSeconds: 2)
        _ = try await manager.appendStream(prefixAudio)
        _ = try await manager.appendStream(tail)
        let timedStart = Date()
        let timed = try await manager.finishStream(timed: true)
        let timedMs = Date().timeIntervalSince(timedStart) * 1000
        XCTAssertEqual(timed.text, baseline.text)
        XCTAssertEqual(timed.windows.map(\.wordTimes), baseline.windows.map(\.wordTimes))
        print(
            String(
                format: "[COREML_BENCH] tokens=%d finishTimed=%.1fms finishUntimed=%.1fms",
                baseline.windows.first?.tokens.count ?? 0, timedMs, untimedMs))
    }
}
