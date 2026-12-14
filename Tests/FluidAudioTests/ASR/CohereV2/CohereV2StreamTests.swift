import Accelerate
import CoreML
import Foundation
import XCTest

#if canImport(CohereV2Metal)
@testable import CohereV2Metal
#endif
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
        guard let folder = env["COHERE_METAL"] ?? env["COHERE_2B_METAL"], let file = env["COHERE_STREAM_WAV"],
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
        guard let folder = env["COHERE_METAL"] ?? env["COHERE_2B_METAL"], let file = env["COHERE_STREAM_WAV"],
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

        // Verify reusable MLMultiArray buffers do not leak stale features/masks across differing window lengths,
        // and scoreFirstTokenOnly preserves no-speech detection on pure silence.
        let shortResult = try await manager.transcribeWindow(samples: prefixAudio, language: "en", timed: false)
        let fullAgain = try await manager.transcribeWindow(samples: audio, language: "en", timed: false)
        XCTAssertEqual(fullAgain.tokens, baseline.windows.first?.tokens)
        XCTAssertEqual(fullAgain.text, baseline.text)
        XCTAssertFalse(shortResult.text.isEmpty)
        let silentResult = try await manager.transcribeWindow(
            samples: [Float](repeating: 0, count: 32_000), language: "en", timed: false)
        XCTAssertTrue(silentResult.text.isEmpty, "Core ML scoreFirstTokenOnly must keep no-speech empty")
    }

    // MARK: - Silence-tail preview reuse unit tests (always run)

    func testCanReuseUntimedPreviewGuards() {
        let sr = 16_000
        func makePreview(start: Int = 0, end: Int, text: String = "hello world") -> CohereV2WindowTranscript {
            CohereV2WindowTranscript(
                startSample: start, endSample: end, tokens: text.isEmpty ? [] : [10, 20], text: text, capped: false,
                words: [], wordTimes: [], alignmentError: nil, speechFrameCenters: [], timings: .init())
        }

        // 1. Exact sample match always reuses (even if ending mid-speech).
        let speech = [Float](repeating: 0.25, count: 32_000)
        XCTAssertTrue(
            CohereV2AsrManager.canReuseUntimedPreview(
                preview: makePreview(end: speech.count), samples: speech, sampleRate: sr))

        // 2. Quiet pre-boundary (>=100 ms) + quiet tail -> reuse hit.
        var quietTailAudio = [Float](repeating: 0.2, count: 28_000)
        quietTailAudio.append(contentsOf: [Float](repeating: 0.0005, count: 4_000)) // 250 ms quiet inside preview
        let previewEnd = quietTailAudio.count
        quietTailAudio.append(contentsOf: [Float](repeating: 0.0006, count: 6_400)) // 400 ms quiet tail
        XCTAssertTrue(
            CohereV2AsrManager.canReuseUntimedPreview(
                preview: makePreview(end: previewEnd), samples: quietTailAudio, sampleRate: sr))

        // 3. Quiet pre-boundary + soft consonant burst in tail -> reuse miss.
        var speechTailAudio = Array(quietTailAudio.prefix(previewEnd))
        var burstTail = [Float](repeating: 0.0004, count: 6_400)
        for i in 1_000..<1_320 { burstTail[i] = 0.015 } // 20 ms soft fricative
        speechTailAudio.append(contentsOf: burstTail)
        XCTAssertFalse(
            CohereV2AsrManager.canReuseUntimedPreview(
                preview: makePreview(end: previewEnd), samples: speechTailAudio, sampleRate: sr))

        // 4. Active speech/consonant inside last 100 ms of preview + quiet tail -> boundary-consonant miss.
        var boundaryAudio = [Float](repeating: 0.2, count: 31_500)
        boundaryAudio.append(contentsOf: [Float](repeating: 0.0002, count: 500)) // only 31 ms quiet (< 100 ms guard)
        let boundaryEnd = boundaryAudio.count
        boundaryAudio.append(contentsOf: [Float](repeating: 0.0002, count: 6_400)) // 400 ms quiet tail
        XCTAssertFalse(
            CohereV2AsrManager.canReuseUntimedPreview(
                preview: makePreview(end: boundaryEnd), samples: boundaryAudio, sampleRate: sr))

        // 5. Non-finite sample in tail -> miss.
        var nanAudio = quietTailAudio
        nanAudio[previewEnd + 10] = .nan
        XCTAssertFalse(
            CohereV2AsrManager.canReuseUntimedPreview(
                preview: makePreview(end: previewEnd), samples: nanAudio, sampleRate: sr))

        // 6. Preview shorter than 100 ms with non-empty tail -> miss.
        let tinyAudio = [Float](repeating: 0.0, count: 4_000)
        XCTAssertFalse(
            CohereV2AsrManager.canReuseUntimedPreview(
                preview: makePreview(end: 800), samples: tinyAudio, sampleRate: sr))

        // 7. Empty no-speech preview with non-empty tail -> miss (never drop soft speech after empty preview).
        XCTAssertFalse(
            CohereV2AsrManager.canReuseUntimedPreview(
                preview: makePreview(end: previewEnd, text: ""), samples: quietTailAudio, sampleRate: sr))

        // 8. Quiet tail longer than 2.0 s cap -> miss.
        var longTailAudio = Array(quietTailAudio.prefix(previewEnd))
        longTailAudio.append(contentsOf: [Float](repeating: 0.0003, count: sr * 2 + 160))
        XCTAssertFalse(
            CohereV2AsrManager.canReuseUntimedPreview(
                preview: makePreview(end: previewEnd), samples: longTailAudio, sampleRate: sr))

        // 9. Low-gain mic: relative threshold rejects soft consonant below fixed 0.008 floor, allows true quiet floor.
        var quietMicBase = [Float](repeating: 0.015, count: 28_000) // ~ -36 dBFS speech
        quietMicBase[1_000] = 0.03 // peak 0.03 -> relative peakLimit 0.0045, frameRMSLimit 0.0015
        quietMicBase.append(contentsOf: [Float](repeating: 0.0002, count: 4_000)) // 250 ms quiet pre-boundary
        let quietMicEnd = quietMicBase.count
        var quietMicSoftConsonant = quietMicBase
        var softTail = [Float](repeating: 0.0002, count: 6_400)
        for i in 1_000..<1_320 { softTail[i] = 0.006 } // below old 0.008 fixed threshold, above relative limit
        quietMicSoftConsonant.append(contentsOf: softTail)
        XCTAssertFalse(
            CohereV2AsrManager.canReuseUntimedPreview(
                preview: makePreview(end: quietMicEnd), samples: quietMicSoftConsonant, sampleRate: sr))
        let quietMicTrulyQuiet = quietMicBase + [Float](repeating: 0.0002, count: 6_400)
        XCTAssertTrue(
            CohereV2AsrManager.canReuseUntimedPreview(
                preview: makePreview(end: quietMicEnd), samples: quietMicTrulyQuiet, sampleRate: sr))
    }

    func testCoreMLFillZeroesTrailingPaddingAcrossShrinkingWindows() throws {
        let array = try MLMultiArray(shape: [1, 10, 4], dataType: .float32)
        let large = (0..<32).map { Float($0 + 1) }
        CohereV2CoreMLNetwork.fill(array, with: large)
        let small = [Float](repeating: 2.5, count: 12)
        CohereV2CoreMLNetwork.fill(array, with: small)
        let got = try CohereV2CoreMLNetwork.floats(array, count: 40)
        XCTAssertEqual(Array(got[0..<12]), small)
        XCTAssertEqual(Array(got[12..<40]), [Float](repeating: 0, count: 28))
    }

    func testFeatureExtractorEdgeCases() throws {
        func makeFilters(mels: Int, nFFT: Int) -> [Float] {
            let bins = nFFT / 2 + 1
            var filters = [Float](repeating: 0, count: mels * bins)
            for m in 0..<mels {
                let center = min(bins - 1, max(0, (m * bins) / mels))
                filters[m * bins + center] = 1.0
            }
            return filters
        }
        func referenceFeatures(melCfg: CohereV2Manifest.Mel, filters: [Float], samples: [Float]) throws -> [Float] {
            let bins = melCfg.nFFT / 2 + 1
            let frames = samples.count / melCfg.hopLength + 1
            let validFrames = samples.count / melCfg.hopLength
            var sig = samples
            if melCfg.dither > 0 {
                let noise = TorchCpuRandom.randn(count: samples.count, seed: UInt64(samples.count))
                for i in 0..<sig.count { sig[i] += melCfg.dither * noise[i] }
            }
            if melCfg.preemphasis != 0, sig.count > 1 {
                for i in stride(from: sig.count - 1, to: 0, by: -1) { sig[i] -= melCfg.preemphasis * sig[i - 1] }
            }
            var win = [Float](repeating: 0, count: melCfg.nFFT)
            let winOff = (melCfg.nFFT - melCfg.winLength) / 2
            for n in 0..<melCfg.winLength {
                win[winOff + n] = Float(0.5 - 0.5 * cos(2 * Double.pi * Double(n) / Double(melCfg.winLength - 1)))
            }
            let dft = try vDSP.DiscreteFourierTransform(
                previous: nil, count: melCfg.nFFT, direction: .forward, transformType: .complexComplex,
                ofType: Float.self)
            var ref = [Float](repeating: 0, count: frames * melCfg.mels)
            let zeros = [Float](repeating: 0, count: melCfg.nFFT)
            var re = [Float](repeating: 0, count: melCfg.nFFT)
            var outRe = [Float](repeating: 0, count: melCfg.nFFT)
            var outIm = [Float](repeating: 0, count: melCfg.nFFT)
            for f in 0..<frames {
                let center = f * melCfg.hopLength
                for n in 0..<melCfg.nFFT {
                    let idx = center - melCfg.nFFT / 2 + n
                    re[n] = (idx >= 0 && idx < sig.count) ? sig[idx] * win[n] : 0
                }
                dft.transform(inputReal: re, inputImaginary: zeros, outputReal: &outRe, outputImaginary: &outIm)
                for m in 0..<melCfg.mels {
                    var acc: Float = 0
                    for k in 0..<bins {
                        acc += (outRe[k] * outRe[k] + outIm[k] * outIm[k]) * filters[m * bins + k]
                    }
                    ref[f * melCfg.mels + m] = logf(acc + Float(melCfg.logGuard))
                }
            }
            var means = [Double](repeating: 0, count: melCfg.mels)
            var vars = [Double](repeating: 0, count: melCfg.mels)
            for f in 0..<validFrames {
                for m in 0..<melCfg.mels { means[m] += Double(ref[f * melCfg.mels + m]) }
            }
            for m in 0..<melCfg.mels { means[m] /= Double(validFrames) }
            for f in 0..<validFrames {
                for m in 0..<melCfg.mels {
                    let d = Double(ref[f * melCfg.mels + m]) - means[m]
                    vars[m] += d * d
                }
            }
            for m in 0..<melCfg.mels {
                vars[m] = 1.0 / ((vars[m] / Double(validFrames - 1)).squareRoot() + melCfg.normalizeEpsilon)
            }
            for f in 0..<validFrames {
                for m in 0..<melCfg.mels {
                    ref[f * melCfg.mels + m] = Float((Double(ref[f * melCfg.mels + m]) - means[m]) * vars[m])
                }
            }
            for i in (validFrames * melCfg.mels)..<(frames * melCfg.mels) { ref[i] = 0 }
            return ref
        }

        // 1. Short audio (validFrames <= 1) returns validFrames == 0 and zeros.
        let stdMel = CohereV2Manifest.Mel(
            nFFT: 512, winLength: 400, hopLength: 160, mels: 16, preemphasis: 0.97, dither: 0,
            logGuard: Double(Float(1.0 / Double(1 << 24))), normalizeEpsilon: 1e-5, filters: "f.bin")
        let stdFilters = makeFilters(mels: 16, nFFT: 512)
        let stdExtractor = try CohereV2FeatureExtractor(mel: stdMel, filters: stdFilters)
        for len in [0, 159, 160, 319] {
            let got = stdExtractor.features(samples: [Float](repeating: 0.1, count: len))
            XCTAssertEqual(got.validFrames, 0)
            XCTAssertTrue(got.values.allSatisfy { $0 == 0 })
        }

        // 2. Minimum validFrames == 2 (320 samples) and odd sample counts (321, 8001) with dither == 0.
        for len in [320, 321, 8_001] {
            let samples = (0..<len).map { i in 0.2 * sinf(Float(i) * 0.13) + 0.05 * cosf(Float(i) * 0.41) }
            let got = stdExtractor.features(samples: samples)
            let ref = try referenceFeatures(melCfg: stdMel, filters: stdFilters, samples: samples)
            XCTAssertEqual(got.validFrames, len / 160)
            let maxDiff = zip(got.values, ref).map { abs($0 - $1) }.max() ?? 0
            XCTAssertLessThan(maxDiff, 1e-3, "len=\(len) maxDiff=\(maxDiff)")
        }

        // 3. preemphasis == 0 and non-power-of-two nFFT (480) fallback to DFT.
        let nonPow2Mel = CohereV2Manifest.Mel(
            nFFT: 480, winLength: 400, hopLength: 160, mels: 8, preemphasis: 0, dither: 0,
            logGuard: 1e-6, normalizeEpsilon: 1e-5, filters: "f.bin")
        let nonPow2Filters = makeFilters(mels: 8, nFFT: 480)
        let nonPow2Extractor = try CohereV2FeatureExtractor(mel: nonPow2Mel, filters: nonPow2Filters)
        let sample480 = (0..<1_603).map { i in 0.15 * sinf(Float(i) * 0.17) }
        let got480 = nonPow2Extractor.features(samples: sample480)
        let ref480 = try referenceFeatures(melCfg: nonPow2Mel, filters: nonPow2Filters, samples: sample480)
        let maxDiff480 = zip(got480.values, ref480).map { abs($0 - $1) }.max() ?? 0
        XCTAssertLessThan(maxDiff480, 1e-4)

        // 4. Tiny power-of-two nFFT (4 < 8) falls back cleanly to DFT without calling vDSP_fft_zrip.
        let tinyMel = CohereV2Manifest.Mel(
            nFFT: 4, winLength: 4, hopLength: 2, mels: 2, preemphasis: 0, dither: 0,
            logGuard: 1e-6, normalizeEpsilon: 1e-5, filters: "f.bin")
        let tinyFilters = makeFilters(mels: 2, nFFT: 4)
        let tinyExtractor = try CohereV2FeatureExtractor(mel: tinyMel, filters: tinyFilters)
        let tinySamples: [Float] = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.2, -0.1]
        let gotTiny = tinyExtractor.features(samples: tinySamples)
        let refTiny = try referenceFeatures(melCfg: tinyMel, filters: tinyFilters, samples: tinySamples)
        let maxDiffTiny = zip(gotTiny.values, refTiny).map { abs($0 - $1) }.max() ?? 0
        XCTAssertLessThan(maxDiffTiny, 1e-4)
    }

    func testFinishStreamUntimedPromotesToTimedMergePastSingleWindow() async throws {
        let manifestJSON = """
            {"format": 1, "size": "nano", "precision": {"encoder": "fp32", "timing_heads": "fp32", "decoder": "fp32"},
             "files": {"encoder": {"file": "CohereEncoder.mlmodelc"}, "timing_heads": {"file": "CohereTimingHeads.mlmodelc"},
                       "cross_kv": {"file": "CohereCrossKV.mlmodelc"}, "decoder_step": {"file": "CohereDecoderStep.mlmodelc"}},
             "sample_rate": 16000, "window_seconds": 35,
             "mel": {"n_fft": 512, "win_length": 400, "hop_length": 160, "mels": 128, "preemphasis": 0.97,
                     "dither": 0, "log_guard": 5.960464477539063e-08, "normalize_epsilon": 1e-05,
                     "filters": "mel_filters.bin"},
             "mel_frames": 3501, "encoder_frames": 438, "subsampling_factor": 8,
             "decoder": {"layers": 4, "heads": 8, "kv_heads": 4, "head_dim": 128, "cache_length": 352, "vocab_size": 16384},
             "tokens": {"eos": 3, "pad": 2, "bos": 4,
                        "prompt_template": [13764, 7, 4, 5, "<|{transcript_mode}|>", "<|{language}|>"],
                        "languages": {"en": 62}, "transcript_modes": {"verbatim": 221}},
             "timing": {"timestamp_layer": 8, "boundary_layer": 18, "ctc_classes": 14965, "blank": 14964,
                        "ctc_vocab": "ctc_vocab.json", "boundary_window_frames": 48, "boundary_penalty": 0.05,
                        "boundary_min_duration_frames": 6},
             "tokenizer": "tokenizer.json"}
            """
        let manifest = try JSONDecoder().decode(CohereV2Manifest.self, from: Data(manifestJSON.utf8))
        let filters = [Float](repeating: 0, count: 128 * 257)
        let extractor = try CohereV2FeatureExtractor(mel: manifest.mel, filters: filters)

        final class MockWindowRunner: CohereV2WindowRunning, @unchecked Sendable {
            let manifest: CohereV2Manifest
            let featureExtractor: CohereV2FeatureExtractor
            var runCalls: [(startSample: Int, endSample: Int, draft: [Int], timed: Bool)] = []

            init(manifest: CohereV2Manifest, featureExtractor: CohereV2FeatureExtractor) {
                self.manifest = manifest
                self.featureExtractor = featureExtractor
            }

            func preview(
                samples: [Float], startSample: Int, language: String, mode: CohereV2TranscriptMode, draft: [Int]
            ) throws -> CohereV2Preview {
                let win = CohereV2WindowTranscript(
                    startSample: startSample, endSample: startSample + samples.count, tokens: [100, 101],
                    text: "first part", capped: false, words: [], wordTimes: [], alignmentError: nil,
                    speechFrameCenters: [], timings: .init())
                return CohereV2Preview(window: win, finalize: nil)
            }

            func runWindow(
                samples: [Float], startSample: Int, language: String, mode: CohereV2TranscriptMode,
                timingMode: CohereV2WordTimer.Mode, draft: [Int], timed: Bool
            ) throws -> CohereV2WindowTranscript {
                let endSample = startSample + samples.count
                self.runCalls.append((startSample, endSample, draft, timed))
                let sr = Double(self.manifest.sampleRate)
                let startSec = Double(startSample) / sr
                let endSec = Double(endSample) / sr
                let label = startSample == 0 ? "first" : "second"
                let mid = (startSec + endSec) / 2
                let words = timed ? [TimedWord(text: label, start: mid - 0.1, end: mid + 0.1, spaceBefore: startSample > 0)] : []
                return CohereV2WindowTranscript(
                    startSample: startSample, endSample: endSample, tokens: startSample == 0 ? [100, 101] : [200],
                    text: label, capped: false, words: words, wordTimes: [], alignmentError: nil,
                    speechFrameCenters: [], timings: .init())
            }
        }

        let mock = MockWindowRunner(manifest: manifest, featureExtractor: extractor)
        let manager = CohereV2AsrManager()
        await manager.setRunnerForTesting(mock)

        // Stream 34 s of audio (fits in one 35 s window -> preview runs, no closed windows yet).
        try await manager.startStream(language: "en", partialIntervalSeconds: 1)
        let first34s = [Float](repeating: 0.1, count: 34 * 16_000)
        _ = try await manager.appendStream(first34s)

        // Append 3 s tail via finishStream(appending:timed:false) -> total 37 s > 35 s must promote to timed merge.
        let extra3s = [Float](repeating: 0.1, count: 3 * 16_000)
        let result = try await manager.finishStream(appending: extra3s, timed: false)
        XCTAssertEqual(mock.runCalls.count, 2, "Crossing 35 s must commit window 0 and decode window 1")
        XCTAssertTrue(mock.runCalls.allSatisfy(\.timed), "Multi-window finishStream(timed: false) must enable timing")
        XCTAssertEqual(mock.runCalls[0].draft, [100, 101], "Window 0 commit should reuse preview draft tokens")
        XCTAssertEqual(result.windows.count, 2)
        XCTAssertFalse(result.words.isEmpty, "Merged multi-window transcript must keep timed words")
        XCTAssertEqual(result.text, "first second")
    }

    func testCoreMLPickRowsFirstTokenOnlyAndFillMask() throws {
        // Row 0 argmax is token 2 (matches scoreOnlyIfToken == 2) -> scored; row 1 excluded by scoredTo == 1.
        let array = try MLMultiArray(shape: [1, 2, 4], dataType: .float32)
        let rows: [[Float]] = [[0.1, 0.2, 3.0, -1.0], [2.5, 0.5, 0.1, -0.5]]
        for (r, row) in rows.enumerated() {
            for (c, val) in row.enumerated() {
                array[[0, NSNumber(value: r), NSNumber(value: c)]] = NSNumber(value: val)
            }
        }
        let hit = try CohereV2CoreMLNetwork.pickRows(
            array, rows: 2, count: 4, scored: true, scoredFrom: 0, scoredTo: 1, scoreOnlyIfToken: 2)
        XCTAssertEqual(hit.map(\.token), [2, 0])
        XCTAssertLessThan(hit[0].logProb, 0, "Matching token 0 must compute exact log-prob")
        XCTAssertEqual(hit[1].logProb, 0, "Rows at or past scoredTo must not be scored")

        // Row 0 argmax is token 2 (does NOT match scoreOnlyIfToken == 1) -> softmax skipped.
        let miss = try CohereV2CoreMLNetwork.pickRows(
            array, rows: 2, count: 4, scored: true, scoredFrom: 0, scoredTo: 1, scoreOnlyIfToken: 1)
        XCTAssertEqual(miss.map(\.token), [2, 0])
        XCTAssertEqual(miss.map(\.logProb), [0, 0])

        // fillMask writes 1s then 0s cleanly across repeated calls with shrinking validCount.
        let mask = try MLMultiArray(shape: [1, 10], dataType: .float32)
        CohereV2CoreMLNetwork.fillMask(mask, validCount: 7)
        CohereV2CoreMLNetwork.fillMask(mask, validCount: 3)
        let values = try CohereV2CoreMLNetwork.floats(mask, count: 10)
        XCTAssertEqual(values, [1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    }

    func testVectorizedFeatureExtractorMatchesReferenceDFT() throws {
        let melCfg = CohereV2Manifest.Mel(
            nFFT: 512, winLength: 400, hopLength: 160, mels: 128, preemphasis: 0.97,
            dither: 1e-5, logGuard: Double(Float(1.0 / Double(1 << 24))), normalizeEpsilon: 1e-5,
            filters: "mel_filters.bin")
        let bins = melCfg.nFFT / 2 + 1
        var filters = [Float](repeating: 0, count: melCfg.mels * bins)
        for m in 0..<melCfg.mels {
            let center = 1 + (m * (bins - 2)) / melCfg.mels
            filters[m * bins + center] = 1.0
            if center > 0 { filters[m * bins + center - 1] = 0.5 }
            if center + 1 < bins { filters[m * bins + center + 1] = 0.5 }
        }
        let extractor = try CohereV2FeatureExtractor(mel: melCfg, filters: filters)

        // Broadband speech-like synthetic audio (0.5 s): swept chirp + seeded deterministic texture so all mel bins have non-degenerate variance.
        let noiseSeed = TorchCpuRandom.randn(count: 8_000, seed: 42)
        let samples = (0..<8_000).map { i -> Float in
            let t = Float(i) / 16_000.0
            let chirp = 0.25 * sinf(2 * .pi * (200 + 3_000 * t) * t)
            return chirp + 0.05 * noiseSeed[i]
        }
        let got = extractor.features(samples: samples)

        // Independent reference using complex-to-complex DFT + scalar math
        let dft = try vDSP.DiscreteFourierTransform(
            previous: nil, count: melCfg.nFFT, direction: .forward, transformType: .complexComplex, ofType: Float.self)
        var sig = samples
        let noise = TorchCpuRandom.randn(count: samples.count, seed: UInt64(samples.count))
        for i in 0..<sig.count { sig[i] += melCfg.dither * noise[i] }
        for i in stride(from: sig.count - 1, to: 0, by: -1) { sig[i] -= melCfg.preemphasis * sig[i - 1] }
        var win = [Float](repeating: 0, count: melCfg.nFFT)
        let winOff = (melCfg.nFFT - melCfg.winLength) / 2
        for n in 0..<melCfg.winLength {
            win[winOff + n] = Float(0.5 - 0.5 * cos(2 * Double.pi * Double(n) / Double(melCfg.winLength - 1)))
        }
        let frames = samples.count / melCfg.hopLength + 1
        let validFrames = samples.count / melCfg.hopLength
        var ref = [Float](repeating: 0, count: frames * melCfg.mels)
        let zeros = [Float](repeating: 0, count: melCfg.nFFT)
        var re = [Float](repeating: 0, count: melCfg.nFFT)
        var outRe = [Float](repeating: 0, count: melCfg.nFFT)
        var outIm = [Float](repeating: 0, count: melCfg.nFFT)
        for f in 0..<frames {
            let center = f * melCfg.hopLength
            for n in 0..<melCfg.nFFT {
                let idx = center - melCfg.nFFT / 2 + n
                re[n] = (idx >= 0 && idx < sig.count) ? sig[idx] * win[n] : 0
            }
            dft.transform(inputReal: re, inputImaginary: zeros, outputReal: &outRe, outputImaginary: &outIm)
            for m in 0..<melCfg.mels {
                var acc: Float = 0
                for k in 0..<bins {
                    acc += (outRe[k] * outRe[k] + outIm[k] * outIm[k]) * filters[m * bins + k]
                }
                ref[f * melCfg.mels + m] = logf(acc + Float(melCfg.logGuard))
            }
        }
        var means = [Double](repeating: 0, count: melCfg.mels)
        var vars = [Double](repeating: 0, count: melCfg.mels)
        for f in 0..<validFrames {
            for m in 0..<melCfg.mels { means[m] += Double(ref[f * melCfg.mels + m]) }
        }
        for m in 0..<melCfg.mels { means[m] /= Double(validFrames) }
        for f in 0..<validFrames {
            for m in 0..<melCfg.mels {
                let d = Double(ref[f * melCfg.mels + m]) - means[m]
                vars[m] += d * d
            }
        }
        for m in 0..<melCfg.mels {
            vars[m] = 1.0 / ((vars[m] / Double(validFrames - 1)).squareRoot() + melCfg.normalizeEpsilon)
        }
        for f in 0..<validFrames {
            for m in 0..<melCfg.mels {
                ref[f * melCfg.mels + m] = Float((Double(ref[f * melCfg.mels + m]) - means[m]) * vars[m])
            }
        }
        for i in (validFrames * melCfg.mels)..<(frames * melCfg.mels) { ref[i] = 0 }

        XCTAssertEqual(got.frames, frames)
        XCTAssertEqual(got.validFrames, validFrames)
        var maxDiff: Float = 0
        var sumAbsDiff: Double = 0
        for (a, b) in zip(got.values, ref) {
            let d = abs(a - b)
            maxDiff = max(maxDiff, d)
            sumAbsDiff += Double(d)
        }
        let meanAbsDiff = sumAbsDiff / Double(got.values.count)
        XCTAssertLessThan(maxDiff, 1e-3, "Vectorized feature extractor diverged from reference DFT (maxDiff=\(maxDiff))")
        XCTAssertLessThan(meanAbsDiff, 1e-5, "Vectorized feature extractor mean error too large (\(meanAbsDiff))")
    }

    #if canImport(CohereV2Metal)
    @MainActor
    func testFinishStreamSilenceTailReuseAndSpeechTailMiss() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let folder = env["COHERE_METAL"] ?? env["COHERE_2B_METAL"], let file = env["COHERE_STREAM_WAV"],
            CohereV2Engine.metalIsSupported
        else {
            throw XCTSkip("Set COHERE_2B_METAL and COHERE_STREAM_WAV to test silence-tail reuse on Metal")
        }
        let audio = try AudioConverter().resampleAudioFile(URL(fileURLWithPath: file))
        guard audio.count >= 96_000 else { throw XCTSkip("The speech clip needs at least six seconds") }
        let manager = CohereV2AsrManager()
        try await manager.loadModels(from: URL(fileURLWithPath: folder), engine: .metal, timing: true)

        // 1. Silence-tail hit: speech + 200 ms silence inside preview + 400 ms quiet tail via finishStream(appending:timed:false).
        let speechPrefix = Array(audio.prefix(80_000))
        let previewWithQuietEnd = speechPrefix + [Float](repeating: 0.0003, count: 3_200)
        let quietTail = [Float](repeating: 0.0004, count: 6_400)
        try await manager.startStream(language: "en", partialIntervalSeconds: 1)
        let partial = try await manager.appendStream(previewWithQuietEnd)
        XCTAssertNotNil(partial)
        let reuseStart = Date()
        let reused = try await manager.finishStream(appending: quietTail, timed: false)
        let reuseMs = Date().timeIntervalSince(reuseStart) * 1000
        XCTAssertEqual(reused.text, partial?.text)
        XCTAssertEqual(reused.windows.first?.endSample, previewWithQuietEnd.count, "Expected 0 ms preview reuse")
        XCTAssertLessThan(reuseMs, 5.0, "Silence-tail reuse should complete in < 5 ms (got \(reuseMs) ms)")

        // 2. Speech-tail miss: speech + 200 ms silence + real speech tail -> must re-decode full window.
        let speechTail = Array(audio[80_000..<96_000])
        let expectedFull = try await manager.transcribeWindow(
            samples: previewWithQuietEnd + speechTail, language: "en", timed: false)
        try await manager.startStream(language: "en", partialIntervalSeconds: 1)
        _ = try await manager.appendStream(previewWithQuietEnd)
        let decodedTail = try await manager.finishStream(appending: speechTail, timed: false)
        XCTAssertEqual(decodedTail.windows.first?.endSample, previewWithQuietEnd.count + speechTail.count)
        XCTAssertEqual(decodedTail.text, expectedFull.text)
        XCTAssertEqual(decodedTail.windows.first?.tokens, expectedFull.tokens)

        // 3. Boundary-consonant miss: preview ending mid-speech (no 100 ms quiet guard) + quiet tail -> must NOT reuse.
        let expectedBoundary = try await manager.transcribeWindow(
            samples: speechPrefix + quietTail, language: "en", timed: false)
        try await manager.startStream(language: "en", partialIntervalSeconds: 1)
        _ = try await manager.appendStream(speechPrefix)
        let boundaryResult = try await manager.finishStream(appending: quietTail, timed: false)
        XCTAssertEqual(
            boundaryResult.windows.first?.endSample, speechPrefix.count + quietTail.count,
            "Active speech at preview boundary must bypass reuse")
        XCTAssertEqual(boundaryResult.text, expectedBoundary.text)

        print(String(format: "[SILENCE_REUSE] reuseMs=%.2fms", reuseMs))
    }

    @MainActor
    func testMetalQ4B16PreexpandAndGPUMelParity() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let folderPath = env["COHERE_METAL"] ?? env["COHERE_2B_METAL"], let file = env["COHERE_STREAM_WAV"],
            CohereV2Engine.metalIsSupported
        else {
            throw XCTSkip("Set COHERE_2B_METAL and COHERE_STREAM_WAV to test q4b16 pre-expand and GPU mel parity")
        }
        let folder = URL(fileURLWithPath: folderPath)
        let audio = try AudioConverter().resampleAudioFile(URL(fileURLWithPath: file))
        guard audio.count >= 96_000 else { throw XCTSkip("The speech clip needs at least six seconds") }
        let manifest = try CohereV2Manifest.load(from: folder)
        let melFilters = try CohereV2FeatureExtractor.loadFilters(
            from: folder.appendingPathComponent(manifest.mel.filters))
        let vocabulary = try CohereV2Vocabulary.load(from: folder, manifest: manifest)
        let wordPieces = try await CohereV2WordPieces.load(from: folder, manifest: manifest)

        // A. Compare q4b16 per-encode expand vs load-time pre-expand (both CPU mel -> bit-exact).
        let netNoPre = try CohereV2MetalNetwork(
            folder: folder, manifest: manifest, timing: true, preexpandEncoderWeights: false, useGPUMel: false)
        let netPre = try CohereV2MetalNetwork(
            folder: folder, manifest: manifest, timing: true, preexpandEncoderWeights: true, useGPUMel: false)
        let netGPUMel = try CohereV2MetalNetwork(
            folder: folder, manifest: manifest, timing: true, preexpandEncoderWeights: false, useGPUMel: true)
        let runnerNoPre = try CohereV2WindowRunner(
            manifest: manifest, vocabulary: vocabulary, melFilters: melFilters, wordPieces: wordPieces, network: netNoPre)
        let runnerPre = try CohereV2WindowRunner(
            manifest: manifest, vocabulary: vocabulary, melFilters: melFilters, wordPieces: wordPieces, network: netPre)
        let runnerGPUMel = try CohereV2WindowRunner(
            manifest: manifest, vocabulary: vocabulary, melFilters: melFilters, wordPieces: wordPieces, network: netGPUMel)

        // Warmup all three
        let refNoPre = try runnerNoPre.run(samples: audio, startSample: 0, language: "en", mode: .verbatim, timed: false)
        let refPre = try runnerPre.run(samples: audio, startSample: 0, language: "en", mode: .verbatim, timed: false)
        let refGPUMel = try runnerGPUMel.run(samples: audio, startSample: 0, language: "en", mode: .verbatim, timed: false)

        // Bit-exact q4b16 pre-expand parity
        XCTAssertEqual(refPre.tokens, refNoPre.tokens, "q4b16 pre-expand diverged from per-encode expand")
        XCTAssertEqual(refPre.text, refNoPre.text)

        // GPU mel parity on full clip, prefix, and silence
        let gpuTokensExact = refGPUMel.tokens == refNoPre.tokens
        let gpuTextExact = refGPUMel.text == refNoPre.text
        let prefix = Array(audio.prefix(80_000))
        let prefCPU = try runnerNoPre.run(samples: prefix, startSample: 0, language: "en", mode: .verbatim, timed: false)
        let prefGPU = try runnerGPUMel.run(samples: prefix, startSample: 0, language: "en", mode: .verbatim, timed: false)
        let silence = [Float](repeating: 0, count: 32_000)
        let silCPU = try runnerNoPre.run(samples: silence, startSample: 0, language: "en", mode: .verbatim, timed: false)
        let silGPU = try runnerGPUMel.run(samples: silence, startSample: 0, language: "en", mode: .verbatim, timed: false)

        // Benchmark 3 runs median for each config
        var noPreEnc: [Double] = [], preEnc: [Double] = [], gpuEnc: [Double] = [], cpuFeat: [Double] = []
        for _ in 0..<3 {
            let a = try runnerNoPre.run(samples: audio, startSample: 0, language: "en", mode: .verbatim, draft: refNoPre.tokens, timed: false)
            let b = try runnerPre.run(samples: audio, startSample: 0, language: "en", mode: .verbatim, draft: refNoPre.tokens, timed: false)
            let c = try runnerGPUMel.run(samples: audio, startSample: 0, language: "en", mode: .verbatim, draft: refGPUMel.tokens, timed: false)
            noPreEnc.append(a.timings.encoder * 1000)
            preEnc.append(b.timings.encoder * 1000)
            gpuEnc.append(c.timings.encoder * 1000)
            cpuFeat.append(a.timings.features * 1000)
        }
        noPreEnc.sort(); preEnc.sort(); gpuEnc.sort(); cpuFeat.sort()
        print(
            String(
                format: "[PARITY_BENCH] preexpandActive=%@ | noPreEnc=%.1fms preEnc=%.1fms gpuMelEnc=%.1fms cpuFeat=%.1fms | gpuFullTokExact=%@ gpuFullTextExact=%@ gpuPrefExact=%@ gpuSilExact=%@",
                String(netPre.hasPreexpandedEncoderWeights), noPreEnc[1], preEnc[1], gpuEnc[1], cpuFeat[1],
                String(gpuTokensExact), String(gpuTextExact), String(prefGPU.tokens == prefCPU.tokens),
                String(silGPU.tokens == silCPU.tokens)))
        if !gpuTokensExact {
            print("[GPU_MEL_DIFF] cpuText=\(refNoPre.text)\n[GPU_MEL_DIFF] gpuText=\(refGPUMel.text)")
        }
        XCTAssertTrue(gpuTokensExact, "GPU mel tokens differed from CPU mel")
        XCTAssertTrue(gpuTextExact, "GPU mel text differed from CPU mel")
        XCTAssertEqual(prefGPU.tokens, prefCPU.tokens, "GPU mel prefix tokens differed from CPU mel")
        XCTAssertEqual(silGPU.tokens, silCPU.tokens, "GPU mel silence tokens differed from CPU mel")
        XCTAssertEqual(silGPU.text, silCPU.text)

        // GPU mel timed word-timestamp parity
        let timedCPU = try runnerNoPre.run(samples: prefix, startSample: 0, language: "en", mode: .verbatim, timed: true)
        let timedGPU = try runnerGPUMel.run(samples: prefix, startSample: 0, language: "en", mode: .verbatim, timed: true)
        XCTAssertEqual(timedGPU.text, timedCPU.text)
        XCTAssertEqual(timedGPU.wordTimes.count, timedCPU.wordTimes.count)
    }

    @MainActor
    func testMetalEngineMaxNewOneLogProbsParityAndBackToBackEncode() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let folderPath = env["COHERE_METAL"] ?? env["COHERE_2B_METAL"], let file = env["COHERE_STREAM_WAV"],
            CohereV2Engine.metalIsSupported
        else {
            throw XCTSkip("Set COHERE_2B_METAL and COHERE_STREAM_WAV to test Metal engine regressions")
        }
        let folder = URL(fileURLWithPath: folderPath)
        let audio = try AudioConverter().resampleAudioFile(URL(fileURLWithPath: file))
        guard audio.count >= 64_000 else { throw XCTSkip("The speech clip needs at least four seconds") }
        let manifest = try CohereV2Manifest.load(from: folder)
        let melFilters = try CohereV2FeatureExtractor.loadFilters(
            from: folder.appendingPathComponent(manifest.mel.filters))
        let extractor = try CohereV2FeatureExtractor(mel: manifest.mel, filters: melFilters)
        let prompt = try manifest.promptTokens(language: "en", mode: .verbatim)
        let clip = Array(audio.prefix(64_000))
        let features = extractor.features(samples: clip)

        // Test both default (q4) and int8 (q8 head with perGroup=32 vs multiPerGroup=16) configurations.
        for int4Roles: Set<CohereMetalEngine.Role> in [Set(CohereMetalEngine.Role.allCases), []] {
            let engine = try CohereMetalEngine(
                folder: folder, maxLen: manifest.decoder.cacheLength + 1, timing: false, int4: int4Roles,
                preexpandEncoderWeights: false)

            // 1. Back-to-back encode(samples:) -> encode(features:) without decode/wait must not race or corrupt melStats.
            _ = try clip.withUnsafeBufferPointer { try engine.encode(samples: $0, timed: false) }
            let enc = try features.values.withUnsafeBufferPointer {
                try engine.encode(features: $0, frames: features.validFrames, timed: false)
            }
            let plain = try engine.decode(prompt: prompt, T3: enc.T3, draft: [])
            XCTAssertGreaterThan(plain.ids.count, 4)

            // 2. decode(draft: nonEmpty, maxNew: 1) must match decode(draft: [], maxNew: 1) (headRows == 1 regression).
            let plainOne = try engine.decode(prompt: prompt, T3: enc.T3, draft: [], maxNew: 1)
            let draftOne = try engine.decode(prompt: prompt, T3: enc.T3, draft: plain.ids, maxNew: 1)
            XCTAssertEqual(draftOne.ids, plainOne.ids, "maxNew: 1 with draft diverged (int4=\(int4Roles))")
            XCTAssertEqual(draftOne.logProbs.count, plainOne.logProbs.count)
            for (a, b) in zip(draftOne.logProbs, plainOne.logProbs) {
                XCTAssertEqual(a, b, accuracy: 2e-3, "maxNew: 1 logProb diverged")
            }

            // 3. Full drafted decode (exact and partially mismatched) must match plain decode tokens AND logProbs.
            let exactDraft = try engine.decode(prompt: prompt, T3: enc.T3, draft: plain.ids)
            XCTAssertEqual(exactDraft.ids, plain.ids)
            XCTAssertEqual(exactDraft.logProbs.count, plain.logProbs.count)
            for (a, b) in zip(exactDraft.logProbs, plain.logProbs) {
                XCTAssertEqual(a, b, accuracy: 2e-2, "Single-row vs multi-row head logProb diverged (SKIP_INV)")
            }

            var mismatched = Array(plain.ids.prefix(min(plain.ids.count, 8)))
            mismatched[mismatched.count / 2] = (mismatched[mismatched.count / 2] + 5) % manifest.decoder.vocabSize
            let mixedDraft = try engine.decode(prompt: prompt, T3: enc.T3, draft: mismatched)
            XCTAssertEqual(mixedDraft.ids, plain.ids)
            XCTAssertEqual(mixedDraft.logProbs.count, plain.logProbs.count)
            for (a, b) in zip(mixedDraft.logProbs, plain.logProbs) {
                XCTAssertEqual(a, b, accuracy: 2e-2, "Mixed verify+tail logProb diverged")
            }
        }
    }
    #endif
}

@available(macOS 15, iOS 18, *)
private extension CohereV2AsrManager {
    func setRunnerForTesting(_ runner: any CohereV2WindowRunning) {
        self.runner = runner
    }
}
