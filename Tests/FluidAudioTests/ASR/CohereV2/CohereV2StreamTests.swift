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
    #endif
}
