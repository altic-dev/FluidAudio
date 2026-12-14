import Foundation

/// Live text while audio arrives.
@available(macOS 15, iOS 18, *)
public struct CohereV2Partial: Sendable {
    public let text: String
    /// The start of `text` that the last two partials agree on, word for word; the rest may still change.
    public let stableText: String
    /// Merged words with times for the committed windows only (the open window is not timed during streaming).
    public let words: [MergedWord]
    /// Seconds of audio the text covers.
    public let audioSeconds: Double
    /// Windows that will not change any more (decoded once, reused by the final transcript).
    public let committedWindows: Int
    /// Seconds this update spent in the model.
    public let processingSeconds: Double
}

/// The state of one live transcription: the audio so far, the windows the plan has closed and decoded, and where
/// the open window starts.
@available(macOS 15, iOS 18, *)
struct CohereV2Stream {
    let language: String
    let mode: CohereV2TranscriptMode
    let options: CohereV2AsrManager.Options
    let partialIntervalSamples: Int
    var samples: [Float] = []
    var committed: [CohereV2WindowTranscript] = []
    var openStart = 0
    var decodedThrough = 0
    /// An open window is reusable only until the samples or the backing GPU window change.
    var preview: CohereV2Preview?
    /// Committed text cut where the open window starts, kept until another window commits.
    var committedText: (windows: Int, text: String, words: [MergedWord])?
    var previousWords: [Substring] = []
    var heardSpeech = false

    /// Append in place and inspect each new sample at most once, even through a long pause.
    mutating func append(_ delta: [Float]) -> Bool {
        samples.append(contentsOf: delta)
        if !heardSpeech {
            heardSpeech = options.partialSilenceLevel <= 0 || delta.contains { abs($0) >= options.partialSilenceLevel }
        }
        return heardSpeech && samples.count - decodedThrough >= partialIntervalSamples
    }

    func reusableWindow(start: Int, end: Int) throws -> CohereV2WindowTranscript? {
        guard let preview, preview.window.startSample == start, preview.window.endSample == end else {
            return nil
        }
        return try preview.finalize?()
    }
}

/// Live transcription with the same window plan and merge as `transcribe(audioSamples:)`: a window is decoded once,
/// as soon as the audio so far fixes its edges (`LongAudioWindowPlanner.closedWindow`), and the open window at the
/// end is decoded for each partial. Both Core ML and Metal can draft partials, closed windows, and final windows from
/// the latest preview tokens to accelerate greedy decoding without changing output. Metal also keeps the latest greedy
/// result and two timing inputs for zero-redecode reuse when the final audio matches (or has only a strictly quiet tail
/// when untimed). The timed final pass aligns words, merges windows and retries gaps as in `transcribe(audioSamples:)`.
@available(macOS 15, iOS 18, *)
extension CohereV2AsrManager {
    public func startStream(
        language: String, mode: CohereV2TranscriptMode = .verbatim, partialIntervalSeconds: Double = 2,
        options: Options = Options()
    ) throws {
        let runner = try self.loadedRunner()
        _ = try runner.manifest.promptTokens(language: language, mode: mode)
        let interval = Int((partialIntervalSeconds * Double(runner.manifest.sampleRate)).rounded())
        self.stream = CohereV2Stream(
            language: language, mode: mode, options: options, partialIntervalSamples: max(1, interval))
    }

    /// Adds samples; returns a partial when at least the partial interval of new audio arrived since the last one
    /// and that audio is not silent (`Options.partialSilenceLevel`).
    public func appendStream(_ samples: [Float]) throws -> CohereV2Partial? {
        guard let ready = self.stream?.append(samples) else {
            throw CohereV2Error.predictionFailed("no live transcription; call startStream first")
        }
        guard ready else { return nil }
        return try self.streamPartial()
    }

    /// Decodes the windows the audio so far closed, then the open window, and returns the live text.
    public func streamPartial() throws -> CohereV2Partial {
        guard var stream = self.stream else {
            throw CohereV2Error.predictionFailed("no live transcription; call startStream first")
        }
        let runner = try self.loadedRunner()
        let started = Date()
        try self.commitClosedWindows(&stream, runner: runner)
        var openText = ""
        if stream.samples.count > stream.openStart {
            let previous = stream.preview?.window
            let open = try runner.preview(
                samples: Array(stream.samples[stream.openStart...]), startSample: stream.openStart,
                language: stream.language, mode: stream.mode,
                draft: previous?.startSample == stream.openStart ? previous?.tokens ?? [] : [])
            stream.preview = open
            openText = open.window.text
        }
        stream.decodedThrough = stream.samples.count
        stream.heardSpeech = false
        let sampleRate = Double(runner.manifest.sampleRate)
        let committed = Self.committedText(&stream, sampleRate: sampleRate)
        let text = Self.joined(committed.text, openText)
        let words = text.split(separator: " ", omittingEmptySubsequences: true)
        let agreed = zip(words, stream.previousWords).prefix { $0 == $1 }.count
        stream.previousWords = words
        self.stream = stream
        return CohereV2Partial(
            text: text, stableText: words.prefix(agreed).joined(separator: " "), words: committed.words,
            audioSeconds: Double(stream.samples.count) / sampleRate, committedWindows: stream.committed.count,
            processingSeconds: Date().timeIntervalSince(started))
    }

    /// Ends the live transcription and returns the final transcript of all the audio.
    /// - Parameters:
    ///   - tail: Optional final samples captured since the last `appendStream` call, appended without
    ///     triggering an intermediate preview pass.
    ///   - timed: when `false` and the recording fits in one window (no closed windows to merge),
    ///     skips the CTC and word-boundary timing heads (`words` stay empty) and reuses the latest
    ///     preview in ~0 ms when both the appended tail and the last ~100 ms of the preview are quiet.
    public func finishStream(appending tail: [Float] = [], timed: Bool = true) throws -> CohereV2Transcription {
        guard var stream = self.stream else {
            throw CohereV2Error.predictionFailed("no live transcription; call startStream first")
        }
        self.stream = nil
        if !tail.isEmpty {
            _ = stream.append(tail)
        }
        let runner = try self.loadedRunner()
        try self.commitClosedWindows(&stream, runner: runner)
        let needTiming = timed || !stream.committed.isEmpty
        if !needTiming {
            if let preview = stream.preview,
               preview.window.startSample == stream.openStart,
               Self.canReuseUntimedPreview(
                   preview: preview.window, samples: stream.samples, sampleRate: runner.manifest.sampleRate)
            {
                return CohereV2Transcription(
                    text: preview.window.text, words: [], windows: [preview.window], retries: [])
            }
            if stream.samples.count > stream.openStart {
                let draft = stream.preview?.window.startSample == stream.openStart
                    ? (stream.preview?.window.tokens ?? []) : []
                let window = try runner.run(
                    samples: Array(stream.samples[stream.openStart...]), startSample: stream.openStart,
                    language: stream.language, mode: stream.mode, draft: draft, timed: false)
                return CohereV2Transcription(text: window.text, words: [], windows: [window], retries: [])
            }
            return CohereV2Transcription(text: "", words: [], windows: [], retries: [])
        }
        var windows = stream.committed
        if let final = try stream.reusableWindow(start: stream.openStart, end: stream.samples.count) {
            windows.append(final)
        } else if stream.samples.count > stream.openStart {
            let draft = stream.preview?.window.startSample == stream.openStart
                ? (stream.preview?.window.tokens ?? []) : []
            windows.append(
                try runner.run(
                    samples: Array(stream.samples[stream.openStart...]), startSample: stream.openStart,
                    language: stream.language, mode: stream.mode, draft: draft))
        }
        return try self.joined(
            windows: windows, samples: stream.samples, language: stream.language, mode: stream.mode,
            options: stream.options, runner: runner)
    }

    /// Calibrated quiet-tail guard for reusing an untimed preview at key-up:
    /// - Exact sample match always reuses.
    /// - Non-empty tail reuses only when:
    ///   1. The preview already contains non-empty text (never reuse an empty no-speech preview across new audio).
    ///   2. The appended tail is at most 2.0 s long.
    ///   3. BOTH the entire appended tail AND the last ~100 ms inside the preview are strictly quiet, using both
    ///      absolute floors and relative thresholds against the preview's own active speech level so low-gain mics
    ///      and soft final consonants (/s/, /f/, /t/, /k/) are not clipped.
    static func canReuseUntimedPreview(
        preview: CohereV2WindowTranscript, samples: [Float], sampleRate: Int
    ) -> Bool {
        guard preview.endSample <= samples.count, preview.startSample >= 0, preview.endSample >= preview.startSample
        else { return false }
        if preview.endSample == samples.count {
            return true
        }
        guard !preview.text.isEmpty, sampleRate > 0 else { return false }
        let maxTailSamples = sampleRate * 2 // 2.0 s cap on reusable silent tail
        guard samples.count - preview.endSample <= maxTailSamples else { return false }
        let guardSamples = max(sampleRate / 10, 1) // 100 ms pre-boundary quiet guard
        guard preview.endSample - preview.startSample >= guardSamples else { return false }
        guard let previewStats = Self.signalStats(
            samples[preview.startSample..<preview.endSample], sampleRate: sampleRate),
            previewStats.peak > 0, previewStats.maxFrameRMS > 0
        else { return false }
        let peakLimit = min(Float(0.008), previewStats.peak * 0.15)
        let rmsLimit = min(Float(0.0018), previewStats.maxFrameRMS * 0.05)
        let frameRMSLimit = min(Float(0.0035), previewStats.maxFrameRMS * 0.10)
        let preBoundary = samples[(preview.endSample - guardSamples)..<preview.endSample]
        let tail = samples[preview.endSample..<samples.count]
        return Self.isStrictlyQuiet(
            preBoundary, sampleRate: sampleRate, peakLimit: peakLimit, rmsLimit: rmsLimit, frameRMSLimit: frameRMSLimit)
            && Self.isStrictlyQuiet(
                tail, sampleRate: sampleRate, peakLimit: peakLimit, rmsLimit: rmsLimit, frameRMSLimit: frameRMSLimit)
    }

    private struct SignalStats {
        let peak: Float
        let rms: Float
        let maxFrameRMS: Float
    }

    private static func signalStats(_ samples: ArraySlice<Float>, sampleRate: Int) -> SignalStats? {
        guard !samples.isEmpty, sampleRate > 0 else { return nil }
        let frameSize = max(sampleRate / 50, 1) // 20 ms
        var peak: Float = 0
        var totalSquareSum = 0.0
        var frameSquareSum = 0.0
        var frameCount = 0
        var maxFrameRMS: Float = 0
        for sample in samples {
            guard sample.isFinite else { return nil }
            let magnitude = abs(sample)
            if magnitude > peak { peak = magnitude }
            let square = Double(sample) * Double(sample)
            totalSquareSum += square
            frameSquareSum += square
            frameCount += 1
            if frameCount == frameSize {
                let frameRMS = Float(sqrt(frameSquareSum / Double(frameCount)))
                if frameRMS > maxFrameRMS { maxFrameRMS = frameRMS }
                frameSquareSum = 0
                frameCount = 0
            }
        }
        if frameCount > 0 {
            let frameRMS = Float(sqrt(frameSquareSum / Double(frameCount)))
            if frameRMS > maxFrameRMS { maxFrameRMS = frameRMS }
        }
        let rms = Float(sqrt(totalSquareSum / Double(samples.count)))
        return SignalStats(peak: peak, rms: rms, maxFrameRMS: maxFrameRMS)
    }

    /// Conservative silence detector calibrated below quiet unvoiced consonants (/s/, /t/, /k/).
    static func isStrictlyQuiet(
        _ samples: ArraySlice<Float>, sampleRate: Int,
        peakLimit: Float = 0.008, rmsLimit: Float = 0.0018, frameRMSLimit: Float = 0.0035
    ) -> Bool {
        guard let stats = Self.signalStats(samples, sampleRate: sampleRate) else { return false }
        return stats.peak < peakLimit && stats.rms < rmsLimit && stats.maxFrameRMS < frameRMSLimit
    }

    public func cancelStream() {
        self.stream = nil
    }

    private func commitClosedWindows(_ stream: inout CohereV2Stream, runner: any CohereV2WindowRunning) throws {
        let plan = Self.windowPlan(stream.options, runner: runner)
        while let closed = LongAudioWindowPlanner.closedWindow(
            in: stream.samples, from: stream.openStart, options: plan)
        {
            let window = closed.window
            let draft = stream.preview?.window.startSample == window.startSample
                ? (stream.preview?.window.tokens ?? []) : []
            let transcript =
                try stream.reusableWindow(start: window.startSample, end: window.endSample)
                ?? runner.run(
                    samples: Array(stream.samples[window.startSample..<window.endSample]),
                    startSample: window.startSample, language: stream.language, mode: stream.mode, draft: draft)
            stream.committed.append(transcript)
            stream.preview = nil
            stream.openStart = closed.nextStart
        }
    }

    /// The committed windows merged by word times, keeping only words whose middle lies before the open window's
    /// start (the open window decodes the rest again).
    private static func committedText(
        _ stream: inout CohereV2Stream, sampleRate: Double
    ) -> (text: String, words: [MergedWord]) {
        if let cached = stream.committedText, cached.windows == stream.committed.count {
            return (cached.text, cached.words)
        }
        let cut = Double(stream.openStart) / sampleRate
        var windows = stream.committed.map(Self.timedWindow(sampleRate: sampleRate))
        if var last = windows.popLast() {
            last.words = last.words.filter { ($0.start + $0.end) / 2 < cut }
            last.end = min(last.end, cut)
            windows.append(last)
        }
        let merged =
            windows.isEmpty
            ? MergedTranscript(text: "", words: [])
            : TimedWordMerge.merge(windows, options: stream.options.merge)
        stream.committedText = (stream.committed.count, merged.text, merged.words)
        return (merged.text, merged.words)
    }

    /// Committed text and open-window text, with a space between unless both sides are scripts written without
    /// spaces.
    static func joined(_ committed: String, _ open: String) -> String {
        guard let last = committed.unicodeScalars.last, let first = open.unicodeScalars.first else {
            return committed + open
        }
        return Self.unspaced(last) && Self.unspaced(first) ? committed + open : committed + " " + open
    }

    private static func unspaced(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar.value {
        case 0x3000...0x30FF, 0x3400...0x4DBF, 0x4E00...0x9FFF, 0xF900...0xFAFF, 0xFF00...0xFFEF, 0x0E00...0x0E7F:
            return true
        default:
            return false
        }
    }
}
