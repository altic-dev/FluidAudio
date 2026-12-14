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
/// end is decoded for each partial. Core ML can draft partials but always decodes final windows without a draft.
/// Metal keeps the latest greedy result and two timing inputs. Only an exact match may skip a second decode.
/// The final pass still aligns the words, merges windows and retries gaps as in `transcribe(audioSamples:)`.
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
    /// - Parameter timed: when `false` and the recording fits in one window (no closed windows to merge),
    ///   skips the CTC and word-boundary timing heads (`words` stay empty) for lower dictation key-up latency.
    public func finishStream(timed: Bool = true) throws -> CohereV2Transcription {
        guard var stream = self.stream else {
            throw CohereV2Error.predictionFailed("no live transcription; call startStream first")
        }
        self.stream = nil
        let runner = try self.loadedRunner()
        try self.commitClosedWindows(&stream, runner: runner)
        let needTiming = timed || !stream.committed.isEmpty
        if !needTiming {
            if let preview = stream.preview,
               preview.window.startSample == stream.openStart,
               preview.window.endSample == stream.samples.count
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
