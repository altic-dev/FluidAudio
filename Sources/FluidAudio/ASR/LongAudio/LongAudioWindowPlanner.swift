import Foundation

/// Cuts long audio into overlapping windows for `TimedWordMerge`, each edge at the quietest moment near it.
///
/// The rules are in `Documentation/ASR/LongAudioMerge.md`. Every platform must plan the same windows from the same
/// samples, so energies are summed in `Double`, in sample order, and ties go to the earliest frame.
@available(macOS 15, iOS 18, *)
public enum LongAudioWindowPlanner {

    public struct Options: Sendable, Equatable {
        public var sampleRate: Int
        /// Longest window the model takes in one pass.
        public var maxWindowSeconds: Double
        /// Nominal overlap between neighbouring windows; the planned overlap lies between
        /// `overlapSeconds - quietSearchSeconds` and `overlapSeconds`.
        public var overlapSeconds: Double
        /// How far each edge may move to reach a quieter moment.
        public var quietSearchSeconds: Double
        /// Length of the frames whose energy is compared.
        public var energyFrameSamples: Int

        public init(
            sampleRate: Int = 16_000, maxWindowSeconds: Double = 35, overlapSeconds: Double = 5,
            quietSearchSeconds: Double = 2, energyFrameSamples: Int = 1_600
        ) {
            self.sampleRate = sampleRate
            self.maxWindowSeconds = maxWindowSeconds
            self.overlapSeconds = overlapSeconds
            self.quietSearchSeconds = quietSearchSeconds
            self.energyFrameSamples = energyFrameSamples
        }
    }

    public struct Window: Sendable, Equatable {
        public let startSample: Int
        public let endSample: Int

        public init(startSample: Int, endSample: Int) {
            self.startSample = startSample
            self.endSample = endSample
        }

        public func start(sampleRate: Int) -> Double { Double(self.startSample) / Double(sampleRate) }
        public func end(sampleRate: Int) -> Double { Double(self.endSample) / Double(sampleRate) }
    }

    public static func plan(samples: [Float], options: Options = Options()) -> [Window] {
        let total = samples.count
        guard total > 0 else { return [] }
        var windows: [Window] = []
        var start = 0
        while let closed = self.closedWindow(in: samples, from: start, options: options) {
            windows.append(closed.window)
            start = closed.nextStart
        }
        windows.append(Window(startSample: start, endSample: total))
        return windows
    }

    /// The window starting at `start` once the samples so far fix it: when more than a whole window follows
    /// `start`, its end and the next window's start depend on no later sample. Returns nil while the window is still
    /// open (it then ends at the last sample). Live transcription commits windows with this and plans exactly what
    /// `plan(samples:options:)` plans on the finished recording.
    public static func closedWindow(
        in samples: [Float], from start: Int, options: Options = Options()
    ) -> (window: Window, nextStart: Int)? {
        let width = self.sampleCount(options.maxWindowSeconds, options)
        let overlap = self.sampleCount(options.overlapSeconds, options)
        let search = self.sampleCount(options.quietSearchSeconds, options)
        guard start + width < samples.count else { return nil }
        let end = self.quietestPoint(
            in: samples, from: start + width - search, to: start + width, frame: options.energyFrameSamples)
        let next = self.quietestPoint(
            in: samples, from: end - overlap, to: end - overlap + search, frame: options.energyFrameSamples)
        return (Window(startSample: start, endSample: end), next)
    }

    /// The middle of the quietest whole frame in `from..<to`, frames starting at `from`, `from + frame`, ...;
    /// the earliest of equally quiet frames wins. With no whole frame, the middle of the range.
    static func quietestPoint(in samples: [Float], from lower: Int, to upper: Int, frame: Int) -> Int {
        guard upper - lower >= frame else { return (lower + upper) / 2 }
        var quietest = lower
        var lowestEnergy = Double.infinity
        var frameStart = lower
        while frameStart + frame <= upper {
            var energy = 0.0
            for sample in samples[frameStart..<(frameStart + frame)] {
                let value = Double(sample)
                energy += value * value
            }
            if energy < lowestEnergy {
                lowestEnergy = energy
                quietest = frameStart
            }
            frameStart += frame
        }
        return quietest + frame / 2
    }

    /// Decoder positions one window needs: the prompt plus room for the densest speech measured for the language,
    /// never below 256.
    public static func decoderCacheLength(
        windowSeconds: Double, peakTokensPerSecond: Double, promptTokens: Int, headroom: Double = 1.5
    ) -> Int {
        let needed = promptTokens + Int((windowSeconds * peakTokensPerSecond * headroom).rounded(.up))
        return max(256, needed)
    }

    static func sampleCount(_ seconds: Double, _ options: Options) -> Int {
        Int((seconds * Double(options.sampleRate)).rounded())
    }
}
