import Accelerate
import Foundation

/// The Cohere ASR feature extractor (`CohereAsrFeatureExtractor` in Transformers) for one recording: seeded dither,
/// pre-emphasis, a centred STFT with a symmetric Hann window, power mel spectrogram from the shipped filterbank,
/// `log(x + 2^-24)`, then each mel bin normalized over the valid frames.
///
/// Frames are `samples / hop + 1` (the STFT is centred); the last one is padding and is zero after normalization, as
/// in the reference. Not thread-safe: one instance per caller.
public final class CohereV2FeatureExtractor {
    public struct Features: Sendable {
        /// Row-major `[frames, mels]`.
        public let values: [Float]
        public let frames: Int
        /// Frames the model treats as audio (the attention mask's ones).
        public let validFrames: Int
        public let mels: Int
    }

    private let mel: CohereV2Manifest.Mel
    private let filtersByBin: [Float]
    private let window: [Float]
    /// `n_fft / 2 + 1` frequency bins.
    private let bins: Int
    private let dft: vDSP.DiscreteFourierTransform<Float>

    public init(mel: CohereV2Manifest.Mel, filters: [Float]) throws {
        self.mel = mel
        self.bins = mel.nFFT / 2 + 1
        guard filters.count == mel.mels * self.bins else {
            throw CohereV2Error.invalidManifest(
                "mel filters hold \(filters.count) values, expected \(mel.mels * self.bins)")
        }
        var filtersByBin = [Float](repeating: 0, count: filters.count)
        for m in 0..<mel.mels {
            for k in 0..<self.bins {
                filtersByBin[k * mel.mels + m] = filters[m * self.bins + k]
            }
        }
        self.filtersByBin = filtersByBin
        var window = [Float](repeating: 0, count: mel.nFFT)
        let offset = (mel.nFFT - mel.winLength) / 2
        for n in 0..<mel.winLength {
            window[offset + n] = Float(0.5 - 0.5 * cos(2 * Double.pi * Double(n) / Double(mel.winLength - 1)))
        }
        self.window = window
        self.dft = try vDSP.DiscreteFourierTransform(
            previous: nil, count: mel.nFFT, direction: .forward, transformType: .complexComplex, ofType: Float.self)
    }

    public static func loadFilters(from url: URL) throws -> [Float] {
        let data = try Data(contentsOf: url)
        return data.withUnsafeBytes { raw in Array(raw.bindMemory(to: Float.self)) }
    }

    public func features(samples: [Float]) -> Features {
        let hop = self.mel.hopLength
        let frames = samples.count / hop + 1
        let validFrames = samples.count / hop
        guard validFrames > 1 else {
            return Features(
                values: [Float](repeating: 0, count: frames * self.mel.mels), frames: frames, validFrames: 0,
                mels: self.mel.mels)
        }
        let signal = self.signal(samples)
        let power = self.powerSpectrogram(signal, frames: frames)
        var melValues = [Float](repeating: 0, count: frames * self.mel.mels)
        power.withUnsafeBufferPointer { powerPointer in
            self.filtersByBin.withUnsafeBufferPointer { filterPointer in
                melValues.withUnsafeMutableBufferPointer { out in
                    vDSP_mmul(
                        powerPointer.baseAddress!, 1, filterPointer.baseAddress!, 1, out.baseAddress!, 1,
                        vDSP_Length(frames), vDSP_Length(self.mel.mels), vDSP_Length(self.bins))
                }
            }
        }
        let guardValue = Float(self.mel.logGuard)
        for i in 0..<melValues.count {
            melValues[i] = logf(melValues[i] + guardValue)
        }
        self.normalize(&melValues, frames: frames, validFrames: validFrames)
        return Features(values: melValues, frames: frames, validFrames: validFrames, mels: self.mel.mels)
    }

    private func signal(_ samples: [Float]) -> [Float] {
        var out = samples
        if self.mel.dither > 0 {
            let noise = TorchCpuRandom.randn(count: samples.count, seed: UInt64(samples.count))
            for i in 0..<out.count {
                out[i] += self.mel.dither * noise[i]
            }
        }
        if self.mel.preemphasis != 0, out.count > 1 {
            for i in stride(from: out.count - 1, to: 0, by: -1) {
                out[i] = out[i] - self.mel.preemphasis * out[i - 1]
            }
        }
        return out
    }

    /// `[frames, bins]` row-major, `|STFT|^2` as the reference computes it (`sqrt(re^2 + im^2)`, then squared).
    private func powerSpectrogram(_ signal: [Float], frames: Int) -> [Float] {
        let nFFT = self.mel.nFFT
        let half = nFFT / 2
        var power = [Float](repeating: 0, count: frames * self.bins)
        var real = [Float](repeating: 0, count: nFFT)
        let imaginary = [Float](repeating: 0, count: nFFT)
        var outReal = [Float](repeating: 0, count: nFFT)
        var outImaginary = [Float](repeating: 0, count: nFFT)
        for frame in 0..<frames {
            let center = frame * self.mel.hopLength
            for n in 0..<nFFT {
                let index = center - half + n
                real[n] = (index >= 0 && index < signal.count) ? signal[index] * self.window[n] : 0
            }
            self.dft.transform(
                inputReal: real, inputImaginary: imaginary, outputReal: &outReal, outputImaginary: &outImaginary)
            let row = frame * self.bins
            for k in 0..<self.bins {
                let magnitude = (outReal[k] * outReal[k] + outImaginary[k] * outImaginary[k]).squareRoot()
                power[row + k] = magnitude * magnitude
            }
        }
        return power
    }

    private func normalize(_ values: inout [Float], frames: Int, validFrames: Int) {
        let mels = self.mel.mels
        let epsilon = self.mel.normalizeEpsilon
        // Traverse contiguous mel bins, preserving the summation order within each bin.
        var means = [Double](repeating: 0, count: mels)
        var scales = means
        for t in 0..<validFrames {
            let row = t * mels
            for m in 0..<mels { means[m] += Double(values[row + m]) }
        }
        for m in 0..<mels { means[m] /= Double(validFrames) }
        for t in 0..<validFrames {
            let row = t * mels
            for m in 0..<mels {
                let d = Double(values[row + m]) - means[m]
                scales[m] += d * d
            }
        }
        for m in 0..<mels {
            scales[m] = 1 / ((scales[m] / Double(validFrames - 1)).squareRoot() + epsilon)
        }
        for t in 0..<validFrames {
            let row = t * mels
            for m in 0..<mels {
                values[row + m] = Float((Double(values[row + m]) - means[m]) * scales[m])
            }
        }
        for i in (validFrames * mels)..<(frames * mels) { values[i] = 0 }
    }
}
