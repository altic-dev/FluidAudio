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
    private let windowOffset: Int
    /// `n_fft / 2 + 1` frequency bins.
    private let bins: Int
    private let fftSetup: FFTSetup?
    private let log2n: vDSP_Length
    private let dft: vDSP.DiscreteFourierTransform<Float>?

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
        self.windowOffset = offset
        if mel.nFFT >= 8, (mel.nFFT & (mel.nFFT - 1)) == 0 {
            let log2n = vDSP_Length(mel.nFFT.trailingZeroBitCount)
            self.log2n = log2n
            self.fftSetup = vDSP_create_fftsetup(log2n, FFTRadix(kFFTRadix2))
            self.dft = self.fftSetup == nil
                ? try vDSP.DiscreteFourierTransform(
                    previous: nil, count: mel.nFFT, direction: .forward, transformType: .complexComplex,
                    ofType: Float.self)
                : nil
        } else {
            self.log2n = 0
            self.fftSetup = nil
            self.dft = try vDSP.DiscreteFourierTransform(
                previous: nil, count: mel.nFFT, direction: .forward, transformType: .complexComplex, ofType: Float.self)
        }
    }

    deinit {
        if let fftSetup = self.fftSetup {
            vDSP_destroy_fftsetup(fftSetup)
        }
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
        var guardValue = Float(self.mel.logGuard)
        var elementCount = Int32(melValues.count)
        melValues.withUnsafeMutableBufferPointer { buf in
            let ptr = buf.baseAddress!
            vDSP_vsadd(ptr, 1, &guardValue, ptr, 1, vDSP_Length(buf.count))
            vvlogf(ptr, ptr, &elementCount)
        }
        self.normalize(&melValues, frames: frames, validFrames: validFrames)
        return Features(values: melValues, frames: frames, validFrames: validFrames, mels: self.mel.mels)
    }

    private func signal(_ samples: [Float]) -> [Float] {
        let count = samples.count
        guard count > 0 else { return [] }
        var base: [Float]
        if self.mel.dither > 0 {
            let noise = TorchCpuRandom.randn(count: count, seed: UInt64(count))
            base = [Float](repeating: 0, count: count)
            var dither = self.mel.dither
            vDSP_vsma(noise, 1, &dither, samples, 1, &base, 1, vDSP_Length(count))
        } else {
            base = samples
        }
        if self.mel.preemphasis != 0, count > 1 {
            var out = [Float](repeating: 0, count: count)
            var negPre = -self.mel.preemphasis
            base.withUnsafeBufferPointer { src in
                out.withUnsafeMutableBufferPointer { dst in
                    dst[0] = src[0]
                    vDSP_vsma(
                        src.baseAddress!, 1, &negPre, src.baseAddress! + 1, 1, dst.baseAddress! + 1, 1,
                        vDSP_Length(count - 1))
                }
            }
            return out
        }
        return base
    }

    /// `[frames, bins]` row-major, `|STFT|^2`. Uses radix-2 real FFT (`vDSP_fft_zrip`) when `nFFT` is a power of two.
    private func powerSpectrogram(_ signal: [Float], frames: Int) -> [Float] {
        let nFFT = self.mel.nFFT
        let half = nFFT / 2
        var power = [Float](repeating: 0, count: frames * self.bins)
        if let fftSetup = self.fftSetup {
            var windowed = [Float](repeating: 0, count: nFFT)
            var splitReal = [Float](repeating: 0, count: half)
            var splitImag = [Float](repeating: 0, count: half)
            let winStart = self.windowOffset
            let winEnd = self.windowOffset + self.mel.winLength
            let hop = self.mel.hopLength
            let bins = self.bins
            var quarter: Float = 0.25
            signal.withUnsafeBufferPointer { sigBuf in
                self.window.withUnsafeBufferPointer { winBuf in
                    windowed.withUnsafeMutableBufferPointer { frameBuf in
                        splitReal.withUnsafeMutableBufferPointer { realBuf in
                            splitImag.withUnsafeMutableBufferPointer { imagBuf in
                                power.withUnsafeMutableBufferPointer { powerBuf in
                                    let sigBase = sigBuf.baseAddress!
                                    let winBase = winBuf.baseAddress!
                                    let frameBase = frameBuf.baseAddress!
                                    let powerBase = powerBuf.baseAddress!
                                    var split = DSPSplitComplex(
                                        realp: realBuf.baseAddress!, imagp: imagBuf.baseAddress!)
                                    for frame in 0..<frames {
                                        let start = frame * hop - half
                                        memset(frameBase, 0, nFFT * MemoryLayout<Float>.stride)
                                        let nLo = max(winStart, -start)
                                        let nHi = min(winEnd, sigBuf.count - start)
                                        if nLo < nHi {
                                            vDSP_vmul(
                                                sigBase + start + nLo, 1, winBase + nLo, 1, frameBase + nLo, 1,
                                                vDSP_Length(nHi - nLo))
                                        }
                                        frameBase.withMemoryRebound(to: DSPComplex.self, capacity: half) { complex in
                                            vDSP_ctoz(complex, 2, &split, 1, vDSP_Length(half))
                                        }
                                        vDSP_fft_zrip(fftSetup, &split, 1, self.log2n, FFTDirection(FFT_FORWARD))
                                        let row = powerBase + frame * bins
                                        let dc = realBuf[0]
                                        let nyq = imagBuf[0]
                                        vDSP_zvmags(&split, 1, row, 1, vDSP_Length(half))
                                        vDSP_vsmul(row, 1, &quarter, row, 1, vDSP_Length(half))
                                        row[0] = 0.25 * dc * dc
                                        row[half] = 0.25 * nyq * nyq
                                    }
                                }
                            }
                        }
                    }
                }
            }
            return power
        }
        guard let dft = self.dft else { return power }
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
            dft.transform(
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
        var scales = [Double](repeating: 0, count: mels)
        values.withUnsafeMutableBufferPointer { valBuf in
            means.withUnsafeMutableBufferPointer { meanBuf in
                scales.withUnsafeMutableBufferPointer { scaleBuf in
                    let v = valBuf.baseAddress!
                    let mu = meanBuf.baseAddress!
                    let sc = scaleBuf.baseAddress!
                    for t in 0..<validFrames {
                        let row = v + t * mels
                        for m in 0..<mels { mu[m] += Double(row[m]) }
                    }
                    let invN = 1.0 / Double(validFrames)
                    for m in 0..<mels { mu[m] *= invN }
                    for t in 0..<validFrames {
                        let row = v + t * mels
                        for m in 0..<mels {
                            let d = Double(row[m]) - mu[m]
                            sc[m] += d * d
                        }
                    }
                    let invNm1 = 1.0 / Double(validFrames - 1)
                    for m in 0..<mels {
                        sc[m] = 1.0 / ((sc[m] * invNm1).squareRoot() + epsilon)
                    }
                    for t in 0..<validFrames {
                        let row = v + t * mels
                        for m in 0..<mels {
                            row[m] = Float((Double(row[m]) - mu[m]) * sc[m])
                        }
                    }
                    let padStart = validFrames * mels
                    let padCount = frames * mels - padStart
                    if padCount > 0 {
                        memset(v + padStart, 0, padCount * MemoryLayout<Float>.stride)
                    }
                }
            }
        }
    }
}
