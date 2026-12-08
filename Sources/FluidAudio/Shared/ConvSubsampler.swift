import Accelerate
@preconcurrency import CoreML
import Foundation

public final class ConvSubsampler: Sendable {
    public enum Activation: UInt32, Sendable {
        case relu = 0
        case silu = 1
    }

    private static let magic: UInt32 = 0x4255_5350
    private static let version = 2
    private static let headerFields = 9
    private static let tileFrames = 16
    private static let siluClip: Float = 11
    private static let maximumChannels = 4096
    private static let maximumHidden = 8192

    public let hiddenSize: Int
    private let activation: Activation
    private let outputScale: Float
    private let masksInput: Bool
    public let mels: Int
    private let channels: Int
    private let flat: Int
    private let weights: Data
    private let offsets: [Int]
    private let depthwiseTaps1: [Float]
    private let depthwiseTaps2: [Float]

    public init?(url: URL) {
        guard (try? url.resolvingSymlinksInPath().resourceValues(forKeys: [.isRegularFileKey]))?.isRegularFile == true,
            let weights = try? Data(contentsOf: url, options: .alwaysMapped),
            weights.count >= 4 * Self.headerFields
        else { return nil }
        let fields: [Int] = weights.withUnsafeBytes { raw in
            (0 ..< Self.headerFields).map {
                Int(UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: 4 * $0, as: UInt32.self)))
            }
        }
        guard UInt32(fields[0]) == Self.magic, fields[1] == Self.version, fields[2] == 128,
            (1 ... Self.maximumChannels).contains(fields[3]), (1 ... Self.maximumHidden).contains(fields[5]),
            fields[4] == fields[3] * 16, let activation = Activation(rawValue: UInt32(fields[6])), fields[8] <= 1
        else { return nil }
        let outputScale = Float(bitPattern: UInt32(fields[7]))
        guard outputScale.isFinite, outputScale > 0 else { return nil }
        let (channels, flat, hidden) = (fields[3], fields[4], fields[5])
        let sizes = [
            channels * 9, channels, channels * 9, channels, channels * channels, channels,
            channels * 9, channels, channels * channels, channels, hidden * flat, hidden,
        ]
        var offset = 4 * Self.headerFields
        var offsets: [Int] = []
        for size in sizes {
            offsets.append(offset)
            offset += 4 * size
        }
        guard offset == weights.count else { return nil }
        (depthwiseTaps1, depthwiseTaps2) = weights.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            func tensor(_ index: Int) -> UnsafePointer<Float> {
                (raw.baseAddress! + offsets[index]).assumingMemoryBound(to: Float.self)
            }
            return (Self.taps(tensor(2), channels: channels), Self.taps(tensor(6), channels: channels))
        }
        self.weights = weights
        self.offsets = offsets
        self.activation = activation
        self.outputScale = outputScale
        masksInput = fields[8] == 1
        hiddenSize = hidden
        mels = fields[2]
        self.channels = channels
        self.flat = flat
    }

    private struct Tensors {
        let conv0: (weight: UnsafePointer<Float>, bias: UnsafePointer<Float>)
        let depthwise1: (weight: UnsafePointer<Float>, bias: UnsafePointer<Float>)
        let pointwise1: (weight: UnsafePointer<Float>, bias: UnsafePointer<Float>)
        let depthwise2: (weight: UnsafePointer<Float>, bias: UnsafePointer<Float>)
        let pointwise2: (weight: UnsafePointer<Float>, bias: UnsafePointer<Float>)
        let linear: (weight: UnsafePointer<Float>, bias: UnsafePointer<Float>)
    }

    private static func strided(_ length: Int) -> Int {
        (length - 1) / 2 + 1
    }

    public static func outputFrames(forInputFrames frames: Int) -> Int {
        strided(strided(strided(frames)))
    }

    private static func halved(_ length: Int) -> Int {
        (length + 1) / 2
    }

    public func run(mel: MLMultiArray, validFrames: Int) throws -> MLMultiArray {
        let shape = mel.shape.map(\.intValue)
        guard shape.count == 3, shape[0] == 1, shape[1] == mels, shape[2] > 0, mel.dataType == .float32 else {
            throw AsrModelsError.loadingFailed("Subsampler expects mel [1, \(mels), T] float32, got \(shape)")
        }
        return try run(
            input: mel, frames: shape[2], timeAxis: 2, binAxis: 1, validFrames: validFrames)
    }

    public func run(features: MLMultiArray, validFrames: Int) throws -> MLMultiArray {
        let shape = features.shape.map(\.intValue)
        guard shape.count == 3, shape[0] == 1, shape[2] == mels, shape[1] > 0, features.dataType == .float32 else {
            throw AsrModelsError.loadingFailed("Subsampler expects features [1, T, \(mels)] float32, got \(shape)")
        }
        return try run(
            input: features, frames: shape[1], timeAxis: 1, binAxis: 2, validFrames: validFrames)
    }

    private func run(
        input: MLMultiArray, frames frames0: Int, timeAxis: Int, binAxis: Int, validFrames: Int
    ) throws -> MLMultiArray {
        let frames1 = Self.strided(frames0), frames2 = Self.strided(frames1), frames3 = Self.strided(frames2)
        let bins1 = Self.strided(mels), bins2 = Self.strided(bins1), bins3 = Self.strided(bins2)
        guard bins3 * channels == flat else {
            throw AsrModelsError.loadingFailed("Subsampler flat size \(flat) does not match \(bins3 * channels)")
        }
        let valid = min(max(validFrames, 0), frames0)
        let inputFrames = masksInput ? valid : frames0
        let length1 = Float(Self.halved(valid))
        let length2 = Float(Self.halved(Self.halved(valid)))
        let length3 = Float(Self.halved(Self.halved(Self.halved(valid))))
        let output = try MLMultiArray(
            shape: [1, NSNumber(value: frames3), NSNumber(value: hiddenSize)], dataType: .float16)

        let maxRows3 = Self.tileFrames
        let maxRows2 = 2 * maxRows3 + 1
        let maxRows1 = 2 * maxRows2 + 1
        var columns = [Float](repeating: 0, count: maxRows1 * bins1 * 9)
        var layer1 = [Float](repeating: 0, count: maxRows1 * bins1 * channels)
        var layer2 = [Float](repeating: 0, count: maxRows2 * bins2 * channels)
        var layer2b = [Float](repeating: 0, count: maxRows2 * bins2 * channels)
        var layer3 = [Float](repeating: 0, count: maxRows3 * bins3 * channels)
        var layer3b = [Float](repeating: 0, count: maxRows3 * bins3 * channels)
        var features = [Float](repeating: 0, count: maxRows3 * flat)
        var projected = [Float](repeating: 0, count: maxRows3 * hiddenSize)
        var scratch = [Float](repeating: 0, count: activation == .silu ? bins1 * channels : 0)

        try weights.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            let base = raw.baseAddress!
            func tensor(_ index: Int) -> UnsafePointer<Float> {
                (base + offsets[index]).assumingMemoryBound(to: Float.self)
            }
            let t = Tensors(
                conv0: (tensor(0), tensor(1)), depthwise1: (tensor(2), tensor(3)),
                pointwise1: (tensor(4), tensor(5)), depthwise2: (tensor(6), tensor(7)),
                pointwise2: (tensor(8), tensor(9)), linear: (tensor(10), tensor(11)))
            let taps1 = depthwiseTaps1, taps2 = depthwiseTaps2
            try input.withUnsafeBytes { inputRaw in
                let values = inputRaw.bindMemory(to: Float.self)
                let timeStride = input.strides[timeAxis].intValue, binStride = input.strides[binAxis].intValue
                let binReach = (mels - 1).multipliedReportingOverflow(by: binStride)
                let timeReach = (frames0 - 1).multipliedReportingOverflow(by: timeStride)
                let reach = binReach.partialValue.addingReportingOverflow(timeReach.partialValue)
                guard timeStride >= 0, binStride >= 0, !binReach.overflow, !timeReach.overflow, !reach.overflow,
                    reach.partialValue < values.count
                else { throw AsrModelsError.loadingFailed("Subsampler input is smaller than its strides") }
                for first3 in stride(from: 0, to: frames3, by: Self.tileFrames) {
                    let last3 = min(first3 + Self.tileFrames, frames3) - 1
                    let first2 = max(2 * first3 - 1, 0), last2 = min(2 * last3 + 1, frames2 - 1)
                    let first1 = max(2 * first2 - 1, 0), last1 = min(2 * last2 + 1, frames1 - 1)
                    let rows1 = last1 - first1 + 1, rows2 = last2 - first2 + 1, rows3 = last3 - first3 + 1

                    columns.withUnsafeMutableBufferPointer { cols in
                        for row in 0 ..< rows1 {
                            let t1 = first1 + row
                            for bin in 0 ..< bins1 {
                                let start = (row * bins1 + bin) * 9
                                for dy in 0 ..< 3 {
                                    let t0 = 2 * t1 + dy - 1
                                    for dx in 0 ..< 3 {
                                        let f0 = 2 * bin + dx - 1
                                        var value: Float = 0
                                        if t0 >= 0, t0 < inputFrames, f0 >= 0, f0 < mels {
                                            #if arch(arm64)
                                            value = Float(Float16(values[f0 * binStride + t0 * timeStride]))
                                            #else
                                            value = values[f0 * binStride + t0 * timeStride]
                                            #endif
                                        }
                                        cols[start + dy * 3 + dx] = value
                                    }
                                }
                            }
                        }
                    }
                    Self.matmul(
                        columns, rows: rows1 * bins1, inner: 9, weight: t.conv0.weight, outputs: channels,
                        bias: t.conv0.bias, into: &layer1)
                    maskAndActivate(
                        &layer1, firstRow: first1, rows: rows1, width: bins1 * channels, length: length1,
                        activate: true, scratch: &scratch)
                    Self.depthwise(
                        layer1, inputFirstRow: first1, inputRows: rows1, inputBins: bins1, frames: frames1,
                        taps: taps1, bias: t.depthwise1.bias, channels: channels,
                        outputFirstRow: first2, outputRows: rows2, outputBins: bins2, into: &layer2)
                    maskAndActivate(
                        &layer2, firstRow: first2, rows: rows2, width: bins2 * channels, length: length2,
                        activate: false, scratch: &scratch)
                    Self.matmul(
                        layer2, rows: rows2 * bins2, inner: channels, weight: t.pointwise1.weight,
                        outputs: channels, bias: t.pointwise1.bias, into: &layer2b)
                    maskAndActivate(
                        &layer2b, firstRow: first2, rows: rows2, width: bins2 * channels, length: length2,
                        activate: true, scratch: &scratch)
                    Self.depthwise(
                        layer2b, inputFirstRow: first2, inputRows: rows2, inputBins: bins2, frames: frames2,
                        taps: taps2, bias: t.depthwise2.bias, channels: channels,
                        outputFirstRow: first3, outputRows: rows3, outputBins: bins3, into: &layer3)
                    maskAndActivate(
                        &layer3, firstRow: first3, rows: rows3, width: bins3 * channels, length: length3,
                        activate: false, scratch: &scratch)
                    Self.matmul(
                        layer3, rows: rows3 * bins3, inner: channels, weight: t.pointwise2.weight,
                        outputs: channels, bias: t.pointwise2.bias, into: &layer3b)
                    maskAndActivate(
                        &layer3b, firstRow: first3, rows: rows3, width: bins3 * channels, length: length3,
                        activate: true, scratch: &scratch)

                    layer3b.withUnsafeBufferPointer { source in
                        features.withUnsafeMutableBufferPointer { target in
                            for row in 0 ..< rows3 {
                                vDSP_mtrans(
                                    source.baseAddress! + row * bins3 * channels, 1,
                                    target.baseAddress! + row * flat, 1,
                                    vDSP_Length(channels), vDSP_Length(bins3))
                            }
                        }
                    }
                    Self.matmul(
                        features, rows: rows3, inner: flat, weight: t.linear.weight, outputs: hiddenSize,
                        bias: t.linear.bias, into: &projected)
                    try Self.store(
                        projected, rows: rows3, width: hiddenSize, scale: outputScale, firstRow: first3, into: output)
                }
            }
        }
        return output
    }

    private static func taps(_ weight: UnsafePointer<Float>, channels: Int) -> [Float] {
        var taps = [Float](repeating: 0, count: 9 * channels)
        for channel in 0 ..< channels {
            for k in 0 ..< 9 { taps[k * channels + channel] = weight[channel * 9 + k] }
        }
        return taps
    }

    private static func matmul(
        _ input: [Float], rows: Int, inner: Int, weight: UnsafePointer<Float>, outputs: Int,
        bias: UnsafePointer<Float>, into output: inout [Float]
    ) {
        output.withUnsafeMutableBufferPointer { target in
            for row in 0 ..< rows {
                (target.baseAddress! + row * outputs).update(from: bias, count: outputs)
            }
            input.withUnsafeBufferPointer { source in
                cblas_sgemm(
                    CblasRowMajor, CblasNoTrans, CblasTrans, Int32(rows), Int32(outputs), Int32(inner),
                    1, source.baseAddress!, Int32(inner), weight, Int32(inner), 1, target.baseAddress!,
                    Int32(outputs))
            }
        }
    }

    private func maskAndActivate(
        _ values: inout [Float], firstRow: Int, rows: Int, width: Int, length: Float, activate: Bool,
        scratch: inout [Float]
    ) {
        values.withUnsafeMutableBufferPointer { buffer in
            scratch.withUnsafeMutableBufferPointer { denominator in
                for row in 0 ..< rows {
                    let start = buffer.baseAddress! + row * width
                    if Float(firstRow + row) >= length {
                        start.update(repeating: 0, count: width)
                        continue
                    }
                    guard activate else { continue }
                    switch activation {
                    case .relu:
                        var zero: Float = 0
                        vDSP_vthres(start, 1, &zero, start, 1, vDSP_Length(width))
                    case .silu:
                        let d = denominator.baseAddress!
                        var minusOne: Float = -1, low = -Float.infinity, high = Self.siluClip, one: Float = 1
                        var count = Int32(width)
                        vDSP_vsmul(start, 1, &minusOne, d, 1, vDSP_Length(width))
                        vDSP_vclip(d, 1, &low, &high, d, 1, vDSP_Length(width))
                        vvexpf(d, d, &count)
                        vDSP_vsadd(d, 1, &one, d, 1, vDSP_Length(width))
                        vDSP_vdiv(d, 1, start, 1, start, 1, vDSP_Length(width))
                    }
                }
            }
        }
    }

    private static func depthwise(
        _ input: [Float], inputFirstRow: Int, inputRows: Int, inputBins: Int, frames: Int,
        taps: [Float], bias: UnsafePointer<Float>, channels: Int,
        outputFirstRow: Int, outputRows: Int, outputBins: Int, into output: inout [Float]
    ) {
        input.withUnsafeBufferPointer { source in
            output.withUnsafeMutableBufferPointer { target in
                taps.withUnsafeBufferPointer { taps in
                    for row in 0 ..< outputRows {
                        let t = outputFirstRow + row
                        for bin in 0 ..< outputBins {
                            let out = target.baseAddress! + (row * outputBins + bin) * channels
                            out.update(from: bias, count: channels)
                            for dy in 0 ..< 3 {
                                let tin = 2 * t + dy - 1
                                guard tin >= 0, tin < frames else { continue }
                                let localRow = tin - inputFirstRow
                                guard localRow >= 0, localRow < inputRows else { continue }
                                for dx in 0 ..< 3 {
                                    let fin = 2 * bin + dx - 1
                                    guard fin >= 0, fin < inputBins else { continue }
                                    vDSP_vma(
                                        source.baseAddress! + (localRow * inputBins + fin) * channels, 1,
                                        taps.baseAddress! + (dy * 3 + dx) * channels, 1, out, 1, out, 1,
                                        vDSP_Length(channels))
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    private static func store(
        _ values: [Float], rows: Int, width: Int, scale: Float, firstRow: Int, into output: MLMultiArray
    ) throws {
        #if arch(arm64)
        try output.withUnsafeMutableBytes { raw, strides in
            let rowStride = strides[1], columnStride = strides[2]
            guard strides.count == 3, columnStride == 1, rowStride >= width,
                (firstRow + rows - 1) * rowStride + width <= raw.count / 2
            else {
                throw AsrModelsError.loadingFailed("Subsampler output layout \(strides) does not fit")
            }
            let target = raw.baseAddress!.assumingMemoryBound(to: Float16.self)
            values.withUnsafeBufferPointer { source in
                for row in 0 ..< rows {
                    let destination = target + (firstRow + row) * rowStride
                    for column in 0 ..< width {
                        destination[column] = Float16(source[row * width + column] * scale)
                    }
                }
            }
        }
        #else
        throw AsrModelsError.loadingFailed("Subsampler requires Apple Silicon")
        #endif
    }
}
