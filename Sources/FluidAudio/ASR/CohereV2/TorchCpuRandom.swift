import Foundation

/// PyTorch's CPU generator (MT19937) and its `randn` for float32 tensors: the same draws, to the last bit or one
/// rounding step where PyTorch's vectorized log, cos and sin round differently from libm.
///
/// The Cohere feature extractor adds dither seeded with the clip's sample count, so matching the PyTorch features
/// exactly needs the same noise: `torch.Generator().manual_seed(n); torch.randn(n, generator:)`.
struct TorchCpuRandom {
    private var state = [UInt32](repeating: 0, count: 624)
    private var index = 624

    init(seed: UInt64) {
        self.state[0] = UInt32(truncatingIfNeeded: seed)
        for i in 1..<624 {
            let previous = self.state[i - 1]
            self.state[i] = 1_812_433_253 &* (previous ^ (previous >> 30)) &+ UInt32(i)
        }
    }

    mutating func next() -> UInt32 {
        if self.index >= 624 {
            self.twist()
        }
        var y = self.state[self.index]
        self.index += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9d2c_5680
        y ^= (y << 15) & 0xefc6_0000
        y ^= y >> 18
        return y
    }

    private mutating func twist() {
        for i in 0..<624 {
            let y = (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % 624] & 0x7fff_ffff)
            var next = self.state[(i + 397) % 624] ^ (y >> 1)
            if y & 1 != 0 {
                next ^= 0x9908_b0df
            }
            self.state[i] = next
        }
        self.index = 0
    }

    /// `at::uniform_real_distribution<float>(0, 1)`: the low 24 bits of one draw.
    mutating func uniform() -> Float {
        Float(self.next() & 0x00ff_ffff) * (1.0 / Float(1 << 24))
    }

    /// `torch.randn(count)` in float32 after `manual_seed(seed)`: uniforms for every element, Box-Muller in blocks of
    /// 16, and fresh uniforms for the last 16 when `count` is not a multiple of 16 (`normal_fill` in ATen). PyTorch
    /// takes another path below 16 elements, which no caller needs (fewer than 160 samples make no feature frame).
    static func randn(count: Int, seed: UInt64) -> [Float] {
        precondition(count >= 16, "randn below 16 elements follows another PyTorch path")
        var generator = TorchCpuRandom(seed: seed)
        var data = (0..<count).map { _ in generator.uniform() }
        var start = 0
        while start + 16 <= count {
            Self.boxMuller16(&data, at: start)
            start += 16
        }
        if count % 16 != 0 {
            let tail = count - 16
            for i in 0..<16 {
                data[tail + i] = generator.uniform()
            }
            Self.boxMuller16(&data, at: tail)
        }
        return data
    }

    private static func boxMuller16(_ data: inout [Float], at offset: Int) {
        for j in 0..<8 {
            let u1: Float = 1 - data[offset + j]
            let u2: Float = data[offset + j + 8]
            let radius: Float = sqrtf(-2 * logf(u1))
            let theta = Float(2.0 * Double.pi * Double(u2))
            data[offset + j] = radius * cosf(theta)
            data[offset + j + 8] = radius * sinf(theta)
        }
    }
}
