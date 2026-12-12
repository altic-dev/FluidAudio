import Foundation
import Metal

/// Where the engine encodes its dispatches: one compute encoder for everything in a command buffer.
final class Pass {
    let cb: MTLCommandBuffer
    let encoder: MTLComputeCommandEncoder

    init(_ cb: MTLCommandBuffer) throws {
        guard let encoder = cb.makeComputeCommandEncoder() else { throw EngineError.noGPU }
        self.cb = cb
        self.encoder = encoder
    }

    /// The encoder to use for the next operation (the category names the operation for readers of the code).
    func begin(_ category: String) -> MTLComputeCommandEncoder { encoder }

    func end() { encoder.endEncoding() }
}
