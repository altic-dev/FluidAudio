import Accelerate
import Foundation
import Metal

/// Cohere Transcribe 2.0 and Nano on the GPU: audio in, text out. Not thread-safe; one transcription at a time.
public final class CohereMetalEngine {
    public struct Timing: Sendable {
        public var mel: Double = 0, encoder: Double = 0, decoder: Double = 0, cpuEncode: Double = 0, tokens = 0,
            steps = 0
        public var total: Double { mel + encoder + decoder }
        public init() {}
        mutating func add(_ t: Timing) {
            mel += t.mel
            encoder += t.encoder
            decoder += t.decoder
            cpuEncode += t.cpuEncode
            tokens += t.tokens
            steps += t.steps
        }
    }

    let gpu: GPU
    public let model: Model
    public var device: MTLDevice { gpu.device }
    public var gpuProfile: GPUProfile { gpu.profile }
    /// Research opt-in: encoder/decoder layer indices to skip (empty by default -> byte-identical path).
    public var skipEncLayers: Set<Int> = []
    public var skipDecLayers: Set<Int> = []
    let cfg: Model.Config
    // sizes
    static let maxClipSeconds = 35.0
    let maxFrames: Int, maxT1: Int, maxT2: Int, maxT3: Int, maxLen: Int

    // encoder buffers
    let audioBuf, melBuf, melStats, melTw, melBinRange, convW, sub0, sub1, sub1p, sub2, sub2p: MTLBuffer
    let x, xn, h, qkv, ah, g, g2, enc: MTLBuffer
    let encCosSin, decCosSin: MTLBuffer
    // decoder buffers
    let crossKV, crossKNW, xd, dqkv, dah, dq, dh, logits, cacheK, cacheV: MTLBuffer
    let tokens, logProbs, state, indirectArgs, verifyTokens, verifyLogProbs: MTLBuffer
    /// Decoder rows fed per step at most (Kernels.metal MAX_ROWS): the first step feeds the whole prompt,
    /// and batched draft verification verifies up to 16 tokens per GPU pass.
    static let maxRows = 16
    // The decoder's matrices re-packed at load (see quantizeDecoder), when the bundle stores fp16 decoder weights.
    var packed: MTLBuffer?
    // Pre-expanded int8 encoder weights when q4b16 weights are expanded once at load on high-RAM Macs.
    var expandedEncoderWeights: MTLBuffer?
    /// True when compact `q4b16` encoder weights were expanded once at load instead of per encode.
    public private(set) var hasPreexpandedEncoderWeights = false
    /// Minimum recommended GPU working set (32 GiB) for pre-expanding `q4b16` encoder weights at load.
    public static let preexpandEncoderMinWorkingSetBytes: UInt64 = 32 * 1024 * 1024 * 1024
    /// Tracks whether `melStats` currently holds the identity `(0, 1)` transform expected by `encode(features:)`.
    private var melStatsIsIdentity = true
    /// Latest committed encode command buffer; awaited before overwriting shared `audioBuf`/`melBuf`/`melStats`.
    private var lastEncodeCommandBuffer: MTLCommandBuffer?
    /// The decoder roles that run at 4 bits; the rest run as int8. For a bundle that stores its decoder matrices already
    /// quantized this is what the bundle holds, whatever `int4` asked for at init.
    public private(set) var int4Roles: Set<Role> = []
    var dec: DecoderRefs!
    var encRefs: EncoderRefs!
    /// The word timestamp heads, when the model has them.
    let heads: AlignmentHeads?
    private var pendingTiming: (frames: Int, rows: Int)?

    /// `int4`: decoder roles stored at 4 bits; the rest are int8. All 4-bit scores the same as fp16 (see README, Accuracy)
    /// and reads 37% fewer bytes per token than int8.
    /// `rows`: rows per simdgroup in a role's matrix-vector product (tuning).
    /// `maxLen`: token positions (the prompt and every generated token, the last one never fed back).
    /// `timing`: load the word timestamp heads (needed for `encode(timed: true)`).
    /// `preexpandEncoderWeights`: override automatic load-time `q4b16 -> i8` expansion (`nil` enables on >= 32 GiB working set).
    public init(
        folder: URL, maxLen: Int, timing: Bool, int4: Set<Role> = Set(Role.allCases), rows: [Role: Int] = [:],
        preexpandEncoderWeights: Bool? = nil
    )
        throws
    {
        gpu = try GPU()
        model = try Model(device: gpu.device, folder: folder)
        cfg = model.config
        maxFrames = Int(CohereMetalEngine.maxClipSeconds * 16000) / cfg.mel.hop + 1
        maxT1 = (maxFrames - 1) / 2 + 1
        maxT2 = (maxT1 - 1) / 2 + 1
        maxT3 = (maxT2 - 1) / 2 + 1
        guard maxLen >= 2, maxLen <= cfg.decoder.max_positions else {
            throw EngineError.badModel("\(maxLen) token positions do not fit (2...\(cfg.decoder.max_positions))")
        }
        self.maxLen = maxLen
        let D = cfg.encoder.dim
        let F = cfg.encoder.ffn
        let DD = cfg.decoder.dim
        let L = cfg.decoder.layers
        let allocator = gpu
        func b(_ n: Int) throws -> MTLBuffer { try allocator.buffer(bytes: n, options: .storageModeShared) }
        func bp(_ n: Int) throws -> MTLBuffer { try allocator.buffer(bytes: n, options: .storageModePrivate) }
        audioBuf = try b(Int(CohereMetalEngine.maxClipSeconds * 16000 + 16000) * 4)
        melBuf = try b(maxFrames * 128 * 4)
        melStats = try b(128 * 8)
        // The host writes normalized log-mel, so the kernels' per-bin (mean, 1 / std) is the identity.
        let identity = melStats.contents().bindMemory(to: SIMD2<Float>.self, capacity: 128)
        for bin in 0..<128 { identity[bin] = SIMD2<Float>(0, 1) }
        // 512-point real FFT twiddles W_512^k for k in 0..<256, plus sparse [kStart, kEnd) per mel bin
        let nFft = cfg.mel.n_fft
        let nb = nFft / 2 + 1
        var tw = [SIMD2<Float>](repeating: .zero, count: nFft / 2)
        for k in 0..<(nFft / 2) {
            let a = -2.0 * Double.pi * Double(k) / Double(nFft)
            tw[k] = SIMD2<Float>(Float(cos(a)), Float(sin(a)))
        }
        melTw = try allocator.buffer(copying: tw, length: tw.count * 8)
        let filters = model.floats("mel.filters")
        var binRanges = [SIMD2<Int32>](repeating: .zero, count: cfg.mel.bins)
        for b in 0..<cfg.mel.bins {
            var lo = nb
            var hi = 0
            for k in 0..<nb where filters[b * nb + k] != 0 {
                if k < lo { lo = k }
                hi = k + 1
            }
            binRanges[b] = lo < hi ? SIMD2<Int32>(Int32(lo), Int32(hi)) : .zero
        }
        melBinRange = try allocator.buffer(copying: binRanges, length: binRanges.count * 8)

        // Transpose depthwise/conv0 weights from [C][9] to [9][C] for coalesced GPU loads.
        let modelRef = model
        var convWeights: [Float] = []
        func appendTransposed(_ name: String, channels: Int) -> Int {
            let off = convWeights.count * 4
            let src = modelRef.floats(name)
            convWeights.reserveCapacity(convWeights.count + 9 * channels)
            for k in 0..<9 {
                for c in 0..<channels { convWeights.append(src[c * 9 + k]) }
            }
            return off
        }
        let subConv0WOff = appendTransposed("sub.conv0.w", channels: 256)
        let subDw1WOff = appendTransposed("sub.dw1.w", channels: 256)
        let subDw2WOff = appendTransposed("sub.dw2.w", channels: 256)
        let encDwWOffs = (0..<cfg.encoder.layers).map { appendTransposed("enc.\($0).conv.dw.w", channels: D) }
        convW = try allocator.buffer(copying: convWeights, length: convWeights.count * 4)
        sub0 = try bp(max(maxT1 * 64 * 256 * 2, L * maxT3 * 2 * DD * 2))
        sub1 = try bp(maxT2 * 32 * 256 * 2)
        sub1p = try bp(maxT2 * 32 * 256 * 2)
        sub2 = try bp(maxT3 * 16 * 256 * 2)
        sub2p = try bp(maxT3 * 16 * 256 * 2)
        x = try bp(maxT3 * D * 4)
        xn = try bp(maxT3 * D * 2)
        h = try bp(maxT3 * F * 2)
        qkv = try bp(maxT3 * 3 * D * 2)
        ah = try bp(maxT3 * D * 2)
        g = try bp(maxT3 * D * 2)
        g2 = try bp(maxT3 * D * 2)
        enc = try bp(maxT3 * D * 2)
        crossKV = try bp(L * maxT3 * 2 * DD * 2)
        let cknW = try b(L * cfg.decoder.head_dim * 4)
        for i in 0..<L {
            memcpy(
                cknW.contents().advanced(by: i * cfg.decoder.head_dim * 4),
                model.buffer.contents().advanced(by: model.offset("dec.\(i).cross.kn")), cfg.decoder.head_dim * 4)
        }
        crossKNW = cknW
        let R = CohereMetalEngine.maxRows
        xd = try bp(R * DD * 4)
        dqkv = try bp(R * (cfg.decoder.heads + 2 * cfg.decoder.kv_heads) * cfg.decoder.head_dim * 2)
        dah = try bp(R * DD * 2)
        dq = try bp(R * DD * 2)
        dh = try bp(R * cfg.decoder.ffn * 2)
        // The head writes one 12-byte argmax pair per row group (or R * numMultiGroups during batched verify).
        let multiHeadGroups = (cfg.decoder.vocab + 7) / 8
        logits = try bp(max(cfg.decoder.vocab, R * multiHeadGroups) * 12)
        cacheK = try bp(L * cfg.decoder.kv_heads * maxLen * cfg.decoder.head_dim * 2)
        cacheV = try bp(L * cfg.decoder.kv_heads * maxLen * cfg.decoder.head_dim * 2)
        tokens = try b(maxLen * 4)
        logProbs = try b(maxLen * 4)
        state = try b(32)
        indirectArgs = try b(16 * 12)
        verifyTokens = try b(R * 4)
        verifyLogProbs = try b(R * 4)
        func ropeTablePacked(_ positions: Int, _ headDim: Int, _ theta: Double) throws -> MTLBuffer {
            let half = headDim / 2
            var cs = [SIMD2<Float>](repeating: .zero, count: positions * half)
            for p in 0..<positions {
                for i in 0..<half {
                    let inv = 1.0 / pow(theta, Double(2 * i) / Double(headDim))
                    let a = Double(p) * Double(Float(inv))  // torch computes inv_freq in fp32
                    cs[p * half + i] = SIMD2<Float>(Float(cos(Double(Float(a)))), Float(sin(Double(Float(a)))))
                }
            }
            return try allocator.buffer(copying: cs, length: cs.count * 8)
        }
        encCosSin = try ropeTablePacked(maxT3 + 8, D / cfg.encoder.heads, cfg.encoder.rope_theta)
        decCosSin = try ropeTablePacked(maxLen + 8, cfg.decoder.head_dim, cfg.decoder.rope_theta)
        heads = timing ? try AlignmentHeads(gpu: gpu, model: model) : nil
        try warmPipelines()
        guard cfg.decoder.dim == 1024 else { throw EngineError.badModel("dec_next expects a decoder width of 1024") }
        guard cfg.prompts.values.allSatisfy({ $0.values.allSatisfy { $0.count <= CohereMetalEngine.maxRows } }) else {
            throw EngineError.badModel("prompt longer than \(CohereMetalEngine.maxRows)")
        }
        encRefs = try resolveEncoder(
            subConv0W: subConv0WOff, subDw1W: subDw1WOff, subDw2W: subDw2WOff, encDwW: encDwWOffs,
            preexpandEncoderWeights: preexpandEncoderWeights)
        try quantizeDecoder(int4: int4, rows: rows)
    }

    /// The decoder's matrices, by role. Each is stored as int8 (a scale per row) or 4-bit (a scale and offset per group
    /// of 32), chosen per role: `int4` lists the roles kept at 4 bits.
    public enum Role: String, CaseIterable, Sendable {
        case qkv
        case selfO = "self-o"
        case crossQ = "cross-q"
        case crossO = "cross-o"
        case gateUp = "gate-up"
        case down, head
    }

    /// One quantised matrix (either pre-packed in `model.buffer` or re-packed at load in `packed`), with the pipelines
    /// that multiply by it: one token, or several (the prompt).
    struct Mat {
        let wBuf: MTLBuffer
        let q: Int, s: Int  // offsets of the packed weights and of the scales inside `wBuf`
        let pipeline: MTLComputePipelineState
        let perGroup: Int
        let threads: Int
        let tgBytes: Int
        let multiRow: MTLComputePipelineState  // one row per simdgroup, up to maxRows tokens
        let multiPerGroup: Int
        let multiThreads: Int
    }

    /// Everything a decoder step binds, so encoding a step does no lookups.
    struct DecoderRefs {
        struct Layer {
            let qkv, selfO, crossQ, crossO, gateUp, down: Mat
            let inputNorm, crossNorm, mlpNorm: Int  // offsets in the model buffer: the RMSNorm weights before qkv, cross.q, gate-up
            let qNorm, kNorm, crossQNorm: Int
            let cache: Int, crossKV: Int  // offsets in cacheK/cacheV and crossKV
        }
        let layers: [Layer]
        let head: Mat
        let embed, finalNorm: Int
        let prep, selfAttn, selfAttnOne, crossAttn, next, embedRow, verifyReduce: MTLComputePipelineState
        let selfAttnThreads, crossAttnThreads, selfAttnOneThreads, selfAttnOneGroups: Int
    }

    /// A single row per SIMD group gives the wide M5 GPU enough parallel work on the 2B decoder.
    /// Keep the vocabulary reduction grouped identically so that scores and tie breaking stay unchanged.
    static func q8Rows(for role: Role, profile: GPUProfile, decoderLayers: Int) -> Int {
        if profile == .apple10Wide, decoderLayers == 8, role != .head { return 1 }
        return role == .gateUp ? 2 : 4
    }

    /// Prepares the decoder's matrices: pre-quantized tensors in weights.bin (`q4` or `i8`) are bound zero-copy from
    /// `model.buffer`, while any fp16 tensors are quantized once on the GPU into a private `packed` buffer.
    private func quantizeDecoder(int4: Set<Role>, rows rowChoice: [Role: Int]) throws {
        let dc = cfg.decoder
        let names: [(Role, String)] = [
            (.qkv, "self.qkv.w"), (.selfO, "self.o.w"), (.crossQ, "cross.q.w"), (.crossO, "cross.o.w"),
            (.gateUp, "mlp.gu.w"), (.down, "mlp.down.w"),
        ]
        let headName = model.entries["dec.head.w"] != nil ? "dec.head.w" : "dec.embed"
        var jobs: [(role: Role, name: String)] = [(.head, headName)]
        for i in 0..<dc.layers { jobs += names.map { ($0.0, "dec.\(i).\($0.1)") } }

        func q4Choice(_ role: Role) -> (lanes: Int, r: Int, threads: Int, tgCache: Bool) {
            switch role {
            case .qkv: (8, 1, 128, true)
            case .selfO: (32, 1, 64, false)
            case .crossQ: (32, 1, 256, true)
            case .crossO: (16, 1, 256, false)
            case .gateUp: (32, 1, 256, true)
            case .down: (32, 1, 256, false)
            case .head: (32, 2, 256, true)
            }
        }

        var runtimeJobs: [(role: Role, name: String)] = []
        var loc: [String: (buf: MTLBuffer, q: Int, s: Int, four: Bool)] = [:]
        var at: [String: (q: Int, s: Int)] = [:]
        var size = 0
        for job in jobs {
            guard let entry = model.entries[job.name] else { throw EngineError.badModel("missing tensor \(job.name)") }
            if entry.dtype == "q4" || entry.dtype == "i8" {
                loc[job.name] = (model.buffer, entry.offset, model.offset(job.name + ".s"), entry.dtype == "q4")
                continue
            }
            runtimeJobs.append(job)
            let shape = entry.shape
            let rows = shape[0]
            let K = shape[1]
            let four = int4.contains(job.role)
            let q = size
            let sc = q + (four ? rows * K / 2 : rows * K)
            size = (sc + (four ? rows * K / 32 * 4 : rows * 4) + 255) / 256 * 256
            at[job.name] = (q, sc)
        }
        if !runtimeJobs.isEmpty {
            let buffer = try gpu.buffer(bytes: size, options: .storageModePrivate)
            guard let cb = gpu.queue.makeCommandBuffer(),
                let e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)
            else {
                throw EngineError.noGPU
            }
            let q8Pipe = try gpu.pipeline("quantize_rows")
            let q4Pipe = try gpu.pipeline("quantize_rows_q4")
            for job in runtimeJobs {
                guard let shape = model.entries[job.name]?.shape, let (q, sc) = at[job.name] else {
                    throw EngineError.badModel("missing tensor \(job.name)")
                }
                var K = Int32(shape[1])
                e.setBuffer(model.buffer, offset: model.offset(job.name), index: 0)
                e.setBuffer(buffer, offset: q, index: 1)
                e.setBuffer(buffer, offset: sc, index: 2)
                e.setBytes(&K, length: 4, index: 3)
                if int4.contains(job.role) {
                    e.setComputePipelineState(q4Pipe)
                    e.dispatchThreads(
                        MTLSize(width: shape[1] / 32, height: shape[0], depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 32, height: 8, depth: 1))
                } else {
                    e.setComputePipelineState(q8Pipe)
                    e.dispatchThreadgroups(
                        MTLSize(width: shape[0], height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                }
                loc[job.name] = (buffer, q, sc, int4.contains(job.role))
            }
            e.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            if let error = cb.error { throw error }
            packed = buffer
        } else {
            packed = nil
        }

        // Model.check makes every layer store a role's matrix the same way, so a role is 4-bit in all layers or in none.
        int4Roles = Set(jobs.filter { loc[$0.name]?.four == true }.map(\.role))

        func mat(_ name: String, _ role: Role) throws -> Mat {
            let (epi, norm): (Epi, Bool) =
                switch role {
                case .qkv, .crossQ: (.store, true)
                case .selfO, .crossO, .down: (.residual, false)
                case .gateUp: (.swiglu, true)
                case .head: (.argmax, true)
                }
            guard let info = loc[name] else { throw EngineError.badModel("missing tensor \(name)") }
            let four = info.four
            let q = info.q
            let sc = info.s
            if four {
                let choice = q4Choice(role)
                let r = rowChoice[role] ?? choice.r
                let lanes = rowChoice[role] != nil ? 32 : choice.lanes
                let threads = rowChoice[role] != nil ? 256 : choice.threads
                guard let K = model.entries[name]?.shape[1] else {
                    throw EngineError.badModel("missing tensor \(name)")
                }
                let kName = lanes == 32 ? "gemv_q4_r\(r)" : "gemv_q4_l\(lanes)_r\(r)"
                let pipeline = try gpu.pipeline(
                    kName, ints: [0: epi.rawValue, 7: Int32(K / 32)],
                    bools: [2: true, 4: norm, 5: choice.tgCache, 6: false])
                let headMulti = role == .head
                let multiRow = try gpu.pipeline(
                    headMulti ? "gemv_q4_r2_rows" : "gemv_q4_r1_rows", ints: [0: epi.rawValue, 7: Int32(K / 32)],
                    bools: [2: true, 4: norm, 5: false, 6: false])
                let tgBytes = choice.tgCache ? (16 * (K / 32 + 1) + K / 32 + 8) * 4 : 16
                let perGroup = (threads / 32) * (32 / lanes) * r
                return Mat(
                    wBuf: info.buf, q: q, s: sc, pipeline: pipeline, perGroup: perGroup, threads: threads,
                    tgBytes: tgBytes,
                    multiRow: multiRow, multiPerGroup: headMulti ? 16 : 8, multiThreads: 256)
            } else {
                let r = rowChoice[role] ?? Self.q8Rows(for: role, profile: gpu.profile, decoderLayers: dc.layers)
                let pipeline = try gpu.pipeline(
                    "gemv_q8_r\(r)", ints: [0: epi.rawValue], bools: [2: true, 4: norm, 6: false])
                let headMulti = role == .head
                let multiRow = try gpu.pipeline(
                    headMulti ? "gemv_q8_r2_rows" : "gemv_q8_r1_rows", ints: [0: epi.rawValue],
                    bools: [2: true, 4: norm, 6: false])
                return Mat(
                    wBuf: info.buf, q: q, s: sc, pipeline: pipeline, perGroup: 8 * r, threads: 256, tgBytes: 16,
                    multiRow: multiRow, multiPerGroup: headMulti ? 16 : 8, multiThreads: 256)
            }
        }
        let cacheStride = dc.kv_heads * maxLen * dc.head_dim * 2
        dec = DecoderRefs(
            layers: try (0..<dc.layers).map { i in
                let o = "dec.\(i)."
                return .init(
                    qkv: try mat(o + "self.qkv.w", .qkv), selfO: try mat(o + "self.o.w", .selfO),
                    crossQ: try mat(o + "cross.q.w", .crossQ), crossO: try mat(o + "cross.o.w", .crossO),
                    gateUp: try mat(o + "mlp.gu.w", .gateUp), down: try mat(o + "mlp.down.w", .down),
                    inputNorm: model.offset(o + "input_layernorm"),
                    crossNorm: model.offset(o + "post_attention_layernorm"),
                    mlpNorm: model.offset(o + "final_layernorm"),
                    qNorm: model.offset(o + "self.qn"), kNorm: model.offset(o + "self.kn"),
                    crossQNorm: model.offset(o + "cross.qn"),
                    cache: i * cacheStride, crossKV: i * maxT3 * 2 * dc.dim * 2)
            },
            head: try mat(headName, .head), embed: model.offset("dec.embed"), finalNorm: model.offset("dec.norm"),
            prep: try gpu.pipeline("dec_prep"), selfAttn: try gpu.pipeline("dec_self_attn"),
            selfAttnOne: try gpu.pipeline("dec_self_attn_one"), crossAttn: try gpu.pipeline("dec_cross_attn"),
            next: try gpu.pipeline("dec_next"), embedRow: try gpu.pipeline("dec_embed"),
            verifyReduce: try gpu.pipeline("dec_verify_reduce"),
            selfAttnThreads: 128, crossAttnThreads: 256,
            selfAttnOneThreads: 256, selfAttnOneGroups: dc.heads)
    }

    /// Pre-resolved pipelines and offsets for one encoder GEMM across the M-tile buckets.
    enum GemmOp {
        case single(MTLComputePipelineState, tm: Int, tn: Int, sgs: Int)
        case splitK(
            split: MTLComputePipelineState, reduce: MTLComputePipelineState, tm: Int, tn: Int, sgs: Int, sk: Int)
    }

    struct PackedInput {
        let pipeline: MTLComputePipelineState
        let weights, scales, blocks: Int
    }

    struct GemmMat {
        let packedInput: PackedInput?
        let wBuf: MTLBuffer, w: Int, b: Int, s: Int  // s >= 0 when weights are int8 (per-row fp32 scales at offset s)
        let opXS, opS, opM, opML, opL, opXL: GemmOp

        func pick(_ M: Int) -> GemmOp {
            if M <= 50 { return opXS }
            if M <= 110 { return opS }
            if M <= 190 { return opM }
            if M <= 250 { return opML }
            if M <= 2000 { return opL }
            return opXL
        }
    }

    /// Everything the encoder binds, resolved once at init so per-clip encoding does zero lookups or string allocations.
    struct EncoderRefs {
        struct Layer {
            let normFF1, normSelfAtt, normConv, normFF2: Int
            let ff1Gu, ff1Down, attnQkv, attnO, convPw1, convPw2, ff2Gu, ff2Down: GemmMat
            let attnQn, attnKn, convDwW, convDwB: Int
        }
        let melFrames, melStats, subConv0, subDw, rmsnorm, qkNormRope, attnEnc, dwconvSilu,
            crossKVNormTranspose: MTLComputePipelineState
        let melFilters, melWindow: Int
        let subConv0W, subConv0B, subDw1W, subDw1B, subDw2W, subDw2B: Int
        let subPw1, subPw2, subOut: GemmMat
        let encOutNorm: Int
        let layers: [Layer]
        let crossKV: GemmMat
    }

    /// New exports already store the decoder layers' K/V matrices back-to-back. Only older layouts need a copy.
    static func copyInterleavedCrossKV(_ weights: MTLBuffer, offsets: [Int], layerBytes: Int) throws -> MTLBuffer? {
        if zip(offsets, offsets.dropFirst()).allSatisfy({ $1 - $0 == layerBytes }) { return nil }
        guard let copy = weights.device.makeBuffer(length: offsets.count * layerBytes, options: .storageModeShared)
        else { throw EngineError.badModel("could not allocate cross-attention weights") }
        for (layer, offset) in offsets.enumerated() {
            memcpy(
                copy.contents().advanced(by: layer * layerBytes), weights.contents().advanced(by: offset), layerBytes)
        }
        return copy
    }

    /// Resolve all weight offsets and pipelines once, before any live audio arrives.
    private func resolveEncoder(
        subConv0W: Int, subDw1W: Int, subDw2W: Int, encDwW: [Int], preexpandEncoderWeights: Bool?
    ) throws -> EncoderRefs {
        let c = cfg.encoder
        let D = c.dim
        let F = c.ffn
        let dc = cfg.decoder
        let DD = dc.dim
        // Only encoder layers can use q4b16. On high-RAM Macs we can expand them once at load into a private
        // int8 buffer (bit-exact with per-encode expansion) and skip 384 expand dispatches per encode.
        let compactEntries = model.entries
            .filter { $0.value.dtype == "q4b16" }
            .sorted { $0.key < $1.key }
        let largest = compactEntries.lazy.map { $0.value.shape[0] * $0.value.shape[1] }.max() ?? 0
        let expand = largest > 0 ? try gpu.pipeline("expand_encoder_q4b16") : nil

        var preexpandedOffsets: [String: Int] = [:]
        var preexpandedBuffer: MTLBuffer?
        let shouldPreexpand =
            !compactEntries.isEmpty
            && (preexpandEncoderWeights
                ?? (gpu.device.recommendedMaxWorkingSetSize >= Self.preexpandEncoderMinWorkingSetBytes))
        if shouldPreexpand, let expand {
            var totalBytes = 0
            var layout: [(name: String, entry: Model.Entry, scalesOffset: Int, dstOffset: Int, blocks: Int)] = []
            layout.reserveCapacity(compactEntries.count)
            for (name, entry) in compactEntries {
                guard let scales = model.entries[name + ".blocks"] else {
                    throw EngineError.badModel("missing block scales for " + name)
                }
                let byteCount = entry.shape[0] * entry.shape[1]
                layout.append((name, entry, scales.offset, totalBytes, byteCount / 16))
                preexpandedOffsets[name] = totalBytes
                totalBytes = (totalBytes + byteCount + 255) & ~255
            }
            if totalBytes > 0, totalBytes <= gpu.device.maxBufferLength {
                do {
                    let buffer = try gpu.buffer(bytes: totalBytes, options: .storageModePrivate)
                    guard let cb = gpu.queue.makeCommandBuffer(),
                        let e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)
                    else {
                        throw EngineError.noGPU
                    }
                    e.setComputePipelineState(expand)
                    for item in layout {
                        e.setBuffer(model.buffer, offset: item.entry.offset, index: 0)
                        e.setBuffer(model.buffer, offset: item.scalesOffset, index: 1)
                        e.setBuffer(buffer, offset: item.dstOffset, index: 2)
                        e.dispatchThreads(
                            MTLSize(width: item.blocks, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    }
                    e.endEncoding()
                    cb.commit()
                    cb.waitUntilCompleted()
                    if let error = cb.error { throw error }
                    preexpandedBuffer = buffer
                    expandedEncoderWeights = buffer
                    hasPreexpandedEncoderWeights = true
                } catch {
                    preexpandedOffsets.removeAll()
                    preexpandedBuffer = nil
                    expandedEncoderWeights = nil
                    hasPreexpandedEncoderWeights = false
                }
            } else {
                preexpandedOffsets.removeAll()
            }
        }
        let workspace: MTLBuffer =
            preexpandedBuffer != nil || largest <= sub1p.length
            ? sub1p : try gpu.buffer(bytes: largest, options: .storageModePrivate)
        func gmat(_ wt: String, copy: MTLBuffer? = nil, _ bias: String?, N: Int, K: Int, epi: Epi) throws -> GemmMat {
            let paired = epi == .swiglu || epi == .glu
            let hasBias = bias != nil
            var input: PackedInput?
            var resolvedBuf = copy ?? model.buffer
            var resolvedOffset = copy == nil ? model.offset(wt) : 0
            let isCompact = model.entries[wt]?.dtype == "q4b16"
            if isCompact {
                if let preexpandedBuffer, let offset = preexpandedOffsets[wt] {
                    resolvedBuf = preexpandedBuffer
                    resolvedOffset = offset
                } else {
                    guard let entry = model.entries[wt], let expand, let scales = model.entries[wt + ".blocks"] else {
                        throw EngineError.badModel("missing block scales for " + wt)
                    }
                    input = PackedInput(
                        pipeline: expand, weights: entry.offset, scales: scales.offset,
                        blocks: entry.shape[0] * entry.shape[1] / 16)
                    resolvedBuf = workspace
                    resolvedOffset = 0
                }
            }
            let isQ8 = model.entries[wt]?.dtype == "i8" || isCompact
            let scaleOff = isQ8 ? model.offset(wt + ".s") : -1
            let prefix = isQ8 ? "gemm_q8" : "gemm"
            func makeOp(_ M: Int) throws -> GemmOp {
                if let sk = CohereMetalEngine.gemmSplitK(profile: gpu.profile, isQ8: isQ8, M: M, N: N, K: K, epi: epi) {
                    let pSplit = try gpu.pipeline(
                        "\(prefix)_splitk\(sk.sk)_\(sk.tm)x\(sk.tn)_\(sk.sgs)", ints: [0: epi.rawValue],
                        bools: [1: hasBias])
                    let pRed = try gpu.pipeline(
                        "gemm_splitk\(sk.sk)_reduce", ints: [0: epi.rawValue], bools: [1: hasBias, 8: isQ8])
                    return .splitK(split: pSplit, reduce: pRed, tm: sk.tm, tn: sk.tn, sgs: sk.sgs, sk: sk.sk)
                }
                let t = CohereMetalEngine.gemmTile(profile: gpu.profile, isQ8: isQ8, M: M, N: N, K: K, paired: paired)
                let p = try gpu.pipeline("\(prefix)_\(t.0)x\(t.1)_\(t.2)", ints: [0: epi.rawValue], bools: [1: hasBias])
                return .single(p, tm: t.0, tn: t.1, sgs: t.2)
            }
            return GemmMat(
                packedInput: input,
                wBuf: resolvedBuf, w: resolvedOffset,
                b: bias.map { model.offset($0) } ?? 0, s: scaleOff,
                opXS: try makeOp(38), opS: try makeOp(75), opM: try makeOp(138), opML: try makeOp(213),
                opL: try makeOp(400), opXL: try makeOp(4600))
        }
        let layers = try (0..<c.layers).map { i in
            let o = "enc.\(i)."
            return EncoderRefs.Layer(
                normFF1: model.offset(o + "norm_feed_forward1"),
                normSelfAtt: model.offset(o + "norm_self_att"),
                normConv: model.offset(o + "norm_conv"),
                normFF2: model.offset(o + "norm_feed_forward2"),
                ff1Gu: try gmat(o + "ff1.gu.w", o + "ff1.gu.b", N: F, K: D, epi: .swiglu),
                ff1Down: try gmat(o + "ff1.down.w", o + "ff1.down.b", N: D, K: F, epi: .residual),
                attnQkv: try gmat(o + "attn.qkv.w", nil, N: 3 * D, K: D, epi: .store),
                attnO: try gmat(o + "attn.o.w", o + "attn.o.b", N: D, K: D, epi: .residual),
                convPw1: try gmat(o + "conv.pw1.w", o + "conv.pw1.b", N: D, K: D, epi: .glu),
                convPw2: try gmat(o + "conv.pw2.w", o + "conv.pw2.b", N: D, K: D, epi: .residual),
                ff2Gu: try gmat(o + "ff2.gu.w", o + "ff2.gu.b", N: F, K: D, epi: .swiglu),
                ff2Down: try gmat(o + "ff2.down.w", o + "ff2.down.b", N: D, K: F, epi: .residual),
                attnQn: model.offset(o + "attn.qn"),
                attnKn: model.offset(o + "attn.kn"),
                convDwW: encDwW[i],
                convDwB: model.offset(o + "conv.dw.b"))
        }
        let kvOffsets = (0..<dc.layers).map { model.offset("dec.\($0).cross.kv.w") }
        let kvCopy = try Self.copyInterleavedCrossKV(model.buffer, offsets: kvOffsets, layerBytes: 2 * DD * D * 2)
        return EncoderRefs(
            melFrames: try gpu.pipeline("mel_frames"),
            melStats: try gpu.pipeline("mel_stats"),
            subConv0: try gpu.pipeline("sub_conv0"),
            subDw: try gpu.pipeline("sub_dw"),
            rmsnorm: try gpu.pipeline("rmsnorm_rows"),
            qkNormRope: try gpu.pipeline(encoderKernels.rope),
            attnEnc: try gpu.pipeline(encoderKernels.attention),
            dwconvSilu: try gpu.pipeline(encoderKernels.convolution),
            crossKVNormTranspose: try gpu.pipeline("cross_kv_norm_transpose"),
            melFilters: model.offset("mel.filters"),
            melWindow: model.offset("mel.window"),
            subConv0W: subConv0W,
            subConv0B: model.offset("sub.conv0.b"),
            subDw1W: subDw1W,
            subDw1B: model.offset("sub.dw1.b"),
            subDw2W: subDw2W,
            subDw2B: model.offset("sub.dw2.b"),
            subPw1: try gmat("sub.pw1.w", "sub.pw1.b", N: 256, K: 256, epi: .silu),
            subPw2: try gmat("sub.pw2.w", "sub.pw2.b", N: 256, K: 256, epi: .silu),
            subOut: try gmat("sub.out.w", "sub.out.b", N: D, K: 4096, epi: .float),
            encOutNorm: model.offset("enc.out_norm"),
            layers: layers,
            crossKV: try gmat("dec.0.cross.kv.w", copy: kvCopy, nil, N: dc.layers * 2 * DD, K: D, epi: .store))
    }

    // MARK: - public API

    // MARK: - one chunk

    /// Frames after the feature extractor and after each of the three stride-2 subsampling convolutions.
    func framesAfterSubsampling(_ T: Int) -> (T: Int, T1: Int, T2: Int, T3: Int) {
        let T1 = (T - 1) / 2 + 1
        let T2 = (T1 - 1) / 2 + 1
        let T3 = (T2 - 1) / 2 + 1
        return (T, T1, T2, T3)
    }

    /// One window of normalized mel features through the encoder, optional timing captures and
    /// the cross-attention keys and values, committed as one command buffer. The decoder's command buffers queue
    /// behind it, so nothing waits here. Returns the encoder frames.
    public func encode(
        features: UnsafeBufferPointer<Float>, frames T: Int, timed: Bool
    ) throws -> (T3: Int, commandBuffer: MTLCommandBuffer) {
        let (_, T1, T2, T3) = framesAfterSubsampling(T)
        guard T >= 2, T <= maxFrames, features.count >= T * 128, let base = features.baseAddress else {
            throw EngineError.badModel("a window of \(T) feature frames does not fit (2...\(maxFrames))")
        }
        if timed && heads == nil { throw EngineError.badModel("this export has no word timestamp heads") }
        if let previous = lastEncodeCommandBuffer, previous.status != .completed {
            previous.waitUntilCompleted()
        }
        if !melStatsIsIdentity {
            let identity = melStats.contents().bindMemory(to: SIMD2<Float>.self, capacity: 128)
            for bin in 0..<128 { identity[bin] = SIMD2<Float>(0, 1) }
            melStatsIsIdentity = true
        }
        memcpy(melBuf.contents(), base, T * 128 * 4)
        guard let cb = gpu.queue.makeCommandBuffer() else { throw EngineError.noGPU }
        let pass = try Pass(cb)
        encodeEncoder(pass, T: T, T1: T1, T2: T2, T3: T3, heads: timed ? heads : nil)
        // Live previews only need the two intermediate layers. Compute logits if this window becomes final.
        pendingTiming = timed ? (T, T3) : nil
        encodeCrossKV(pass, from: enc, T3: T3)
        pass.end()
        cb.commit()
        lastEncodeCommandBuffer = cb
        return (T3, cb)
    }

    /// One window of raw 16 kHz PCM samples through GPU log-mel, encoder, optional timing captures, and
    /// cross-attention keys and values in a single command buffer.
    public func encode(
        samples: UnsafeBufferPointer<Float>, timed: Bool
    ) throws -> (T: Int, T3: Int, commandBuffer: MTLCommandBuffer) {
        let T = samples.count / cfg.mel.hop
        let (_, T1, T2, T3) = framesAfterSubsampling(T)
        guard T >= 2, T <= maxFrames, samples.count * 4 <= audioBuf.length, let base = samples.baseAddress else {
            throw EngineError.badModel("a window of \(samples.count) samples (\(T) frames) does not fit (2...\(maxFrames))")
        }
        if timed && heads == nil { throw EngineError.badModel("this export has no word timestamp heads") }
        if let previous = lastEncodeCommandBuffer, previous.status != .completed {
            previous.waitUntilCompleted()
        }
        memcpy(audioBuf.contents(), base, samples.count * 4)
        melStatsIsIdentity = false
        guard let cb = gpu.queue.makeCommandBuffer() else { throw EngineError.noGPU }
        let pass = try Pass(cb)
        encodeMel(pass, samples: samples.count, T: T, audio: audioBuf, mel: melBuf, stats: melStats)
        encodeEncoder(pass, T: T, T1: T1, T2: T2, T3: T3, heads: timed ? heads : nil)
        pendingTiming = timed ? (T, T3) : nil
        encodeCrossKV(pass, from: enc, T3: T3)
        pass.end()
        cb.commit()
        lastEncodeCommandBuffer = cb
        return (T, T3, cb)
    }

    /// Greedy decoding over the window `encode` committed last (`T3` encoder frames) after `prompt`: positions
    /// `0..<maxLen - 1` are fed, the token predicted at each position from `prompt.count - 1` on is kept, and decoding
    /// stops at the end token or after `maxNew` generated tokens. `firstBanned` is never chosen at the first generated
    /// position and leaves that position's distribution. Returns the generated tokens (without the end token), the
    /// log-probability of each predicted token (the end token's last when it was reached), the positions fed, whether
    /// the end token was reached, and whether positions ran out first.
    public func decode(
        prompt: [Int], T3: Int, draft: [Int] = [], firstBanned: Int? = nil, maxNew: Int? = nil
    ) throws -> (
        ids: [Int], logProbs: [Float], steps: Int, ended: Bool, hitCap: Bool
    ) {
        guard !prompt.isEmpty, prompt.count <= CohereMetalEngine.maxRows, prompt.count < maxLen else {
            throw EngineError.badModel(
                "a prompt of \(prompt.count) tokens does not fit (1...\(CohereMetalEngine.maxRows))")
        }
        guard prompt.allSatisfy({ (0..<cfg.decoder.vocab).contains($0) }) else {
            throw EngineError.badModel("prompt \(prompt) has a token outside the vocabulary")
        }
        guard (1...maxT3).contains(T3) else {
            throw EngineError.badModel("\(T3) encoder frames do not fit (1...\(maxT3))")
        }
        if let firstBanned, !(0..<cfg.decoder.vocab).contains(firstBanned) {
            throw EngineError.badModel("banned token \(firstBanned) is outside the vocabulary")
        }
        if let maxNew, maxNew < 1 { throw EngineError.badModel("maxNew must be at least 1, not \(maxNew)") }
        let limit = min(maxLen, prompt.count + (maxNew ?? maxLen))
        if !draft.isEmpty {
            return try decodeDrafted(
                prompt: prompt, T3: T3, draft: draft, firstBanned: firstBanned, limit: limit)
        }
        let tok = tokens.contents().assumingMemoryBound(to: Int32.self)
        for (i, id) in prompt.enumerated() { tok[i] = Int32(id) }
        let st = state.contents().assumingMemoryBound(to: Int32.self)
        st[0] = Int32(prompt.count - 1)
        st[1] = 0
        st[2] = Int32(prompt.count)
        st[3] = Int32(limit)
        st[4] = Int32(cfg.eos)
        st[5] = Int32(firstBanned ?? -1)

        // Decoder steps (the first feeds the whole prompt, each later one a token), pipelined in 8-step chunks so the
        // GPU stays fed with zero bubbles while reducing CB overhead and checking unified-memory `st[1]` between chunks.
        // Fuse `encodeEmbedding` into the first step command buffer so there is no standalone embedding CB.
        let maxSteps = limit - prompt.count
        initIndirectArgs(idle: false)
        var encodedSteps = 0
        var inflight: [MTLCommandBuffer] = []
        // Nothing may still write the decoder's buffers when this returns, also when it throws.
        defer { for c in inflight { c.waitUntilCompleted() } }
        while encodedSteps < maxSteps && st[1] == 0 {
            while inflight.count >= 2 {
                let done = inflight.removeFirst()
                done.waitUntilCompleted()
                if let error = done.error { throw error }
            }
            if st[1] != 0 { break }
            let n = min(8, maxSteps - encodedSteps)
            guard let cbStep = gpu.queue.makeCommandBuffer() else { throw EngineError.noGPU }
            let stepPass = try Pass(cbStep)
            if encodedSteps == 0 {
                encodeEmbedding(stepPass, rows: prompt.count)
            }
            encodeSteps(stepPass, count: n, S: T3, firstRows: encodedSteps == 0 ? prompt.count : 1)
            stepPass.end()
            cbStep.commit()
            inflight.append(cbStep)
            encodedSteps += n
        }
        for c in inflight {
            c.waitUntilCompleted()
            if let error = c.error { throw error }
        }
        let count = min(Int(st[0]) + 2, limit)
        var ids = (prompt.count..<count).map { Int(tok[$0]) }
        let lp = logProbs.contents().assumingMemoryBound(to: Float.self)
        let scores = (prompt.count..<count).map { lp[$0] }
        // The kernels stop both at the end token and when positions run out; the last token tells which. The end
        // token itself is not output. Steps count positions fed, as Core ML's greedy decoder counts its calls.
        let ended = ids.last == cfg.eos
        if ended { ids.removeLast() }
        let hitCap = !ended && !ids.isEmpty && limit == maxLen
        let steps = prompt.count + ids.count - (ended ? 0 : 1)
        return (ids, scores, steps, ended, hitCap)
    }

    /// Batched greedy draft verification: checks up to `maxRows` tokens per Metal pass over the decoder
    /// weights, keeping the exact longest matching prefix plus the model's own bonus next token, then
    /// hands off seamlessly to the pipelined 1-token tail loop once the draft is exhausted.
    private func decodeDrafted(
        prompt: [Int], T3: Int, draft: [Int], firstBanned: Int?, limit: Int
    ) throws -> (
        ids: [Int], logProbs: [Float], steps: Int, ended: Bool, hitCap: Bool
    ) {
        let tok = tokens.contents().assumingMemoryBound(to: Int32.self)
        let st = state.contents().assumingMemoryBound(to: Int32.self)
        let vTok = verifyTokens.contents().assumingMemoryBound(to: Int32.self)
        let vLp = verifyLogProbs.contents().assumingMemoryBound(to: Float.self)
        let lp = logProbs.contents().assumingMemoryBound(to: Float.self)

        var sequence = prompt
        var scores: [Float] = []
        scores.reserveCapacity(min(limit - prompt.count, draft.count + 16))
        var cached = 0
        var guesses = ArraySlice(draft.filter { (0..<cfg.decoder.vocab).contains($0) })
        var consecutiveMismatches = 0

        while !guesses.isEmpty, cached < limit - 1 {
            let decidedCount = sequence.count - cached
            let maxFeedable = (limit - 1) - cached
            let blockBudget = min(CohereMetalEngine.maxRows, maxFeedable)
            let takeDraft = min(guesses.count, max(0, blockBudget - decidedCount))
            if takeDraft == 0 {
                break
            }
            let rows = decidedCount + takeDraft
            for i in 0..<decidedCount {
                tok[cached + i] = Int32(sequence[cached + i])
            }
            var draftSlice: [Int] = []
            draftSlice.reserveCapacity(takeDraft)
            for (i, token) in guesses.prefix(takeDraft).enumerated() {
                tok[cached + decidedCount + i] = Int32(token)
                draftSlice.append(token)
            }

            st[0] = Int32(cached + rows - 1)
            st[1] = 0
            st[2] = Int32(prompt.count)
            st[3] = Int32(limit)
            st[4] = Int32(cfg.eos)
            st[5] = Int32(firstBanned ?? -1)

            let firstPredictRow = decidedCount - 1
            guard let cb = gpu.queue.makeCommandBuffer() else { throw EngineError.noGPU }
            let pass = try Pass(cb)
            encodeEmbedding(pass, rows: rows)
            encodeVerifyBlock(pass, rows: rows, firstPredictRow: firstPredictRow, S: T3)
            pass.end()
            cb.commit()
            cb.waitUntilCompleted()
            if let error = cb.error { throw error }

            var matchedAll = true
            for r in firstPredictRow..<rows {
                let predIdx = r - firstPredictRow
                let predicted = Int(vTok[predIdx])
                let score = vLp[predIdx]
                let draftIdx = predIdx
                scores.append(score)
                if predicted == cfg.eos {
                    let ids = Array(sequence.dropFirst(prompt.count))
                    let steps = prompt.count + ids.count
                    return (ids, scores, steps, true, false)
                }
                sequence.append(predicted)
                if sequence.count >= limit {
                    let ids = Array(sequence.dropFirst(prompt.count))
                    let hitCap = !ids.isEmpty && limit == maxLen
                    let steps = prompt.count + ids.count - 1
                    return (ids, scores, steps, false, hitCap)
                }
                if draftIdx < takeDraft {
                    if predicted != draftSlice[draftIdx] {
                        cached += r + 1
                        if draftIdx > 0 {
                            consecutiveMismatches = 0
                            // Keep checking past a single-token substitution (matching Core ML's draftedDecode).
                            guesses = guesses.dropFirst(draftIdx + 1)
                        } else {
                            consecutiveMismatches += 1
                            // If a 1-token insertion/substitution shifted the draft, try realigning once;
                            // otherwise drop out to the fast pipelined 1-token tail loop.
                            if consecutiveMismatches == 1,
                               let nextOffset = guesses.dropFirst().prefix(3).firstIndex(of: predicted)
                            {
                                guesses = guesses[guesses.index(after: nextOffset)...]
                            } else if consecutiveMismatches == 1 {
                                guesses = guesses.dropFirst()
                            } else {
                                guesses = []
                            }
                        }
                        matchedAll = false
                        break
                    }
                }
            }
            if matchedAll {
                consecutiveMismatches = 0
                cached += rows
                guesses = guesses.dropFirst(takeDraft)
                // Row `rows - 1` already predicted the bonus token `sequence.last`; advance `guesses` past it
                // so the next block feeds `[bonus, draft[takeDraft + 1], ...]` instead of duplicating `bonus`.
                if let bonus = sequence.last, !guesses.isEmpty {
                    if guesses.first == bonus {
                        guesses = guesses.dropFirst()
                    } else if let nextOffset = guesses.dropFirst().prefix(3).firstIndex(of: bonus) {
                        guesses = guesses[guesses.index(after: nextOffset)...]
                    } else {
                        guesses = guesses.dropFirst()
                    }
                }
            }
        }

        // Tail handoff: feed remaining uncached decided token(s) into the existing pipelined 8-step loop.
        let remainingNew = limit - sequence.count
        guard remainingNew > 0 else {
            let ids = Array(sequence.dropFirst(prompt.count))
            let hitCap = !ids.isEmpty && limit == maxLen
            let steps = prompt.count + ids.count - 1
            return (ids, scores, steps, false, hitCap)
        }
        let tailRows = sequence.count - cached
        for i in 0..<tailRows {
            tok[cached + i] = Int32(sequence[cached + i])
        }
        st[0] = Int32(sequence.count - 1)
        st[1] = 0
        st[2] = Int32(prompt.count)
        st[3] = Int32(limit)
        st[4] = Int32(cfg.eos)
        st[5] = Int32(firstBanned ?? -1)

        // Fuse `encodeEmbedding` into the first tail `cbStep` to avoid a standalone embedding command buffer.
        initIndirectArgs(idle: false)
        var encodedSteps = 0
        var inflight: [MTLCommandBuffer] = []
        defer { for c in inflight { c.waitUntilCompleted() } }
        while encodedSteps < remainingNew && st[1] == 0 {
            while inflight.count >= 2 {
                let done = inflight.removeFirst()
                done.waitUntilCompleted()
                if let error = done.error { throw error }
            }
            if st[1] != 0 { break }
            let n = min(8, remainingNew - encodedSteps)
            guard let cbStep = gpu.queue.makeCommandBuffer() else { throw EngineError.noGPU }
            let stepPass = try Pass(cbStep)
            if encodedSteps == 0 {
                encodeEmbedding(stepPass, rows: tailRows)
            }
            encodeSteps(stepPass, count: n, S: T3, firstRows: encodedSteps == 0 ? tailRows : 1)
            stepPass.end()
            cbStep.commit()
            inflight.append(cbStep)
            encodedSteps += n
        }
        for c in inflight {
            c.waitUntilCompleted()
            if let error = c.error { throw error }
        }
        let tailStart = sequence.count
        let count = min(Int(st[0]) + 2, limit)
        var tailIds = tailStart < count ? (tailStart..<count).map { Int(tok[$0]) } : []
        let tailScores = tailStart < count ? (tailStart..<count).map { lp[$0] } : []
        let ended = tailIds.last == cfg.eos
        if ended { tailIds.removeLast() }
        let ids = Array(sequence.dropFirst(prompt.count)) + tailIds
        scores.append(contentsOf: tailScores)
        let hitCap = !ended && !ids.isEmpty && limit == maxLen
        let steps = prompt.count + ids.count - (ended ? 0 : 1)
        return (ids, scores, steps, ended, hitCap)
    }

    /// Runs all decoder layers for `rows` tokens (`2...maxRows`) + multi-row LM head and `dec_verify_reduce`
    /// only for the rows that actually predict tokens (`firstPredictRow..<rows`).
    private func encodeVerifyBlock(_ pass: Pass, rows: Int, firstPredictRow: Int, S: Int) {
        let dc = cfg.decoder
        let DD = dc.dim
        let qkvN = (dc.heads + 2 * dc.kv_heads) * dc.head_dim
        var sBytes = Int32(S)
        var eps = Float(dc.eps)
        var maxT3Bytes = Int32(maxT3)
        var M = Int32(rows)
        let headRows = rows - firstPredictRow
        let headPerGroup = headRows > 1 ? dec.head.multiPerGroup : dec.head.perGroup
        var numHeadMultiPairs = Int32((dc.vocab + headPerGroup - 1) / headPerGroup)
        let selfAttnSize = MTLSize(width: dec.selfAttnThreads, height: 1, depth: 1)
        let crossAttnSize = MTLSize(width: dec.crossAttnThreads, height: 1, depth: 1)
        let heads = MTLSize(width: dc.heads, height: rows, depth: 1)
        var bound = BoundState()
        for (li, l) in dec.layers.enumerated() {
            if skipDecLayers.contains(li) { continue }
            gemv(
                pass, "gemv qkv (norm)", l.qkv, x: xd, out: dqkv, N: qkvN, K: DD, rows: rows, norm: l.inputNorm,
                bound: &bound)
            var e = pass.begin("dec_prep")
            e.setComputePipelineState(dec.prep)
            bound.bind(e, dqkv, offset: 0, index: 0)
            bound.bind(e, model.buffer, offset: l.qNorm, index: 1)
            bound.bind(e, model.buffer, offset: l.kNorm, index: 2)
            bound.bind(e, decCosSin, offset: 0, index: 3)
            bound.bind(e, cacheK, offset: l.cache, index: 4)
            bound.bind(e, cacheV, offset: l.cache, index: 5)
            bound.bind(e, state, offset: 0, index: 6)
            bound.bytes(e, &eps, length: 4, index: 7)
            bound.bytes(e, &M, length: 4, index: 8)
            e.dispatchThreadgroups(
                MTLSize(width: dc.heads + dc.kv_heads, height: rows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            e = pass.begin("dec_self_attn")
            e.setComputePipelineState(dec.selfAttn)
            bound.bind(e, dqkv, offset: 0, index: 0)
            bound.bind(e, cacheK, offset: l.cache, index: 1)
            bound.bind(e, cacheV, offset: l.cache, index: 2)
            bound.bind(e, dah, offset: 0, index: 3)
            bound.bind(e, state, offset: 0, index: 4)
            bound.bytes(e, &M, length: 4, index: 5)
            e.dispatchThreadgroups(heads, threadsPerThreadgroup: selfAttnSize)
            gemv(pass, "gemv self.o", l.selfO, x: dah, out: xd, N: DD, K: DD, rows: rows, bound: &bound)
            gemv(
                pass, "gemv cross.q (norm)", l.crossQ, x: xd, out: dq, N: DD, K: DD, rows: rows, norm: l.crossNorm,
                bound: &bound)
            e = pass.begin("dec_cross_attn")
            e.setComputePipelineState(dec.crossAttn)
            bound.bind(e, dq, offset: 0, index: 0)
            bound.bind(e, model.buffer, offset: l.crossQNorm, index: 1)
            bound.bind(e, crossKV, offset: l.crossKV, index: 2)
            bound.bind(e, dah, offset: 0, index: 3)
            bound.bind(e, state, offset: 0, index: 4)
            bound.bytes(e, &sBytes, length: 4, index: 5)
            bound.bytes(e, &eps, length: 4, index: 6)
            bound.bytes(e, &maxT3Bytes, length: 4, index: 7)
            e.dispatchThreadgroups(heads, threadsPerThreadgroup: crossAttnSize)
            gemv(pass, "gemv cross.o", l.crossO, x: dah, out: xd, N: DD, K: DD, rows: rows, bound: &bound)
            gemv(
                pass, "gemv gate-up (norm)", l.gateUp, x: xd, out: dh, N: dc.ffn, K: DD, rows: rows, norm: l.mlpNorm,
                bound: &bound)
            gemv(pass, "gemv down", l.down, x: dh, out: xd, N: DD, K: dc.ffn, rows: rows, bound: &bound)
        }
        gemv(
            pass, "gemv head (verify)", dec.head, x: xd, xOffset: firstPredictRow * DD * 4, out: logits, N: dc.vocab,
            K: DD, rows: headRows, norm: dec.finalNorm, bound: &bound)
        let e = pass.begin("dec_verify_reduce")
        e.setComputePipelineState(dec.verifyReduce)
        bound.bind(e, logits, offset: 0, index: 0)
        bound.bind(e, verifyTokens, offset: 0, index: 1)
        bound.bind(e, verifyLogProbs, offset: 0, index: 2)
        bound.bytes(e, &numHeadMultiPairs, length: 4, index: 3)
        e.dispatchThreadgroups(
            MTLSize(width: headRows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    /// The timing heads of the last window encoded with `timed`, once its command buffer completed: CTC logits
    /// `[T3, classes]` and word boundary logits `[T, 2]`, both float32 in shared memory.
    public func headLogits() throws -> (ctc: UnsafePointer<Float>, classes: Int, boundary: UnsafePointer<Float>) {
        guard let heads else { throw EngineError.badModel("this export has no word timestamp heads") }
        if let timing = pendingTiming {
            guard let command = gpu.queue.makeCommandBuffer() else { throw EngineError.noGPU }
            let pass = try Pass(command)
            heads.encode(pass, T: timing.frames, T3: timing.rows, mel: melBuf, melStats: melStats)
            pass.end()
            command.commit()
            command.waitUntilCompleted()
            if let error = command.error { throw error }
            pendingTiming = nil
        }
        return (
            UnsafePointer(heads.logits.contents().assumingMemoryBound(to: Float.self)), heads.config.classes,
            UnsafePointer(heads.bounds.contents().assumingMemoryBound(to: Float.self))
        )
    }

    enum Epi: Int32 {
        case store = 0
        case swiglu = 1
        case glu = 2
        case silu = 3
        case residual = 4
        case float = 5
        case argmax = 6
    }

    private func w(_ name: String) -> (MTLBuffer, Int) { (model.buffer, model.offset(name)) }

    /// Tile for the sequence matrix multiply (rows, columns, simdgroups), tuned across M3 Ultra, M4 Pro, M5 Pro,
    /// M5 Max, and M5 Ultra via `gemmbench` (fp16 and native Metal 4 int8).
    /// (768, 2304) and (768, 768) unpaired are the residual multiplies. They must never get 16x32/4 or 32x16/4: on
    /// some GPUs those tiles' simdgroups hold overlapping parts of the output, so the residual epilogue adds those
    /// elements twice and the two adds race (#7). `gemmbench residual` lists the tiles that do it on a GPU, and
    /// `gemmbench` leaves them out of a residual shape's ranking.
    static func gemmTile(
        profile: GPUProfile = .apple9Compact, isQ8: Bool = false, M: Int, N: Int, K: Int, paired: Bool
    ) -> (Int, Int, Int) {
        switch profile {
        case .apple10Wide:
            if isQ8 {
                switch (N, K, paired) {
                case (3840, 1280, true): return M <= 110 ? (32, 16, 4) : (64, 32, 4)
                case (1280, 3840, false): return (32, 32, 4)
                case (3840, 1280, false): return M <= 110 ? (16, 32, 4) : (64, 32, 4)
                case (1280, 1280, true): return (32, 16, 4)
                case (1280, 1280, false): return M <= 110 ? (16, 32, 2) : (16, 64, 4)
                case (2304, 768, true): return M <= 50 ? (32, 16, 4) : M <= 110 ? (32, 16, 4) : (64, 32, 4)
                case (768, 2304, false): return (32, 32, 4)
                case (2304, 768, false): return M <= 110 ? (16, 32, 4) : (64, 32, 4)
                case (768, 768, true): return M <= 110 ? (32, 16, 4) : (32, 16, 4)
                case (768, 768, false): return M <= 110 ? (16, 32, 2) : (16, 64, 4)
                default: break
                }
            }
            switch (N, K, paired) {
            case (256, 256, false): return M <= 2000 ? (16, 32, 4) : (32, 64, 4)
            case (768, 4096, false): return M <= 110 ? (16, 64, 4) : (32, 32, 4)
            case (2304, 768, true): return M <= 50 ? (16, 32, 2) : M <= 110 ? (32, 32, 4) : (64, 64, 8)
            case (768, 2304, false): return M <= 110 ? (16, 64, 4) : (32, 32, 4)
            case (2304, 768, false): return M <= 50 ? (16, 32, 2) : M <= 110 ? (32, 32, 4) : (64, 64, 8)
            case (768, 768, true): return M <= 110 ? (16, 32, 2) : (32, 32, 4)
            case (768, 768, false): return M <= 110 ? (16, 32, 2) : (32, 32, 4)
            case (2048, 768, false): return M <= 110 ? (32, 32, 4) : (64, 64, 8)
            case (8192, 768, false): return M <= 50 ? (32, 16, 4) : M <= 110 ? (32, 32, 4) : (64, 128, 4)
            default: return (16, 32, 2)
            }

        case .apple10Compact:
            if isQ8 {
                switch (N, K, paired) {
                case (2304, 768, true): return M <= 50 ? (16, 32, 2) : M <= 110 ? (32, 32, 2) : (16, 128, 4)
                case (768, 2304, false): return M <= 110 ? (16, 32, 2) : (32, 64, 2)
                case (2304, 768, false): return M <= 50 ? (16, 32, 4) : (16, 128, 4)
                case (768, 768, true): return M <= 50 ? (16, 32, 4) : M <= 110 ? (16, 32, 2) : (32, 64, 2)
                case (768, 768, false): return M <= 110 ? (32, 32, 4) : (16, 64, 2)
                default: break
                }
            }
            // fp16: the tiles tuned on an M5 Pro before #11. Same speed as #11's table there, and they keep the
            // transcripts unchanged. Every tile here has a gemm_q8 instantiation, for the int8 shapes not listed above.
            switch (N, K, paired) {
            case (256, 256, false): return (32, 32, 2)
            case (768, 4096, false): return M <= 250 ? (64, 64, 8) : (32, 64, 2)
            case (2304, 768, true):
                return M <= 50
                    ? (32, 32, 4)
                    : M <= 110 ? (16, 32, 1) : M <= 190 ? (32, 32, 1) : M <= 250 ? (32, 64, 2) : (32, 32, 1)
            case (768, 2304, false): return M <= 250 ? (64, 64, 8) : (32, 64, 2)
            case (2304, 768, false):
                return M <= 110 ? (16, 32, 1) : M <= 190 ? (32, 32, 1) : M <= 250 ? (16, 32, 1) : (32, 64, 2)
            case (768, 768, true): return M <= 190 ? (32, 32, 4) : M <= 250 ? (64, 32, 4) : (32, 64, 2)
            case (768, 768, false): return M <= 190 ? (32, 32, 4) : M <= 250 ? (64, 64, 8) : (32, 64, 2)
            case (2048, 768, false):
                return M <= 50
                    ? (32, 32, 4)
                    : M <= 110 ? (16, 32, 1) : M <= 190 ? (32, 32, 1) : M <= 250 ? (16, 64, 2) : (32, 64, 2)
            case (8192, 768, false):
                return M <= 50
                    ? (64, 64, 8)
                    : M <= 110 ? (16, 32, 1) : M <= 190 ? (32, 64, 2) : M <= 250 ? (32, 32, 1) : (32, 64, 2)
            default: return (32, 64, 2)
            }

        case .apple9Wide:
            if isQ8 {
                switch (N, K, paired) {
                case (2304, 768, true): return M <= 50 ? (16, 32, 4) : M <= 110 ? (8, 64, 4) : (8, 32, 2)
                case (768, 2304, false): return (8, 32, 2)
                case (2304, 768, false): return M <= 110 ? (16, 32, 4) : (16, 64, 4)
                case (768, 768, true): return M <= 110 ? (8, 32, 2) : (16, 32, 4)
                case (768, 768, false): return (8, 32, 2)
                default: break
                }
            }
            switch (N, K, paired) {
            case (256, 256, false): return M <= 2000 ? (16, 32, 4) : (16, 64, 4)
            case (768, 4096, false): return M <= 50 ? (16, 32, 4) : M <= 110 ? (8, 32, 2) : (16, 32, 4)
            case (2304, 768, true): return M <= 50 ? (16, 32, 4) : M <= 110 ? (8, 32, 2) : (8, 32, 2)
            case (768, 2304, false): return (8, 32, 2)
            case (2304, 768, false): return M <= 50 ? (16, 32, 4) : M <= 110 ? (8, 64, 4) : (16, 64, 2)
            case (768, 768, true): return M <= 50 ? (16, 32, 4) : M <= 110 ? (8, 32, 2) : (16, 32, 4)
            case (768, 768, false): return M <= 110 ? (8, 32, 2) : M <= 190 ? (8, 64, 4) : (32, 32, 4)
            case (2048, 768, false): return M <= 110 ? (8, 64, 4) : (16, 64, 4)
            case (8192, 768, false): return M <= 50 ? (16, 32, 2) : (16, 32, 2)
            default: return (16, 32, 2)
            }

        case .apple9Compact:
            switch (N, K, paired) {
            case (256, 256, false): return M <= 2000 ? (32, 64, 2) : (64, 64, 8)
            case (768, 4096, false): return (16, 64, 4)
            case (2304, 768, true): return (16, 32, 2)
            case (768, 2304, false): return M <= 50 ? (8, 64, 4) : (16, 32, 2)
            case (2304, 768, false): return (16, 32, 2)
            case (768, 768, true): return M <= 50 ? (8, 64, 4) : M <= 110 ? (16, 32, 2) : (16, 64, 4)
            case (768, 768, false): return M <= 50 ? (8, 32, 2) : M <= 110 ? (16, 32, 2) : (16, 64, 4)
            case (2048, 768, false): return M <= 80 ? (16, 32, 2) : M <= 160 ? (16, 64, 4) : (32, 32, 4)
            case (8192, 768, false): return M <= 50 ? (8, 64, 2) : (16, 32, 1)
            default: return (16, 32, 2)
            }
        }
    }

    /// Split-K configuration when splitting K beats single-pass GEMM (uses dead `sub0` scratch; never for crossKV).
    private static func gemmSplitK(
        profile: GPUProfile, isQ8: Bool, M: Int, N: Int, K: Int, epi: Epi
    ) -> (tm: Int, tn: Int, sgs: Int, sk: Int)? {
        switch profile {
        case .apple10Wide:
            switch (N, K, epi) {
            case (768, 4096, .float):
                if M <= 110 { return (16, 32, 2, 4) }
                if M <= 450 { return (16, 64, 2, 4) }
                return nil
            case (2304, 768, .swiglu):
                if isQ8 {
                    if M <= 50 { return (8, 32, 2, 2) }
                    return nil
                } else {
                    if M <= 50 { return (16, 64, 4, 4) }
                    if M <= 110 { return (32, 32, 2, 2) }
                    return nil
                }
            case (768, 2304, .residual):
                if M <= 50 { return (8, 32, 2, 2) }
                if M <= 110 { return (16, 32, 2, 4) }
                if M <= 450 { return isQ8 ? (16, 64, 4, 2) : (16, 64, 2, 4) }
                return nil
            case (2304, 768, .store):
                if isQ8 && M <= 50 { return (8, 32, 2, 2) }
                return nil
            case (768, 768, .glu):
                if M <= 50 { return (8, 32, 2, 2) }
                if M <= 110 { return (16, 32, 2, 4) }
                if !isQ8 && M <= 450 { return (16, 64, 4, 2) }
                return nil
            case (768, 768, .residual):
                if M <= 50 { return (16, 64, 4, 4) }
                if M <= 110 { return (16, 32, 2, 4) }
                return nil
            default:
                return nil
            }

        case .apple10Compact:
            if !isQ8 {
                // fp16: main's M5 Pro split-K. Preserve baseline SK counts per bucket so K-reduction rounding matches main on transcripts and word timestamps.
                switch (N, K, epi) {
                case (768, 4096, .float):
                    if M <= 50 { return (16, 32, 1, 4) }
                    if M <= 110 { return (16, 32, 1, 2) }
                    if M <= 190 { return (16, 32, 1, 4) }
                    return nil
                case (768, 2304, .residual):
                    if M <= 160 { return (16, 32, 1, 4) }
                    return nil
                case (768, 768, .glu):
                    if M <= 50 { return (16, 32, 1, 4) }
                    if M <= 110 { return (16, 32, 1, 2) }
                    return nil
                default:
                    return nil
                }
            }
            // int8 encoder, from #11's M5 Pro measurements.
            switch (N, K, epi) {
            case (768, 2304, .residual):
                if M <= 50 { return (8, 32, 2, 2) }
                if M <= 110 { return (16, 64, 2, 4) }
                return nil
            case (768, 768, .glu):
                if M <= 110 { return (16, 64, 4, 2) }
                return nil
            case (768, 768, .residual):
                if M <= 50 { return (16, 32, 2, 4) }
                if M <= 110 { return (16, 64, 4, 2) }
                return nil
            default:
                return nil
            }

        case .apple9Wide:
            switch (N, K, epi) {
            case (768, 4096, .float):
                if M <= 50 { return (16, 32, 2, 4) }
                if M <= 110 { return (8, 32, 2, 4) }
                if M <= 450 { return (16, 32, 2, 2) }
                return nil
            case (2304, 768, .swiglu):
                if M <= 50 { return isQ8 ? (8, 32, 2, 2) : (16, 64, 4, 4) }
                return nil
            case (768, 2304, .residual):
                if M <= 110 { return (8, 32, 2, 4) }
                if M <= 450 { return (16, 32, 2, 2) }
                return nil
            case (2304, 768, .store):
                if M <= 50 { return (16, 32, 2, 4) }
                return nil
            case (768, 768, .glu):
                if M <= 50 { return isQ8 ? (16, 64, 4, 4) : (16, 32, 1, 4) }
                if M <= 110 { return (8, 32, 2, 4) }
                return nil
            case (768, 768, .residual):
                if M <= 110 { return (8, 32, 2, 4) }
                return nil
            default:
                return nil
            }

        case .apple9Compact:
            switch (N, K, epi) {
            case (768, 4096, .float):
                if M <= 50 { return (16, 64, 4, 4) }
                if M <= 450 { return (16, 32, 2, 4) }
                return nil
            case (2304, 768, .swiglu):
                if M <= 50 { return isQ8 ? (8, 32, 2, 2) : (8, 64, 2, 4) }
                return nil
            case (768, 2304, .residual):
                if M <= 50 { return (8, 32, 2, 4) }
                if M <= 110 { return (16, 32, 2, 4) }
                if M <= 450 { return (16, 32, 2, 2) }
                return nil
            case (768, 768, .glu):
                if M <= 50 { return (8, 32, 2, 4) }
                if M <= 110 { return isQ8 ? (16, 32, 2, 4) : (16, 32, 2, 2) }
                return nil
            case (768, 768, .residual):
                if M <= 50 { return (8, 32, 2, 4) }
                return nil
            default:
                return nil
            }
        }
    }

    func gemm(
        _ pass: Pass, _ label: String, x: (MTLBuffer, Int), mat: GemmMat, out: (MTLBuffer, Int),
        M: Int, N: Int, K: Int, scale: Float = 1
    ) {
        var params = (Int32(M), Int32(N), Int32(K), scale)
        if let input = mat.packedInput {
            let encoder = pass.begin("expand encoder weights")
            encoder.setComputePipelineState(input.pipeline)
            encoder.setBuffer(model.buffer, offset: input.weights, index: 0)
            encoder.setBuffer(model.buffer, offset: input.scales, index: 1)
            encoder.setBuffer(mat.wBuf, offset: 0, index: 2)
            encoder.dispatchThreads(
                MTLSize(width: input.blocks, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        switch mat.pick(M) {
        case .splitK(let pSplit, let pRed, let tm, let tn, let sgs, let sk):
            var e = pass.begin(label)
            e.setComputePipelineState(pSplit)
            e.setBuffer(x.0, offset: x.1, index: 0)
            e.setBuffer(mat.wBuf, offset: mat.w, index: 1)
            e.setBuffer(sub0, offset: 0, index: 2)
            e.setBytes(&params, length: 16, index: 3)
            e.dispatchThreadgroups(
                MTLSize(width: (N + tn - 1) / tn, height: (M + tm - 1) / tm, depth: sk),
                threadsPerThreadgroup: MTLSize(width: 32 * sgs, height: 1, depth: 1))
            e = pass.begin(label)
            e.setComputePipelineState(pRed)
            e.setBuffer(sub0, offset: 0, index: 0)
            e.setBuffer(model.buffer, offset: mat.b, index: 1)
            e.setBuffer(out.0, offset: out.1, index: 2)
            e.setBytes(&params, length: 16, index: 3)
            e.setBuffer(model.buffer, offset: mat.s >= 0 ? mat.s : 0, index: 4)
            e.dispatchThreads(
                MTLSize(width: N / 4, height: M, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        case .single(let p, let tm, let tn, let sgs):
            let e = pass.begin(label)
            e.setComputePipelineState(p)
            e.setBuffer(x.0, offset: x.1, index: 0)
            e.setBuffer(mat.wBuf, offset: mat.w, index: 1)
            e.setBuffer(model.buffer, offset: mat.b, index: 2)
            e.setBuffer(out.0, offset: out.1, index: 3)
            e.setBytes(&params, length: 16, index: 4)
            if mat.s >= 0 { e.setBuffer(model.buffer, offset: mat.s, index: 5) }
            e.dispatchThreadgroups(
                MTLSize(width: (N + tn - 1) / tn, height: (M + tm - 1) / tm, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32 * sgs, height: 1, depth: 1))
        }
    }

    struct BoundState {
        var bufs = [ObjectIdentifier?](repeating: nil, count: 10)
        var offs = [Int](repeating: -1, count: 10)
        mutating func bind(_ e: MTLComputeCommandEncoder, _ buf: MTLBuffer, offset: Int, index: Int) {
            let id = ObjectIdentifier(buf)
            if bufs[index] == id {
                if offs[index] != offset {
                    e.setBufferOffset(offset, index: index)
                    offs[index] = offset
                }
            } else {
                e.setBuffer(buf, offset: offset, index: index)
                bufs[index] = id
                offs[index] = offset
            }
        }
        mutating func bytes(_ e: MTLComputeCommandEncoder, _ ptr: UnsafeRawPointer, length: Int, index: Int) {
            e.setBytes(ptr, length: length, index: index)
            bufs[index] = nil
            offs[index] = -1
        }
        mutating func reset() {
            for i in 0..<10 {
                bufs[i] = nil
                offs[i] = -1
            }
        }
    }

    /// y = W x for `rows` consecutive rows of x (row stride K) into rows of y (stride N). norm: offset of the RMSNorm
    /// weight in front of this matrix (for the pipelines built with NORM). xOffset: byte offset of the first row.
    func gemv(
        _ pass: Pass, _ label: String, _ w: Mat, x: MTLBuffer, xOffset: Int = 0, out: MTLBuffer, N: Int, K: Int,
        rows: Int, norm: Int = 0, indirectSlot: Int = -1, stateBuf: MTLBuffer? = nil, bound: inout BoundState
    ) {
        let e = pass.begin(label)
        let multi = rows > 1
        e.setComputePipelineState(multi ? w.multiRow : w.pipeline)
        bound.bind(e, w.wBuf, offset: w.q, index: 0)
        bound.bind(e, x, offset: xOffset, index: 1)
        bound.bind(e, w.wBuf, offset: w.s, index: 2)
        bound.bind(e, out, offset: 0, index: 3)
        var params = (Int32(N), Int32(K), Int32(rows), Float(1), Float(cfg.decoder.eps))
        bound.bytes(e, &params, length: 20, index: 4)
        bound.bind(e, stateBuf ?? state, offset: 0, index: 5)
        bound.bind(e, model.buffer, offset: norm, index: 6)
        e.setThreadgroupMemoryLength(multi ? 16 : w.tgBytes, index: 0)
        let th = multi ? w.multiThreads : w.threads
        if indirectSlot >= 0 && !multi {
            e.dispatchThreadgroups(
                indirectBuffer: indirectArgs, indirectBufferOffset: indirectSlot * 12,
                threadsPerThreadgroup: MTLSize(width: th, height: 1, depth: 1))
        } else {
            let pg = multi ? w.multiPerGroup : w.perGroup
            e.dispatchThreadgroups(
                MTLSize(width: (N + pg - 1) / pg, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: th, height: 1, depth: 1))
        }
    }

    func rmsnorm(_ pass: Pass, x xin: MTLBuffer, wOff: Int, y: MTLBuffer, rows: Int, D: Int, eps: Double) {
        let e = pass.begin("enc rmsnorm")
        e.setComputePipelineState(encRefs.rmsnorm)
        e.setBuffer(xin, offset: 0, index: 0)
        e.setBuffer(model.buffer, offset: wOff, index: 1)
        e.setBuffer(y, offset: 0, index: 2)
        var params = (Int32(D), Float(eps))
        e.setBytes(&params, length: 8, index: 3)
        e.dispatchThreadgroups(
            MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    }

    func normRope(
        _ pass: Pass, buf: (MTLBuffer, Int), rows: Int, rowStride: Int, qHeads: Int,
        kHeads: Int, qOff: Int, kOff: Int, qwOff: Int, kwOff: Int, rope: Bool, eps: Double
    ) {
        let nsg = 4
        let e = pass.begin("qk_norm_rope")
        e.setComputePipelineState(encRefs.qkNormRope)
        e.setBuffer(buf.0, offset: buf.1, index: 0)
        e.setBuffer(model.buffer, offset: qwOff, index: 1)
        e.setBuffer(model.buffer, offset: kwOff, index: 2)
        e.setBuffer(encCosSin, offset: 0, index: 3)
        var params = (
            Int32(rowStride), Int32(qHeads), Int32(kHeads), Int32(qOff), Int32(kOff), Int32(0), Int32(rope ? 1 : 0),
            Float(eps)
        )
        e.setBytes(&params, length: 32, index: 4)
        e.dispatchThreadgroups(
            MTLSize(width: rows, height: (qHeads + kHeads + nsg - 1) / nsg, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32 * nsg, height: 1, depth: 1))
    }

    /// Log-mel frames of `audio` into `mel`, and their per-bin (mean, inverse std) into `stats`.
    func encodeMel(
        _ pass: Pass, samples: Int, T: Int, audio audioBuf: MTLBuffer, mel melBuf: MTLBuffer, stats melStats: MTLBuffer
    ) {
        var e = pass.begin("mel")
        e.setComputePipelineState(encRefs.melFrames)
        e.setBuffer(audioBuf, offset: 0, index: 0)
        e.setBuffer(model.buffer, offset: encRefs.melWindow, index: 1)
        e.setBuffer(melTw, offset: 0, index: 2)
        e.setBuffer(model.buffer, offset: encRefs.melFilters, index: 3)
        e.setBuffer(melBinRange, offset: 0, index: 4)
        e.setBuffer(melBuf, offset: 0, index: 5)
        var nt = SIMD2<Int32>(Int32(samples), Int32(T))
        var pg = SIMD2<Float>(Float(cfg.mel.preemphasis), Float(cfg.mel.log_guard))
        e.setBytes(&nt, length: 8, index: 6)
        e.setBytes(&pg, length: 8, index: 7)
        e.dispatchThreadgroups(
            MTLSize(width: (T + 3) / 4, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        e = pass.begin("mel")
        e.setComputePipelineState(encRefs.melStats)
        e.setBuffer(melBuf, offset: 0, index: 0)
        e.setBuffer(melStats, offset: 0, index: 1)
        var tFrames = Int32(T)
        var normEps = Float(cfg.mel.norm_eps)
        e.setBytes(&tFrames, length: 4, index: 2)
        e.setBytes(&normEps, length: 4, index: 3)
        e.dispatchThreadgroups(
            MTLSize(width: 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    /// The encoder on the GPU: melBuf and melStats in, `enc` out.
    func encodeEncoder(_ pass: Pass, T: Int, T1: Int, T2: Int, T3: Int, heads: AlignmentHeads? = nil) {
        let c = cfg.encoder
        let D = c.dim
        let F = c.ffn
        // subsampler
        var e = pass.begin("sub_conv0")
        e.setComputePipelineState(encRefs.subConv0)
        e.setBuffer(melBuf, offset: 0, index: 0)
        e.setBuffer(convW, offset: encRefs.subConv0W, index: 1)
        e.setBuffer(model.buffer, offset: encRefs.subConv0B, index: 2)
        e.setBuffer(sub0, offset: 0, index: 3)
        var d2 = SIMD2<Int32>(Int32(T), Int32(T1))
        e.setBytes(&d2, length: 8, index: 4)
        e.setBuffer(melStats, offset: 0, index: 5)
        e.dispatchThreadgroups(
            MTLSize(width: 1, height: 16, depth: T1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        func dw(_ input: MTLBuffer, _ output: MTLBuffer, Ti: Int, To: Int, Fi: Int, wOff: Int, bOff: Int) {
            e = pass.begin("sub_dw")
            e.setComputePipelineState(encRefs.subDw)
            e.setBuffer(input, offset: 0, index: 0)
            e.setBuffer(convW, offset: wOff, index: 1)
            e.setBuffer(model.buffer, offset: bOff, index: 2)
            e.setBuffer(output, offset: 0, index: 3)
            var d3 = SIMD3<Int32>(Int32(Ti), Int32(To), Int32(Fi))
            e.setBytes(&d3, length: 16, index: 4)
            e.dispatchThreadgroups(
                MTLSize(width: 1, height: (Fi / 2) / 4, depth: To),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        dw(sub0, sub1, Ti: T1, To: T2, Fi: 64, wOff: encRefs.subDw1W, bOff: encRefs.subDw1B)
        gemm(pass, "gemm silu 256x256", x: (sub1, 0), mat: encRefs.subPw1, out: (sub1p, 0), M: T2 * 32, N: 256, K: 256)
        dw(sub1p, sub2, Ti: T2, To: T3, Fi: 32, wOff: encRefs.subDw2W, bOff: encRefs.subDw2B)
        gemm(pass, "gemm silu 256x256", x: (sub2, 0), mat: encRefs.subPw2, out: (sub2p, 0), M: T3 * 16, N: 256, K: 256)
        gemm(pass, "gemm float \(D)x4096", x: (sub2p, 0), mat: encRefs.subOut, out: (x, 0), M: T3, N: D, K: 4096)

        var tBytes = Int32(T3)
        for (i, l) in encRefs.layers.enumerated() {
            if skipEncLayers.contains(i) {
                heads?.capture(pass, layer: i, x: x, rows: T3)
                continue
            }
            // feed-forward 1 (half step)
            rmsnorm(pass, x: x, wOff: l.normFF1, y: xn, rows: T3, D: D, eps: c.eps)
            gemm(pass, "gemm swiglu \(F)x\(D)", x: (xn, 0), mat: l.ff1Gu, out: (h, 0), M: T3, N: F, K: D)
            gemm(pass, "gemm residual \(D)x\(F)", x: (h, 0), mat: l.ff1Down, out: (x, 0), M: T3, N: D, K: F, scale: 0.5)
            // self-attention
            rmsnorm(pass, x: x, wOff: l.normSelfAtt, y: xn, rows: T3, D: D, eps: c.eps)
            gemm(pass, "gemm store \(3 * D)x\(D)", x: (xn, 0), mat: l.attnQkv, out: (qkv, 0), M: T3, N: 3 * D, K: D)
            normRope(
                pass, buf: (qkv, 0), rows: T3, rowStride: 3 * D, qHeads: c.heads, kHeads: c.heads, qOff: 0, kOff: D,
                qwOff: l.attnQn, kwOff: l.attnKn, rope: true, eps: c.eps)
            e = pass.begin("attn_enc")
            e.setComputePipelineState(encRefs.attnEnc)
            e.setBuffer(qkv, offset: 0, index: 0)
            e.setBuffer(ah, offset: 0, index: 1)
            e.setBytes(&tBytes, length: 4, index: 2)
            e.dispatchThreadgroups(
                MTLSize(width: (T3 + 31) / 32, height: c.heads, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            gemm(pass, "gemm residual \(D)x\(D)", x: (ah, 0), mat: l.attnO, out: (x, 0), M: T3, N: D, K: D)
            // convolution module
            rmsnorm(pass, x: x, wOff: l.normConv, y: xn, rows: T3, D: D, eps: c.eps)
            gemm(pass, "gemm glu \(D)x\(D)", x: (xn, 0), mat: l.convPw1, out: (g, 0), M: T3, N: D, K: D)
            e = pass.begin("dwconv_silu")
            e.setComputePipelineState(encRefs.dwconvSilu)
            e.setBuffer(g, offset: 0, index: 0)
            e.setBuffer(convW, offset: l.convDwW, index: 1)
            e.setBuffer(model.buffer, offset: l.convDwB, index: 2)
            e.setBuffer(g2, offset: 0, index: 3)
            e.setBytes(&tBytes, length: 4, index: 4)
            e.dispatchThreadgroups(
                MTLSize(width: D / 256, height: (T3 + 3) / 4, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            gemm(pass, "gemm residual \(D)x\(D)", x: (g2, 0), mat: l.convPw2, out: (x, 0), M: T3, N: D, K: D)
            // feed-forward 2 (half step)
            rmsnorm(pass, x: x, wOff: l.normFF2, y: xn, rows: T3, D: D, eps: c.eps)
            gemm(pass, "gemm swiglu \(F)x\(D)", x: (xn, 0), mat: l.ff2Gu, out: (h, 0), M: T3, N: F, K: D)
            gemm(pass, "gemm residual \(D)x\(F)", x: (h, 0), mat: l.ff2Down, out: (x, 0), M: T3, N: D, K: F, scale: 0.5)
            heads?.capture(pass, layer: i, x: x, rows: T3)
        }
        rmsnorm(pass, x: x, wOff: encRefs.encOutNorm, y: enc, rows: T3, D: D, eps: c.eps)
    }

    /// Cross-attention keys and values for every decoder layer from the encoder's output in `enc` (T3 rows), once per
    /// clip: one merged GEMM, then the key norm and a transpose into the head-first layout the decoder reads.
    func encodeCrossKV(_ pass: Pass, from enc: MTLBuffer, T3: Int) {
        let D = cfg.encoder.dim
        let dc = cfg.decoder
        let DD = dc.dim
        gemm(
            pass, "gemm store \(dc.layers * 2 * DD)x\(D)", x: (enc, 0), mat: encRefs.crossKV, out: (sub0, 0), M: T3,
            N: dc.layers * 2 * DD, K: D)
        let e = pass.begin("cross_kv_norm_transpose")
        e.setComputePipelineState(encRefs.crossKVNormTranspose)
        e.setBuffer(sub0, offset: 0, index: 0)
        e.setBuffer(crossKNW, offset: 0, index: 1)
        e.setBuffer(crossKV, offset: 0, index: 2)
        var ckvParams = (Int32(T3), Int32(maxT3), Int32(dc.layers), Int32(dc.heads), Float(dc.eps))
        e.setBytes(&ckvParams, length: 20, index: 3)
        e.dispatchThreadgroups(
            MTLSize(width: T3, height: dc.layers, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32 * dc.heads, height: 1, depth: 1))
        // reset the self-attention cache is unnecessary: positions are written before they are read
    }

    /// GPU milliseconds per decoder step, for tuning: `idle` steps return at once (what a step costs in launches alone);
    /// otherwise full steps over S cross-attention keys (the end token is disabled so every step runs).
    func initIndirectArgs(idle: Bool) {
        let dc = cfg.decoder
        let DD = dc.dim
        let qkvN = (dc.heads + 2 * dc.kv_heads) * dc.head_dim
        let l0 = dec.layers[0]
        func grid(_ N: Int, _ pg: Int) -> UInt32 { UInt32((N + pg - 1) / pg) }
        let widths: [UInt32] = [
            grid(qkvN, l0.qkv.perGroup),
            UInt32(dec.selfAttnOneGroups),
            grid(DD, l0.selfO.perGroup),
            grid(DD, l0.crossQ.perGroup),
            UInt32(dc.heads),
            grid(DD, l0.crossO.perGroup),
            grid(dc.ffn, l0.gateUp.perGroup),
            grid(DD, l0.down.perGroup),
            grid(dc.vocab, dec.head.perGroup),
            1,
        ]
        let p = indirectArgs.contents().assumingMemoryBound(to: UInt32.self)
        for (i, w) in widths.enumerated() {
            p[i * 3] = idle ? 0 : w
            p[i * 3 + 1] = idle ? 0 : 1
            p[i * 3 + 2] = idle ? 0 : 1
        }
    }

    func encodeEmbedding(_ pass: Pass, rows: Int) {
        var M = Int32(rows)
        let e = pass.begin("dec_embed")
        e.setComputePipelineState(dec.embedRow)
        e.setBuffer(model.buffer, offset: dec.embed, index: 0)
        e.setBuffer(tokens, offset: 0, index: 1)
        e.setBuffer(xd, offset: 0, index: 2)
        e.setBuffer(state, offset: 0, index: 3)
        e.setBytes(&M, length: 4, index: 4)
        e.dispatchThreads(
            MTLSize(width: rows * cfg.decoder.dim, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    /// `count` decoder steps, the first feeding `firstRows` tokens (the prompt) and the rest one each. Every kernel reads
    /// the position from `state`, so the CPU needs to know nothing about where decoding has got to.
    private func encodeSteps(_ pass: Pass, count: Int, S: Int, firstRows: Int) {
        let dc = cfg.decoder
        let DD = dc.dim
        let qkvN = (dc.heads + 2 * dc.kv_heads) * dc.head_dim
        var sBytes = Int32(S)
        var eps = Float(dc.eps)
        var maxT3Bytes = Int32(maxT3)
        var numHeadPairs = Int32((dc.vocab + dec.head.perGroup - 1) / dec.head.perGroup)
        var numIndirect = Int32(10)
        let selfAttnSize = MTLSize(width: dec.selfAttnThreads, height: 1, depth: 1)
        let selfAttnOneSize = MTLSize(width: dec.selfAttnOneThreads, height: 1, depth: 1)
        let crossAttnSize = MTLSize(width: dec.crossAttnThreads, height: 1, depth: 1)
        var bound = BoundState()
        for step in 0..<count {
            let rows = step == 0 ? firstRows : 1
            var M = Int32(rows)
            let heads = MTLSize(width: dc.heads, height: rows, depth: 1)
            for (li, l) in dec.layers.enumerated() {
                if skipDecLayers.contains(li) { continue }
                gemv(
                    pass, "gemv qkv (norm)", l.qkv, x: xd, out: dqkv, N: qkvN, K: DD, rows: rows, norm: l.inputNorm,
                    indirectSlot: 0, bound: &bound)
                var e: MTLComputeCommandEncoder
                if rows == 1 {
                    e = pass.begin("dec_self_attn (one)")
                    e.setComputePipelineState(dec.selfAttnOne)
                } else {
                    e = pass.begin("dec_prep")
                    e.setComputePipelineState(dec.prep)
                }
                bound.bind(e, dqkv, offset: 0, index: 0)
                bound.bind(e, model.buffer, offset: l.qNorm, index: 1)
                bound.bind(e, model.buffer, offset: l.kNorm, index: 2)
                bound.bind(e, decCosSin, offset: 0, index: 3)
                bound.bind(e, cacheK, offset: l.cache, index: 4)
                bound.bind(e, cacheV, offset: l.cache, index: 5)
                bound.bind(e, state, offset: 0, index: 6)
                bound.bytes(e, &eps, length: 4, index: 7)
                if rows == 1 {
                    bound.bind(e, dah, offset: 0, index: 8)
                    e.dispatchThreadgroups(
                        indirectBuffer: indirectArgs, indirectBufferOffset: 1 * 12,
                        threadsPerThreadgroup: selfAttnOneSize)
                } else {
                    bound.bytes(e, &M, length: 4, index: 8)
                    e.dispatchThreadgroups(
                        MTLSize(width: dc.heads + dc.kv_heads, height: rows, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                    e = pass.begin("dec_self_attn")
                    e.setComputePipelineState(dec.selfAttn)
                    bound.bind(e, dqkv, offset: 0, index: 0)
                    bound.bind(e, cacheK, offset: l.cache, index: 1)
                    bound.bind(e, cacheV, offset: l.cache, index: 2)
                    bound.bind(e, dah, offset: 0, index: 3)
                    bound.bind(e, state, offset: 0, index: 4)
                    bound.bytes(e, &M, length: 4, index: 5)
                    e.dispatchThreadgroups(heads, threadsPerThreadgroup: selfAttnSize)
                }
                gemv(
                    pass, "gemv self.o", l.selfO, x: dah, out: xd, N: DD, K: DD, rows: rows, indirectSlot: 2,
                    bound: &bound)
                gemv(
                    pass, "gemv cross.q (norm)", l.crossQ, x: xd, out: dq, N: DD, K: DD, rows: rows, norm: l.crossNorm,
                    indirectSlot: 3, bound: &bound)
                e = pass.begin("dec_cross_attn")
                e.setComputePipelineState(dec.crossAttn)
                bound.bind(e, dq, offset: 0, index: 0)
                bound.bind(e, model.buffer, offset: l.crossQNorm, index: 1)
                bound.bind(e, crossKV, offset: l.crossKV, index: 2)
                bound.bind(e, dah, offset: 0, index: 3)
                bound.bind(e, state, offset: 0, index: 4)
                bound.bytes(e, &sBytes, length: 4, index: 5)
                bound.bytes(e, &eps, length: 4, index: 6)
                bound.bytes(e, &maxT3Bytes, length: 4, index: 7)
                if rows == 1 {
                    e.dispatchThreadgroups(
                        indirectBuffer: indirectArgs, indirectBufferOffset: 4 * 12,
                        threadsPerThreadgroup: crossAttnSize)
                } else {
                    e.dispatchThreadgroups(heads, threadsPerThreadgroup: crossAttnSize)
                }
                gemv(
                    pass, "gemv cross.o", l.crossO, x: dah, out: xd, N: DD, K: DD, rows: rows, indirectSlot: 5,
                    bound: &bound)
                gemv(
                    pass, "gemv gate-up (norm)", l.gateUp, x: xd, out: dh, N: dc.ffn, K: DD, rows: rows,
                    norm: l.mlpNorm, indirectSlot: 6, bound: &bound)
                gemv(
                    pass, "gemv down", l.down, x: dh, out: xd, N: DD, K: dc.ffn, rows: rows, indirectSlot: 7,
                    bound: &bound)
            }
            // only the last row's next token matters
            gemv(
                pass, "gemv head (norm)", dec.head, x: xd, xOffset: (rows - 1) * DD * 4, out: logits, N: dc.vocab,
                K: DD, rows: 1,
                norm: dec.finalNorm, indirectSlot: (rows == 1 ? 8 : -1), bound: &bound)
            let e = pass.begin("dec_next")
            e.setComputePipelineState(dec.next)
            bound.bind(e, logits, offset: 0, index: 0)
            bound.bind(e, tokens, offset: 0, index: 1)
            bound.bind(e, state, offset: 0, index: 2)
            bound.bytes(e, &numHeadPairs, length: 4, index: 3)
            bound.bind(e, model.buffer, offset: dec.embed, index: 4)
            bound.bind(e, xd, offset: 0, index: 5)
            bound.bind(e, indirectArgs, offset: 0, index: 6)
            bound.bytes(e, &numIndirect, length: 4, index: 7)
            bound.bind(e, logProbs, offset: 0, index: 8)
            if rows == 1 {
                e.dispatchThreadgroups(
                    indirectBuffer: indirectArgs, indirectBufferOffset: 9 * 12,
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            } else {
                e.dispatchThreadgroups(
                    MTLSize(width: 1, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
        }
    }

    // Model.check accepts only these two encoder layouts.
    private var encoderKernels: (rope: String, attention: String, convolution: String) {
        cfg.encoder.dim == 768
            ? ("qk_norm_rope96", "attn_enc", "dwconv_silu")
            : ("qk_norm_rope160", "attn_enc160", "dwconv_silu1280")
    }

    /// Compiles every pipeline up front so the first transcription doesn't pay for it.
    private func warmPipelines() throws {
        let encQ8 = ["i8", "q4b16"].contains(model.entries["enc.0.ff1.gu.w"]?.dtype ?? "")
        let D = cfg.encoder.dim
        let F = cfg.encoder.ffn
        let shapes: [(N: Int, K: Int, epi: Epi, bias: Bool, q8: Bool)] = [
            (256, 256, .silu, true, false), (D, 4096, .float, true, false),
            (F, D, .swiglu, true, encQ8), (D, F, .residual, true, encQ8), (3 * D, D, .store, false, encQ8),
            (D, D, .residual, true, encQ8), (D, D, .glu, true, encQ8),
            (cfg.decoder.layers * 2 * cfg.decoder.dim, D, .store, false, false),
        ]
        for shape in shapes {
            let prefix = shape.q8 ? "gemm_q8" : "gemm"
            for M in [38, 75, 138, 213, 400, 4600] {
                if let sk = CohereMetalEngine.gemmSplitK(
                    profile: gpu.profile, isQ8: shape.q8, M: M, N: shape.N, K: shape.K, epi: shape.epi)
                {
                    _ = try gpu.pipeline(
                        "\(prefix)_splitk\(sk.sk)_\(sk.tm)x\(sk.tn)_\(sk.sgs)", ints: [0: shape.epi.rawValue],
                        bools: [1: shape.bias])
                    _ = try gpu.pipeline(
                        "gemm_splitk\(sk.sk)_reduce", ints: [0: shape.epi.rawValue],
                        bools: [1: shape.bias, 8: shape.q8])
                } else {
                    let (tm, tn, sgs) = CohereMetalEngine.gemmTile(
                        profile: gpu.profile, isQ8: shape.q8, M: M, N: shape.N, K: shape.K,
                        paired: shape.epi == .swiglu || shape.epi == .glu)
                    _ = try gpu.pipeline(
                        "\(prefix)_\(tm)x\(tn)_\(sgs)", ints: [0: shape.epi.rawValue], bools: [1: shape.bias])
                }
            }
        }
        for name in [
            "rmsnorm_rows", encoderKernels.rope, encoderKernels.attention, encoderKernels.convolution, "sub_conv0",
            "sub_dw",
            "mel_frames", "mel_stats", "cross_kv_norm_transpose", "quantize_rows", "quantize_rows_q4",
            "dec_prep", "dec_self_attn", "dec_self_attn_one",
            "dec_cross_attn", "dec_next", "dec_verify_reduce", "dec_embed",
        ] {
            _ = try gpu.pipeline(name)
        }
    }
}

/// The exported model's shape and tokens, for checking it against the caller's own description of the model.
public struct CohereMetalModelSummary: Equatable, Sendable {
    public let encoderLayers, encoderDim, decoderLayers, decoderDim, decoderHeads, decoderKVHeads, decoderHeadDim: Int
    public let vocabSize, eos: Int
    /// prompts[language][mode]
    public let prompts: [String: [String: [Int]]]
    /// The word timestamp heads, when the export has them.
    public let timestampLayer, boundaryLayer, ctcClasses, blank: Int?
    /// GPU mel front-end parameters from `index.json`.
    public let melPreemphasis, melLogGuard, melNormEps: Double

    public init(
        encoderLayers: Int, encoderDim: Int, decoderLayers: Int, decoderDim: Int, decoderHeads: Int,
        decoderKVHeads: Int,
        decoderHeadDim: Int, vocabSize: Int, eos: Int, prompts: [String: [String: [Int]]], timestampLayer: Int?,
        boundaryLayer: Int?, ctcClasses: Int?, blank: Int?,
        melPreemphasis: Double = 0.97,
        melLogGuard: Double = 5.960464477539063e-08,
        melNormEps: Double = 1e-05
    ) {
        self.encoderLayers = encoderLayers
        self.encoderDim = encoderDim
        self.decoderLayers = decoderLayers
        self.decoderDim = decoderDim
        self.decoderHeads = decoderHeads
        self.decoderKVHeads = decoderKVHeads
        self.decoderHeadDim = decoderHeadDim
        self.vocabSize = vocabSize
        self.eos = eos
        self.prompts = prompts
        self.timestampLayer = timestampLayer
        self.boundaryLayer = boundaryLayer
        self.ctcClasses = ctcClasses
        self.blank = blank
        self.melPreemphasis = melPreemphasis
        self.melLogGuard = melLogGuard
        self.melNormEps = melNormEps
    }
}

extension CohereMetalEngine {
    public var summary: CohereMetalModelSummary {
        CohereMetalModelSummary(
            encoderLayers: cfg.encoder.layers, encoderDim: cfg.encoder.dim, decoderLayers: cfg.decoder.layers,
            decoderDim: cfg.decoder.dim, decoderHeads: cfg.decoder.heads, decoderKVHeads: cfg.decoder.kv_heads,
            decoderHeadDim: cfg.decoder.head_dim, vocabSize: cfg.decoder.vocab, eos: cfg.eos, prompts: cfg.prompts,
            timestampLayer: heads?.config.ctc_layer, boundaryLayer: heads?.config.boundary_layer,
            ctcClasses: heads?.config.classes, blank: heads?.config.blank,
            melPreemphasis: cfg.mel.preemphasis, melLogGuard: cfg.mel.log_guard, melNormEps: cfg.mel.norm_eps)
    }
}

extension CohereMetalEngine {
    /// Whether this device can run the kernels at all: built with the Metal 4 SDK, macOS 26 or iOS 26, an M1 Mac or
    /// A17 GPU or later, and the kernel sources present. Cheap: it compiles nothing.
    public static var isSupported: Bool {
        #if compiler(>=6.2)
        guard #available(macOS 26, iOS 26, *), let device = MTLCreateSystemDefaultDevice(),
            device.supportsFamily(GPU.minimumFamily)
        else { return false }
        return KernelSource.url(named: "Kernels") != nil && KernelSource.url(named: "Alignment") != nil
        #else
        return false
        #endif
    }
}
