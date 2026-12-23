import Foundation
#if os(macOS)
import IOKit
#endif
import Metal

/// Hardware tier used to select Apple Silicon GEMM tile sizes and Split-K configurations.
public enum GPUProfile: String, CaseIterable {
    case apple9Compact = "apple9-compact"  // M1-M4 base and Pro, A17, A18 (<= 24 GPU cores)
    case apple9Wide = "apple9-wide"  // M1-M4 Max and Ultra with >= 32 GPU cores
    case apple10Compact = "apple10-compact"  // M5 / M5 Pro / A19+ (<= 24 GPU cores, GPU Neural Accelerators)
    case apple10Wide = "apple10-wide"  // M5 Max / M5 Ultra (>= 32 GPU cores, GPU Neural Accelerators)

    public static func detect(device: MTLDevice) -> (profile: GPUProfile, coreCount: Int) {
        let cores = detectGPUCoreCount(device: device)
        if let raw = ProcessInfo.processInfo.environment["COHERE_METAL_PROFILE"],
            let forced = GPUProfile(rawValue: raw.lowercased())
        {
            return (forced, cores)
        }
        // MTLGPUFamilyApple10 = 1010 (M5 / A19+ with GPU Neural Accelerators).
        let isApple10: Bool = {
            if let fam10 = MTLGPUFamily(rawValue: 1010), device.supportsFamily(fam10) { return true }
            return device.name.contains("M5")
        }()
        let isWide = cores >= 32 || (cores == 0 && (device.name.contains("Max") || device.name.contains("Ultra")))
        switch (isApple10, isWide) {
        case (true, true): return (.apple10Wide, cores)
        case (true, false): return (.apple10Compact, cores)
        case (false, true): return (.apple9Wide, cores)
        case (false, false): return (.apple9Compact, cores)
        }
    }

    private static func detectGPUCoreCount(device: MTLDevice) -> Int {
        #if os(macOS)
        var iterator: io_iterator_t = 0
        guard
            IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"), &iterator)
                == KERN_SUCCESS
        else {
            return 0
        }
        defer { IOObjectRelease(iterator) }
        var service = IOIteratorNext(iterator)
        while service != 0 {
            defer {
                IOObjectRelease(service)
                service = IOIteratorNext(iterator)
            }
            if let prop = IORegistryEntryCreateCFProperty(
                service, "gpu-core-count" as CFString, kCFAllocatorDefault, 0)?.takeRetainedValue() as? NSNumber
            {
                let n = prop.intValue
                if n > 0 { return n }
            }
        }
        #endif
        return 0
    }
}

/// The Metal device, the compiled kernels, and a cache of pipelines keyed by kernel name and function constants.
public final class GPU {
    public let device: MTLDevice
    public let queue: MTLCommandQueue
    public let profile: GPUProfile
    public let gpuCoreCount: Int
    let library: MTLLibrary
    private var pipelines: [String: MTLComputePipelineState] = [:]

    public init() throws {
        // The kernels use Metal 4's tensor ops (MetalPerformancePrimitives).
        guard #available(macOS 26, iOS 26, *) else { throw EngineError.needsMacOS26 }
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw EngineError.noGPU
        }
        self.device = device
        self.queue = queue
        let detected = GPUProfile.detect(device: device)
        self.profile = detected.profile
        self.gpuCoreCount = detected.coreCount
        // The tile choices are tuned on Apple9 (M3, A17) and later; M1 and M2 Macs use the Apple9 tables.
        guard device.supportsFamily(Self.minimumFamily) else { throw EngineError.unsupportedGPU(device.name) }
        guard let url = KernelSource.url(named: "Kernels") else {
            throw EngineError.missingKernels
        }
        let options = try Self.metal4Options()
        library = try device.makeLibrary(source: String(contentsOf: url, encoding: .utf8), options: options)
    }

    /// The oldest GPU the engine accepts: M1 on the Mac. iPhones and iPads below A17 are untested.
    static var minimumFamily: MTLGPUFamily {
        #if os(macOS)
        .apple7
        #else
        .apple9
        #endif
    }

    /// Compile options for the kernels, which use Metal 4's tensor ops.
    /// Built with an SDK older than Metal 4 (Swift before 6.2), there are no Metal 4 symbols to compile against, so
    /// the engine reports itself unavailable and callers use another engine.
    static func metal4Options() throws -> MTLCompileOptions {
        #if compiler(>=6.2)
        guard #available(macOS 26, iOS 26, *) else { throw EngineError.needsMacOS26 }
        let options = MTLCompileOptions()
        options.languageVersion = .version4_0
        options.mathMode = .fast
        return options
        #else
        throw EngineError.needsMacOS26
        #endif
    }

    /// A pipeline for `name`, specialised by integer and boolean function constants (index -> value).
    func pipeline(_ name: String, ints: [Int: Int32] = [:], bools: [Int: Bool] = [:]) throws -> MTLComputePipelineState
    {
        let key =
            name + ints.sorted { $0.key < $1.key }.map { "|i\($0.key)=\($0.value)" }.joined()
            + bools.sorted { $0.key < $1.key }.map { "|b\($0.key)=\($0.value)" }.joined()
        if let cached = pipelines[key] { return cached }
        let constants = MTLFunctionConstantValues()
        for (index, value) in ints {
            var v = value
            constants.setConstantValue(&v, type: .int, index: index)
        }
        for (index, value) in bools {
            var v = value
            constants.setConstantValue(&v, type: .bool, index: index)
        }
        let function = try library.makeFunction(name: name, constantValues: constants)
        let state = try device.makeComputePipelineState(function: function)
        pipelines[key] = state
        return state
    }

    func buffer(bytes count: Int, options: MTLResourceOptions = .storageModeShared) throws -> MTLBuffer {
        guard let buffer = device.makeBuffer(length: max(count, 16), options: options) else {
            throw EngineError.outOfGPUMemory(count)
        }
        return buffer
    }

    func buffer<T>(copying values: [T], length: Int) throws -> MTLBuffer {
        let made = values.withUnsafeBytes { raw -> MTLBuffer? in
            guard let base = raw.baseAddress, raw.count >= length else { return nil }
            return device.makeBuffer(bytes: base, length: length)
        }
        guard let made else { throw EngineError.outOfGPUMemory(length) }
        return made
    }
}

public enum EngineError: LocalizedError {
    case noGPU, needsMacOS26, missingKernels
    case missingModel(String)
    case badModel(String)
    case outOfGPUMemory(Int)
    case unsupportedGPU(String)

    public var errorDescription: String? {
        switch self {
        case .noGPU: "No Metal GPU"
        case .needsMacOS26: "Cohere on Metal needs macOS 26 or iOS 26 or later"
        case .missingKernels: "Kernels.metal is missing from the bundle"
        case .missingModel(let path): "No exported model at \(path) (run tools/export.py)"
        case .outOfGPUMemory(let bytes): "Could not allocate \(bytes) bytes of GPU memory"
        case .unsupportedGPU(let name): "Cohere on Metal needs an M1 Mac or A17 iPhone or later, not \(name)"
        case .badModel(let why): "Exported model is not usable: \(why)"
        }
    }
}

/// Finds the kernel sources in this target's resource bundle without trapping: SwiftPM's generated `Bundle.module`
/// stops the process when its bundle is not where it expects, and a missing kernel must fall back to another engine.
enum KernelSource {
    private final class Marker {}

    static func url(named name: String) -> URL? {
        let marker = Bundle(for: Marker.self)
        let candidates = [
            Bundle.main.resourceURL, Bundle.main.bundleURL, Bundle.main.executableURL?.deletingLastPathComponent(),
            marker.resourceURL, marker.bundleURL, marker.bundleURL.deletingLastPathComponent(),
        ]
        var seen = Set<URL>()
        for case let candidate? in candidates {
            // Command line tools are often run through a link (`.build/release`); look in the real folder.
            let directory = candidate.resolvingSymlinksInPath()
            guard seen.insert(directory).inserted else { continue }
            if directory.pathExtension == "bundle",
                let direct = Bundle(url: directory)?.url(forResource: name, withExtension: "metal")
            {
                return direct
            }
            let contents =
                (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
            for bundleURL in contents where bundleURL.lastPathComponent.hasSuffix("_CohereV2Metal.bundle") {
                if let url = Bundle(url: bundleURL)?.url(forResource: name, withExtension: "metal") {
                    return url
                }
            }
        }
        return nil
    }
}
