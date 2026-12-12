@preconcurrency import CoreML
import Darwin
import FluidAudio
import Foundation
import Observation

/// Runs one job from the launch arguments and writes its results under Documents/results/<out>/.
///
/// --model <folder in Documents/models>   Cohere v2 model folder (cohere_v2.json + pieces)
/// --clips <file in Documents>            parity clips (jsonl, `audio` relative to Documents); results.jsonl has the
///                                        same rows as `fluidaudiocli cohere-v2-parity`
/// --long <file in Documents>             a long recording through the windowed transcript (repeatable)
/// --out <name>                           results folder
/// --load-probe                           load every model file on its own first: seconds and memory per file
/// --encoder-compute, --heads-compute, --decoder-compute <gpu|ane|cpu|all>   override the manifest's units
/// --repeat <n>                           run the clips n times (timing; results from the last pass)
/// --stream <file in Documents>           a recording through live transcription in 0.5 s chunks, timing each
///                                        partial (repeatable); --stream-interval <s> between partials (default 1)
/// --memory-steps <file in Documents>     right after loading: memory after one window of each shape (twice), then
///                                        during and after a live transcription of the recording
/// --load-only                            stop after loading (and the memory steps)
/// --predict-probe                        load every model file on its own, run one prediction on zero inputs of
///                                        each enumerated shape, then release it: memory per file and shape
@MainActor
@Observable
final class BenchRunner {
    var status = "waiting for a job"
    var log = ""

    private struct Clip: Decodable {
        let id: String
        let set: String
        let language: String
        let audio: String
        let startSample: Int
        let endSample: Int
        let reference: String?

        private enum CodingKeys: String, CodingKey {
            case id, set, language, audio, reference
            case startSample = "start_sample"
            case endSample = "end_sample"
        }
    }

    private struct ClipResult: Encodable {
        let id: String
        let set: String
        let language: String
        let reference: String?
        let seconds: Double
        let text: String
        let window: CohereV2WindowTranscript?
        let elapsed: Double
    }

    private struct LongResult: Encodable {
        let id: String
        let language: String
        let seconds: Double
        let text: String
        let words: [MergedWord]
        let windows: [CohereV2WindowTranscript]
        let retries: [CohereV2WindowTranscript]
        let elapsed: Double
    }

    private struct LoadProbe: Encodable {
        let file: String
        let units: String
        let seconds: Double
        let after: Memory.Snapshot
    }

    private struct Summary: Encodable {
        var device = Memory.deviceModel()
        var system = ProcessInfo.processInfo.operatingSystemVersionString
        var model = ""
        var units: [String: String] = [:]
        var start = Memory.Snapshot.now()
        var probes: [LoadProbe] = []
        var loadSeconds = 0.0
        var afterLoad = Memory.Snapshot.now()
        var clips = 0
        var audioSeconds = 0.0
        var elapsedSeconds = 0.0
        var stageSeconds: [String: Double] = [:]
        var decoderSteps = 0
        var windowsByShape: [String: Int] = [:]
        var afterRun = Memory.Snapshot.now()
        var error: String?
    }

    func runFromLaunchArguments() async {
        let arguments = Array(CommandLine.arguments.dropFirst())
        guard let model = Self.value("--model", in: arguments) else {
            self.status = "no --model; nothing to do"
            return
        }
        let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let outName = Self.value("--out", in: arguments) ?? model
        let out = documents.appendingPathComponent("results/\(outName)", isDirectory: true)
        try? FileManager.default.removeItem(at: out)
        try? FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        var summary = Summary()
        summary.model = model
        do {
            try await self.run(arguments: arguments, documents: documents, out: out, summary: &summary)
        } catch {
            summary.error = "\(error)"
            self.note("FAILED: \(error)")
        }
        summary.afterRun = Memory.Snapshot.now()
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try? encoder.encode(summary).write(to: out.appendingPathComponent("summary.json"))
        try? Data(self.log.utf8).write(to: out.appendingPathComponent("log.txt"))
        try? Data("done\n".utf8).write(to: out.appendingPathComponent("done"))
        self.status = summary.error == nil ? "done: \(outName)" : "failed: \(outName)"
    }

    private func run(arguments: [String], documents: URL, out: URL, summary: inout Summary) async throws {
        let folder = documents.appendingPathComponent("models/\(Self.value("--model", in: arguments)!)")
        let manifest = try CohereV2Manifest.load(from: folder)
        var units = try CohereV2ComputeUnits.defaults(for: manifest)
        for (flag, keyPath) in [
            ("--encoder-compute", \CohereV2ComputeUnits.encoder), ("--heads-compute", \.timingHeads),
            ("--decoder-compute", \.decoder),
        ] {
            if let name = Self.value(flag, in: arguments), let unit = CohereV2ComputeUnits.units(named: name) {
                units[keyPath: keyPath] = unit
            }
        }
        summary.units = [
            "encoder": Self.name(units.encoder), "timing_heads": Self.name(units.timingHeads),
            "decoder": Self.name(units.decoder),
        ]
        self.note("model \(folder.lastPathComponent) units \(summary.units) \(Memory.Snapshot.now().line)")

        if arguments.contains("--load-probe") {
            for (file, unit) in Self.modelFiles(manifest, units: units) {
                self.status = "load probe \(file)"
                let configuration = MLModelConfiguration()
                configuration.computeUnits = unit
                let start = Date()
                let loaded = try await MLModel.load(
                    contentsOf: folder.appendingPathComponent(file), configuration: configuration)
                let seconds = Date().timeIntervalSince(start)
                let probe = LoadProbe(file: file, units: Self.name(unit), seconds: seconds, after: .now())
                summary.probes.append(probe)
                self.note(String(format: "probe %@ %.2f s %@", file, seconds, probe.after.line))
                _ = loaded
            }
        }

        if arguments.contains("--predict-probe") {
            try await self.predictProbe(folder: folder, manifest: manifest, units: units)
        }

        self.status = "loading"
        let manager = CohereV2AsrManager()
        let loadStart = Date()
        try await manager.loadModels(from: folder, computeUnits: units)
        summary.loadSeconds = Date().timeIntervalSince(loadStart)
        summary.afterLoad = .now()
        self.note(String(format: "loaded in %.2f s %@", summary.loadSeconds, summary.afterLoad.line))
        if let stepsName = Self.value("--memory-steps", in: arguments) {
            try await self.memorySteps(
                manager: manager, manifest: manifest, url: documents.appendingPathComponent(stepsName))
        }
        if arguments.contains("--load-only") { return }

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.withoutEscapingSlashes]
        if let clipsName = Self.value("--clips", in: arguments) {
            let clips = try String(contentsOf: documents.appendingPathComponent(clipsName), encoding: .utf8)
                .split(separator: "\n").map { try JSONDecoder().decode(Clip.self, from: Data($0.utf8)) }
            let passes = max(1, Int(Self.value("--repeat", in: arguments) ?? "1") ?? 1)
            for pass in 1...passes {
                var lines = Data()
                var audioCache: (path: String, samples: [Float])?
                summary.clips = 0
                summary.audioSeconds = 0
                summary.elapsedSeconds = 0
                summary.stageSeconds = [:]
                summary.decoderSteps = 0
                summary.windowsByShape = [:]
                for (index, clip) in clips.enumerated() {
                    self.status = "pass \(pass)/\(passes) clip \(index + 1)/\(clips.count)"
                    if audioCache?.path != clip.audio {
                        audioCache = (
                            clip.audio,
                            try AudioConverter().resampleAudioFile(
                                path: documents.appendingPathComponent(clip.audio).path)
                        )
                    }
                    let samples = Array(audioCache!.samples[clip.startSample..<clip.endSample])
                    let start = Date()
                    let window: CohereV2WindowTranscript?
                    let text: String
                    if samples.count > manifest.windowSamples {
                        window = nil
                        text = try await manager.transcribe(audioSamples: samples, language: clip.language).text
                    } else {
                        let single = try await manager.transcribeWindow(samples: samples, language: clip.language)
                        window = single
                        text = single.text
                    }
                    let elapsed = Date().timeIntervalSince(start)
                    summary.clips += 1
                    summary.audioSeconds += Double(samples.count) / Double(manifest.sampleRate)
                    summary.elapsedSeconds += elapsed
                    if let window {
                        let t = window.timings
                        for (key, value) in [
                            ("features", t.features), ("encoder", t.encoder), ("timing_heads", t.timingHeads),
                            ("cross_kv", t.crossKV), ("decoder", t.decoder), ("alignment", t.alignment),
                        ] {
                            summary.stageSeconds[key, default: 0] += value
                        }
                        summary.decoderSteps += t.decoderSteps
                        let frames = samples.count / manifest.mel.hopLength + 1
                        let shape = manifest.window(forMelFrames: frames).map { "\($0.seconds)" } ?? "?"
                        summary.windowsByShape[shape, default: 0] += 1
                    }
                    let row = ClipResult(
                        id: clip.id, set: clip.set, language: clip.language, reference: clip.reference,
                        seconds: Double(samples.count) / Double(manifest.sampleRate), text: text, window: window,
                        elapsed: elapsed)
                    lines.append(try encoder.encode(row))
                    lines.append(Data("\n".utf8))
                }
                try lines.write(to: out.appendingPathComponent("results.jsonl"))
                self.note(
                    String(
                        format: "pass %d: %d clips, %.1f s audio in %.2f s (RTFx %.1f), %@", pass, summary.clips,
                        summary.audioSeconds, summary.elapsedSeconds, summary.audioSeconds / summary.elapsedSeconds,
                        Memory.Snapshot.now().line))
            }
        }
        let longEncoder = JSONEncoder()
        longEncoder.outputFormatting = [.prettyPrinted, .withoutEscapingSlashes]
        for longName in Self.values("--long", in: arguments) {
            let url = documents.appendingPathComponent(longName)
            let id = url.deletingPathExtension().lastPathComponent
            var language = "en"
            if let data = try? Data(contentsOf: url.deletingPathExtension().appendingPathExtension("json")),
                let meta = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                let fileLanguage = meta["language"] as? String
            {
                language = fileLanguage
            }
            self.status = "long \(id)"
            let samples = try AudioConverter().resampleAudioFile(url)
            let start = Date()
            let result = try await manager.transcribe(audioSamples: samples, language: language)
            let elapsed = Date().timeIntervalSince(start)
            let longOut = out.appendingPathComponent("long", isDirectory: true)
            try FileManager.default.createDirectory(at: longOut, withIntermediateDirectories: true)
            try longEncoder.encode(
                LongResult(
                    id: id, language: language, seconds: Double(samples.count) / Double(manifest.sampleRate),
                    text: result.text, words: result.words, windows: result.windows, retries: result.retries,
                    elapsed: elapsed)
            ).write(to: longOut.appendingPathComponent("\(id).json"))
            self.note(
                String(
                    format: "long %@: %.1f s audio in %.2f s %@", id, Double(samples.count) / 16_000, elapsed,
                    Memory.Snapshot.now().line))
        }
        let interval = Double(Self.value("--stream-interval", in: arguments) ?? "1") ?? 1
        for streamName in Self.values("--stream", in: arguments) {
            let url = documents.appendingPathComponent(streamName)
            let id = url.deletingPathExtension().lastPathComponent
            var language = "en"
            if let data = try? Data(contentsOf: url.deletingPathExtension().appendingPathExtension("json")),
                let meta = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                let fileLanguage = meta["language"] as? String
            {
                language = fileLanguage
            }
            self.status = "stream \(id)"
            let samples = try AudioConverter().resampleAudioFile(url)
            try await manager.startStream(language: language, partialIntervalSeconds: interval)
            var updates: [StreamUpdate] = []
            var offset = 0
            let chunk = manifest.sampleRate / 2
            while offset < samples.count {
                let end = min(samples.count, offset + chunk)
                if let partial = try await manager.appendStream(Array(samples[offset..<end])) {
                    updates.append(
                        StreamUpdate(
                            audioSeconds: partial.audioSeconds, seconds: partial.processingSeconds,
                            committedWindows: partial.committedWindows, text: partial.text))
                }
                offset = end
            }
            let finishStart = Date()
            let final = try await manager.finishStream()
            let finalDelay = Date().timeIntervalSince(finishStart)
            let times = updates.map(\.seconds).sorted()
            let mean = times.isEmpty ? 0 : times.reduce(0, +) / Double(times.count)
            let p90 = times.isEmpty ? 0 : times[min(times.count - 1, times.count * 9 / 10)]
            let streamOut = out.appendingPathComponent("stream", isDirectory: true)
            try FileManager.default.createDirectory(at: streamOut, withIntermediateDirectories: true)
            try longEncoder.encode(
                StreamResult(
                    id: id, language: language, seconds: Double(samples.count) / Double(manifest.sampleRate),
                    interval: interval, updates: updates, finalDelay: finalDelay, finalText: final.text)
            ).write(to: streamOut.appendingPathComponent("\(id).json"))
            self.note(
                String(
                    format:
                        "stream %@: %.0f s audio, %d updates every %.1f s: mean %.3f s, p90 %.3f s, max %.3f s, "
                        + "final %.2f s after the last sample %@",
                    id, Double(samples.count) / 16_000, updates.count, interval, mean, p90, times.last ?? 0,
                    finalDelay, Memory.Snapshot.now().line))
        }
    }

    private func predictProbe(folder: URL, manifest: CohereV2Manifest, units: CohereV2ComputeUnits) async throws {
        for (file, unit) in Self.modelFiles(manifest, units: units) {
            self.status = "predict probe \(file)"
            let configuration = MLModelConfiguration()
            configuration.computeUnits = unit
            let model = try await MLModel.load(
                contentsOf: folder.appendingPathComponent(file), configuration: configuration)
            self.note("predict probe \(file) loaded \(Memory.Snapshot.now().line)")
            let shapeCount =
                model.modelDescription.inputDescriptionsByName.values.compactMap {
                    $0.multiArrayConstraint?.shapeConstraint.enumeratedShapes.count
                }.max() ?? 1
            for shapeIndex in 0..<max(1, shapeCount) {
                try await Task.detached { try Self.predictZeros(model, shapeIndex: shapeIndex) }.value
                self.note("predict probe \(file) shape \(shapeIndex) \(Memory.Snapshot.now().line)")
            }
        }
        self.note("predict probe all released \(Memory.Snapshot.now().line)")
    }

    private static func modelFiles(
        _ manifest: CohereV2Manifest, units: CohereV2ComputeUnits
    ) -> [(String, MLComputeUnits)] {
        let encoder = Set(manifest.files.encoderFiles + [manifest.files.subsampler?.file].compactMap { $0 })
        return manifest.files.modelFiles.map { file in
            if encoder.contains(file) { return (file, units.encoder) }
            if file == manifest.files.timingHeads.file { return (file, units.timingHeads) }
            return (file, units.decoder)
        }
    }

    nonisolated private static func predictZeros(_ model: MLModel, shapeIndex: Int) throws {
        try autoreleasepool {
            var features: [String: MLFeatureValue] = [:]
            for (name, description) in model.modelDescription.inputDescriptionsByName {
                guard let constraint = description.multiArrayConstraint else { continue }
                let enumerated = constraint.shapeConstraint.enumeratedShapes
                let shape = enumerated.isEmpty ? constraint.shape : enumerated[min(shapeIndex, enumerated.count - 1)]
                let array = try MLMultiArray(shape: shape, dataType: constraint.dataType)
                memset(array.dataPointer, 0, array.count * Self.bytes(constraint.dataType))
                features[name] = MLFeatureValue(multiArray: array)
            }
            _ = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: features))
        }
    }

    nonisolated private static func bytes(_ type: MLMultiArrayDataType) -> Int {
        switch type {
        case .float16: return 2
        case .int32, .float32: return 4
        case .double: return 8
        default: return 4
        }
    }

    private func memorySteps(manager: CohereV2AsrManager, manifest: CohereV2Manifest, url: URL) async throws {
        self.status = "memory steps"
        let samples = try AudioConverter().resampleAudioFile(url)
        self.note("memory audio read \(Memory.Snapshot.now().line)")
        for round in 1...2 {
            for shape in manifest.windowShapes {
                let count = min(samples.count, (shape.melFrames - 1) * manifest.mel.hopLength)
                _ = try await manager.transcribeWindow(samples: Array(samples[..<count]), language: "en")
                self.note("memory round \(round) window \(shape.seconds) s \(Memory.Snapshot.now().line)")
            }
        }
        try await manager.startStream(language: "en", partialIntervalSeconds: 1)
        var offset = 0
        var partials = 0
        let chunk = manifest.sampleRate / 2
        while offset < samples.count {
            let end = min(samples.count, offset + chunk)
            if try await manager.appendStream(Array(samples[offset..<end])) != nil {
                partials += 1
                if partials == 1 || partials % 20 == 0 {
                    self.note(
                        "memory stream partial \(partials) at \(end / manifest.sampleRate) s \(Memory.Snapshot.now().line)")
                }
            }
            offset = end
        }
        _ = try await manager.finishStream()
        self.note("memory stream finished \(Memory.Snapshot.now().line)")
    }

    private struct StreamUpdate: Encodable {
        let audioSeconds: Double
        let seconds: Double
        let committedWindows: Int
        let text: String
    }

    private struct StreamResult: Encodable {
        let id: String
        let language: String
        let seconds: Double
        let interval: Double
        let updates: [StreamUpdate]
        let finalDelay: Double
        let finalText: String
    }

    private func note(_ line: String) {
        print("[CohereBench] \(line)")
        self.log += line + "\n"
    }

    private static func value(_ flag: String, in arguments: [String]) -> String? {
        guard let index = arguments.firstIndex(of: flag), index + 1 < arguments.count else { return nil }
        return arguments[index + 1]
    }

    private static func values(_ flag: String, in arguments: [String]) -> [String] {
        arguments.indices.filter { arguments[$0] == flag && $0 + 1 < arguments.count }.map { arguments[$0 + 1] }
    }

    private static func name(_ units: MLComputeUnits) -> String {
        switch units {
        case .cpuAndGPU: return "gpu"
        case .cpuAndNeuralEngine: return "ane"
        case .cpuOnly: return "cpu"
        case .all: return "all"
        @unknown default: return "?"
        }
    }
}

/// The process's memory as the kernel's ledgers count it.
enum Memory {
    struct Snapshot: Encodable {
        let footprintMB: Double
        let peakMB: Double
        let neuralMB: Double
        let neuralFreeMB: Double
        let graphicsMB: Double
        let availableMB: Double
        let mallocMB: Double
        let internalMB: Double
        let compressedMB: Double

        static func now() -> Snapshot {
            var info = task_vm_info_data_t()
            var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
            let result = withUnsafeMutablePointer(to: &info) { pointer in
                pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                    task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
                }
            }
            let mb = { (value: Double) in (value / 1_048_576 * 10).rounded() / 10 }
            guard result == KERN_SUCCESS else {
                return Snapshot(
                    footprintMB: 0, peakMB: 0, neuralMB: 0, neuralFreeMB: 0, graphicsMB: 0, availableMB: 0, mallocMB: 0,
                    internalMB: 0, compressedMB: 0)
            }
            var heap = malloc_statistics_t()
            malloc_zone_statistics(nil, &heap)
            return Snapshot(
                footprintMB: mb(Double(info.phys_footprint)), peakMB: mb(Double(info.ledger_phys_footprint_peak)),
                neuralMB: mb(Double(max(0, info.ledger_tag_neural_footprint))),
                neuralFreeMB: mb(Double(max(0, info.ledger_tag_neural_nofootprint))),
                graphicsMB: mb(Double(max(0, info.ledger_tag_graphics_footprint))),
                availableMB: mb(Double(os_proc_available_memory())), mallocMB: mb(Double(heap.size_in_use)),
                internalMB: mb(Double(info.internal)), compressedMB: mb(Double(info.compressed)))
        }

        var line: String {
            String(
                format:
                    "footprint %.0f MB peak %.0f neural %.0f neural_free %.0f graphics %.0f available %.0f malloc %.0f "
                    + "internal %.0f compressed %.0f",
                self.footprintMB, self.peakMB, self.neuralMB, self.neuralFreeMB, self.graphicsMB, self.availableMB,
                self.mallocMB, self.internalMB, self.compressedMB)
        }
    }

    static func deviceModel() -> String {
        var size = 0
        sysctlbyname("hw.machine", nil, &size, nil, 0)
        var buffer = [CChar](repeating: 0, count: size)
        sysctlbyname("hw.machine", &buffer, &size, nil, 0)
        return String(cString: buffer)
    }
}
