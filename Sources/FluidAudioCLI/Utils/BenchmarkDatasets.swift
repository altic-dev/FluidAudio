#if os(macOS)
import AVFoundation
import FluidAudio
import Foundation

/// One audio file of a benchmark set with its reference transcript.
struct BenchmarkAudioFile {
    let fileName: String
    let audioPath: URL
    let transcript: String
}

enum BenchmarkDatasetError: LocalizedError {
    case unreadable(String)

    var errorDescription: String? {
        switch self {
        case .unreadable(let message): return message
        }
    }
}

/// Benchmark sets shared by the ASR benchmark commands: FLEURS (auto-downloaded per language from
/// FluidInference/fleurs-full) and LibriSpeech folders.
enum BenchmarkDatasets {
    private static let logger = AppLogger(category: "BenchmarkDatasets")
    static let fleursRepo = "FluidInference/fleurs-full"

    static var defaultFleursDirectory: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/FluidAudio/FLEURS")
    }

    /// FLEURS test files of one language (`en_us`, `ja_jp`, ...), downloaded on first use.
    static func fleursFiles(language: String, fleursDir: String?, maxFiles: Int?) async throws -> [BenchmarkAudioFile] {
        let base = fleursDir.map { URL(fileURLWithPath: $0) } ?? Self.defaultFleursDirectory
        let directory = base.appendingPathComponent(language)
        if !FileManager.default.fileExists(atPath: directory.path) {
            Self.logger.info("FLEURS data not found for \(language), downloading...")
            try await Self.downloadFleurs(language: language, targetDir: directory, maxFiles: maxFiles)
        }
        let files = try Self.collectFleurs(language: language, directory: directory)
        return Array(files.prefix(maxFiles ?? files.count))
    }

    /// LibriSpeech-style folders: `*.trans.txt` lines `<id> <transcript>` next to `<id>.flac`.
    static func libriSpeechFiles(in directory: URL) throws -> [BenchmarkAudioFile] {
        var files: [BenchmarkAudioFile] = []
        let fileManager = FileManager.default
        let enumerator = fileManager.enumerator(at: directory, includingPropertiesForKeys: nil)
        while let url = enumerator?.nextObject() as? URL {
            guard url.pathExtension == "txt" && url.lastPathComponent.contains(".trans.") else { continue }
            let lines = try String(contentsOf: url).components(separatedBy: .newlines).filter { !$0.isEmpty }
            for line in lines {
                let parts = line.components(separatedBy: " ")
                guard parts.count >= 2 else { continue }
                let audioFileName = "\(parts[0]).flac"
                let audioPath = url.deletingLastPathComponent().appendingPathComponent(audioFileName)
                if fileManager.fileExists(atPath: audioPath.path) {
                    files.append(
                        BenchmarkAudioFile(
                            fileName: audioFileName, audioPath: audioPath,
                            transcript: parts.dropFirst().joined(separator: " ")))
                }
            }
        }
        return files.sorted { $0.fileName < $1.fileName }
    }

    private static func collectFleurs(language: String, directory: URL) throws -> [BenchmarkAudioFile] {
        let transFile = directory.appendingPathComponent("\(language).trans.txt")
        guard FileManager.default.fileExists(atPath: transFile.path) else {
            throw BenchmarkDatasetError.unreadable("Transcript file not found: \(transFile.path)")
        }
        let lines = try String(contentsOf: transFile).components(separatedBy: .newlines).filter { !$0.isEmpty }
        var files: [BenchmarkAudioFile] = []
        for line in lines {
            guard let spaceIndex = line.firstIndex(of: " ") else { continue }
            let fileId = String(line[line.startIndex..<spaceIndex])
            let transcript = String(line[line.index(after: spaceIndex)...])
            let wavPath = directory.appendingPathComponent("\(fileId).wav")
            let flacPath = directory.appendingPathComponent("\(fileId).flac")
            let audioPath: URL
            if FileManager.default.fileExists(atPath: wavPath.path) {
                audioPath = wavPath
            } else if FileManager.default.fileExists(atPath: flacPath.path) {
                audioPath = flacPath
            } else {
                continue
            }
            files.append(
                BenchmarkAudioFile(fileName: audioPath.lastPathComponent, audioPath: audioPath, transcript: transcript))
        }
        return files
    }

    private static func downloadFleurs(language: String, targetDir: URL, maxFiles: Int?) async throws {
        try FileManager.default.createDirectory(at: targetDir, withIntermediateDirectories: true)
        Self.logger.info("Downloading from HuggingFace: \(Self.fleursRepo)/\(language)...")
        let apiURL = try ModelRegistry.apiDatasets(Self.fleursRepo, "tree/main/\(language)")
        let (listData, _) = try await DownloadUtils.fetchWithAuth(from: apiURL)
        guard let items = try JSONSerialization.jsonObject(with: listData) as? [[String: Any]] else {
            throw BenchmarkDatasetError.unreadable("Could not parse file list from HuggingFace")
        }
        var audioFiles: [String] = []
        let transFile = targetDir.appendingPathComponent("\(language).trans.txt")
        for item in items {
            guard let itemPath = item["path"] as? String, let itemType = item["type"] as? String, itemType == "file"
            else { continue }
            let fileName = URL(fileURLWithPath: itemPath).lastPathComponent
            if fileName == "\(language).trans.txt" {
                let downloadURL = try ModelRegistry.resolveDataset(Self.fleursRepo, itemPath)
                let transData = try await DownloadUtils.fetchHuggingFaceFile(
                    from: downloadURL, description: "\(language) transcript")
                try transData.write(to: transFile, options: .atomic)
                let lines = (String(data: transData, encoding: .utf8) ?? "").components(separatedBy: .newlines)
                Self.logger.info("Downloaded \(lines.filter { !$0.isEmpty }.count) transcriptions")
            } else if fileName.hasSuffix(".wav") {
                audioFiles.append(itemPath)
            }
        }
        let maxDownload = maxFiles ?? audioFiles.count
        var downloadedCount = 0
        for audioPath in audioFiles.prefix(maxDownload) {
            let fileName = URL(fileURLWithPath: audioPath).lastPathComponent
            let audioFile = targetDir.appendingPathComponent(fileName)
            if FileManager.default.fileExists(atPath: audioFile.path) {
                if (try? AVAudioFile(forReading: audioFile)) != nil {
                    downloadedCount += 1
                    continue
                }
                try? FileManager.default.removeItem(at: audioFile)
            }
            let downloadURL = try ModelRegistry.resolveDataset(Self.fleursRepo, audioPath)
            let audioData = try await DownloadUtils.fetchHuggingFaceFile(
                from: downloadURL, description: "\(language)/\(fileName)")
            try audioData.write(to: audioFile, options: .atomic)
            downloadedCount += 1
            if downloadedCount % 20 == 0 {
                Self.logger.info("Downloaded \(downloadedCount)/\(maxDownload) audio files...")
            }
        }
        Self.logger.info("Downloaded \(downloadedCount) audio files for \(language)")
    }
}
#endif
