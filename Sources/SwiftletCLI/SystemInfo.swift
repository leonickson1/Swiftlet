import Darwin
import Foundation
import Metal
import SwiftletCore

/// The machine details requested by the benchmark thread. No paths or host names.
struct SystemInfo: Equatable, Sendable {
    let model: String?
    let chip: String?
    let gpu: String?
    let ram: UInt64
    let os: String
    let freeDisk: Int?
    var version = SwiftletVersion.string

    var report: String {
        """
        Device and chip: \(model ?? "unknown"), \(chip ?? "unknown")
        GPU: \(gpu ?? "unknown")
        RAM: \(gib(Int(ram)))
        macOS / iOS version: \(os)
        Free disk: \(freeDisk.map(gib) ?? "unknown")
        Swiftlet version: \(version)
        """
    }

    func jsonReport() throws -> String {
        try encodeCLIJSON(self)
    }

    static func current(modelsDirectory: URL = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent("models", isDirectory: true)) -> SystemInfo {
        let process = ProcessInfo.processInfo
        // Models may live on another volume. Before the first download use the parent.
        let directory = FileManager.default.fileExists(atPath: modelsDirectory.path)
            ? modelsDirectory.resolvingSymlinksInPath() : modelsDirectory.deletingLastPathComponent()
        let volume = try? directory.resourceValues(forKeys: [.volumeAvailableCapacityKey])
        return SystemInfo(
            model: sysctlString("hw.model"),
            chip: sysctlString("machdep.cpu.brand_string"),
            gpu: MTLCreateSystemDefaultDevice()?.name,
            ram: process.physicalMemory,
            os: process.operatingSystemVersionString,
            freeDisk: volume?.volumeAvailableCapacity
        )
    }

    private static func sysctlString(_ name: String) -> String? {
        var size = 0
        guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 1 else { return nil }
        var bytes = [UInt8](repeating: 0, count: size)
        guard sysctlbyname(name, &bytes, &size, nil, 0) == 0 else { return nil }
        return String(decoding: bytes.prefix(while: { $0 != 0 }), as: UTF8.self)
    }
}
