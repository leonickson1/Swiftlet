import Foundation
import Testing
@testable import SwiftletCLI

@Suite struct SystemInfoTests {
    @Test func reportUsesBenchmarkOrderAndBinaryUnits() {
        let info = SystemInfo(model: "Mac1,2", chip: "Example Chip", gpu: "Example GPU",
                              ram: 16 << 30, os: "Example OS", freeDisk: 3 << 29,
                              version: "9.8.7")
        #expect(info.report == """
        Device and chip: Mac1,2, Example Chip
        GPU: Example GPU
        RAM: 16.00 GiB
        macOS / iOS version: Example OS
        Free disk: 1.50 GiB
        Swiftlet version: 9.8.7
        """)
    }

    @Test func missingValuesAreNotReportedAsZero() {
        let info = SystemInfo(model: nil, chip: nil, gpu: nil, ram: 8 << 30, os: "macOS", freeDisk: nil)
        #expect(info.report.contains("GPU: unknown"))
        #expect(info.report.contains("Free disk: unknown"))
    }

    @Test func absentModelsDirectoryUsesParentVolume() {
        let missing = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        #expect(SystemInfo.current(modelsDirectory: missing).freeDisk != nil)
        #expect(!FileManager.default.fileExists(atPath: missing.path))
    }
}
