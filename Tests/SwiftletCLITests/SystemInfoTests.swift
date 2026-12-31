import Foundation
import SwiftletCore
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

    @Test func jsonReportHasSortedSnakeCaseKeysAndByteIntegers() throws {
        let info = SystemInfo(model: "Mac1,2", chip: "Example Chip", gpu: "Example GPU",
                              ram: 16 << 30, os: "Example OS", freeDisk: 3 << 29,
                              version: "9.8.7")
        let json = try info.jsonReport()
        let dict = try #require(
            JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any]
        )

        let expectedKeys = [
            "chip",
            "free_disk_bytes",
            "gpu",
            "model",
            "os",
            "ram_bytes",
            "swiftlet_version",
        ]
        #expect(dict.keys.sorted() == expectedKeys)
        for key in dict.keys {
            #expect(isSnakeCase(key), "key \(key) should be snake_case")
        }
        #expect(topLevelJSONKeys(in: json) == expectedKeys)

        #expect(dict["model"] as? String == "Mac1,2")
        #expect(dict["chip"] as? String == "Example Chip")
        #expect(dict["gpu"] as? String == "Example GPU")
        #expect(dict["os"] as? String == "Example OS")
        #expect(dict["swiftlet_version"] as? String == "9.8.7")
        #expect(jsonInteger(dict["ram_bytes"]) == Int64(16 << 30))
        #expect(jsonInteger(dict["free_disk_bytes"]) == Int64(3 << 29))
    }

    @Test func jsonReportEncodesMissingValuesAsExplicitNull() throws {
        let info = SystemInfo(model: nil, chip: nil, gpu: nil, ram: 8 << 30, os: "macOS", freeDisk: nil)
        let json = try info.jsonReport()
        let dict = try #require(
            JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any]
        )

        #expect(dict.count == 7)
        #expect(dict["model"] is NSNull)
        #expect(dict["chip"] is NSNull)
        #expect(dict["gpu"] is NSNull)
        #expect(dict["free_disk_bytes"] is NSNull)
        #expect(jsonInteger(dict["ram_bytes"]) == Int64(8 << 30))
        #expect(dict["os"] as? String == "macOS")
        #expect(dict["swiftlet_version"] as? String == SwiftletVersion.string)
    }
}
