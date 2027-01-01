import Foundation
import SwiftletCore
import Testing
@testable import SwiftletCLI

func isSnakeCase(_ key: String) -> Bool {
    guard let first = key.first, first.isASCII && first.isLowercase else { return false }
    return key.allSatisfy { ch in
        ch.isASCII && (ch.isLowercase || ch.isNumber || ch == "_")
    }
}

/// Extracts top-level keys in textual order from pretty-printed JSON output.
func topLevelJSONKeys(in json: String) -> [String] {
    json.split(separator: "\n").compactMap { line in
        let trimmed = line.drop(while: { $0 == " " })
        guard trimmed.hasPrefix("\"") else { return nil }
        let rest = trimmed.dropFirst()
        guard let endQuote = rest.firstIndex(of: "\"") else { return nil }
        return String(rest[..<endQuote])
    }
}

/// Returns the exact Int64 value only if the JSON value is a real integer (not a Bool or float).
func jsonInteger(_ value: Any?) -> Int64? {
    guard let number = value as? NSNumber else { return nil }
    if CFGetTypeID(number) == CFBooleanGetTypeID() { return nil }
    let objCType = String(cString: number.objCType)
    guard ["c", "s", "i", "l", "q", "C", "S", "I", "L", "Q"].contains(objCType) else {
        return nil
    }
    return number.int64Value
}

@Suite struct ModelInfoTests {
    static let expectedKeys = [
        "cold_io_bytes_per_token",
        "cold_io_fetches_per_token",
        "deltanet_layers",
        "deltanet_state_bytes",
        "expert_blob_bytes",
        "expert_pool_bytes",
        "expert_top_k",
        "experts_per_layer",
        "family",
        "gqa_layers",
        "hidden_size",
        "kv_bytes_8k_ctx",
        "kv_bytes_per_token",
        "layer_file_bytes",
        "layers",
        "name",
        "ngram_rows_per_token",
        "ngram_table_bytes",
        "repack_source",
        "routed_expert_blobs",
        "shared_experts_per_layer",
        "swiftlet_version",
        "vocab_size",
    ]

    @Test func jsonReportWithNgramHasAllFactsSortedAndIntegers() throws {
        let cfg = ArchConfig.qwen4_35B
        let info = ModelInfo(config: cfg, version: "9.8.7")
        let json = try info.jsonReport()
        #expect(!json.contains("\\/"))

        let dict = try #require(
            JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any]
        )
        #expect(dict.keys.sorted() == Self.expectedKeys)
        for key in dict.keys {
            #expect(isSnakeCase(key), "key \(key) should be snake_case")
        }
        #expect(topLevelJSONKeys(in: json) == Self.expectedKeys)

        #expect(dict["name"] as? String == cfg.name)
        #expect(dict["family"] as? String == cfg.family.rawValue)
        #expect(dict["repack_source"] as? String == cfg.repackSource)
        #expect(dict["swiftlet_version"] as? String == "9.8.7")

        #expect(jsonInteger(dict["layers"]) == Int64(cfg.layerCount))
        #expect(jsonInteger(dict["deltanet_layers"]) == Int64(cfg.linearLayerCount))
        #expect(jsonInteger(dict["gqa_layers"]) == Int64(cfg.fullAttentionLayerCount))
        #expect(jsonInteger(dict["hidden_size"]) == Int64(cfg.hiddenSize))
        #expect(jsonInteger(dict["vocab_size"]) == Int64(cfg.vocabSize))
        #expect(jsonInteger(dict["experts_per_layer"]) == Int64(cfg.expertCount))
        #expect(jsonInteger(dict["routed_expert_blobs"]) == Int64(cfg.routedExpertTotal))
        #expect(jsonInteger(dict["expert_top_k"]) == Int64(cfg.expertTopK))
        #expect(jsonInteger(dict["shared_experts_per_layer"]) == 1)
        #expect(jsonInteger(dict["expert_blob_bytes"]) == Int64(cfg.expertBlobBytesInt4G64))
        #expect(jsonInteger(dict["layer_file_bytes"]) == Int64(cfg.expertBlobBytesInt4G64 * cfg.expertCount))
        #expect(jsonInteger(dict["expert_pool_bytes"]) == Int64(cfg.expertBlobBytesInt4G64 * cfg.routedExpertTotal))
        #expect(jsonInteger(dict["cold_io_fetches_per_token"]) == Int64(cfg.routedFetchesPerToken))
        #expect(jsonInteger(dict["cold_io_bytes_per_token"]) == Int64(cfg.expertBlobBytesInt4G64 * cfg.routedFetchesPerToken))
        #expect(jsonInteger(dict["kv_bytes_per_token"]) == Int64(cfg.kvBytesPerToken))
        #expect(jsonInteger(dict["kv_bytes_8k_ctx"]) == Int64(cfg.kvBytesPerToken * 8192))
        #expect(jsonInteger(dict["deltanet_state_bytes"]) == Int64(cfg.deltaNetStateBytes))

        let table = try #require(cfg.ngramBudgetInt4G64)
        #expect(jsonInteger(dict["ngram_table_bytes"]) == Int64(table.bytes))
        #expect(jsonInteger(dict["ngram_rows_per_token"]) == Int64(table.rowsPerToken))
    }

    @Test func jsonReportWithoutNgramEncodesExplicitNull() throws {
        let info = ModelInfo(config: .qwen3Next80B)
        let json = try info.jsonReport()
        let dict = try #require(
            JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any]
        )

        #expect(dict.keys.sorted() == Self.expectedKeys)
        #expect(dict["ngram_table_bytes"] is NSNull)
        #expect(dict["ngram_rows_per_token"] is NSNull)
        #expect(dict["swiftlet_version"] as? String == SwiftletVersion.string)
    }

    @Test func textReportKeepsExistingFormat() {
        let qwen4Report = ModelInfo(config: .qwen4_35B).report
        #expect(qwen4Report.contains("Qwen4-35B-A3B  [qwen4_moe]"))
        #expect(qwen4Report.contains("n-gram table on SSD:"))
        #expect(qwen4Report.contains("repack source: Leonickson/Qwen4-35B-A3B-qpack"))

        let qwen3Report = ModelInfo(config: .qwen3Next80B).report
        #expect(qwen3Report.contains("Qwen3-Next-80B-A3B-Instruct  [qwen3_next]"))
        #expect(!qwen3Report.contains("n-gram table on SSD:"))
    }

    @Test func resolvesCheckpointDirectoryFixture() throws {
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let fixturePath = repoRoot.appendingPathComponent("fixtures/tiny-model-qwen4").path
        let cfg = try #require(try ModelInfo.resolve(fixturePath))
        let json = try ModelInfo(config: cfg).jsonReport()
        let dict = try #require(
            JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any]
        )
        #expect(dict["name"] as? String == "tiny-model-qwen4")
        #expect(dict["family"] as? String == "qwen4_moe")
        #expect(dict["repack_source"] as? String == fixturePath)
        #expect(jsonInteger(dict["ngram_rows_per_token"]) == 4)
    }
}

@Suite struct ReportArgumentsTests {
    @Test func sysinfoAcceptsNoArgsOrJsonFlag() throws {
        #expect(try parseSysinfoArguments([]) == SysinfoOptions(json: false))
        #expect(try parseSysinfoArguments(["--json"]) == SysinfoOptions(json: true))
    }

    @Test(arguments: ["--bogus", "-j", "--format", "--"])
    func sysinfoRejectsUnknownFlags(flag: String) {
        #expect(throws: ReportArgumentError.unknownFlag(command: "sysinfo", flag: flag)) {
            try parseSysinfoArguments([flag][...])
        }
    }

    @Test func sysinfoRejectsUnexpectedPositionalArgument() {
        #expect(throws: ReportArgumentError.unexpectedArgument(command: "sysinfo", argument: "extra")) {
            try parseSysinfoArguments(["--json", "extra"])
        }
    }

    @Test func infoAcceptsJsonBeforeOrAfterModel() throws {
        #expect(try parseInfoArguments(["qwen4-35b"]) == InfoOptions(modelKey: "qwen4-35b", json: false))
        #expect(try parseInfoArguments(["qwen4-35b", "--json"]) == InfoOptions(modelKey: "qwen4-35b", json: true))
        #expect(try parseInfoArguments(["--json", "qwen4-35b"]) == InfoOptions(modelKey: "qwen4-35b", json: true))
        #expect(try parseInfoArguments(["--json", "fixtures/tiny-model"]) == InfoOptions(modelKey: "fixtures/tiny-model", json: true))
        #expect(try parseInfoArguments(["--json", "--", "-weird"]) == InfoOptions(modelKey: "-weird", json: true))
    }

    @Test func infoRejectsMissingModel() {
        #expect(throws: ReportArgumentError.missingModel) {
            try parseInfoArguments([])
        }
        #expect(throws: ReportArgumentError.missingModel) {
            try parseInfoArguments(["--json"])
        }
    }

    @Test(arguments: ["--bogus", "-j", "--pretty"])
    func infoRejectsUnknownFlagsInAnyPosition(flag: String) {
        #expect(throws: ReportArgumentError.unknownFlag(command: "info", flag: flag)) {
            try parseInfoArguments(["qwen4-35b", flag][...])
        }
        #expect(throws: ReportArgumentError.unknownFlag(command: "info", flag: flag)) {
            try parseInfoArguments([flag, "qwen4-35b"][...])
        }
    }

    @Test func infoRejectsExtraPositionalArguments() {
        #expect(throws: ReportArgumentError.unexpectedArgument(command: "info", argument: "extra")) {
            try parseInfoArguments(["qwen4-35b", "extra"])
        }
    }
}
