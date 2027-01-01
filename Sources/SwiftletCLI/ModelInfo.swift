import Foundation
import SwiftletCore

/// Shared JSON encoder for CLI `--json` reports: one pretty-printed object with
/// sorted keys and unescaped forward slashes.
func encodeCLIJSON<T: Encodable>(_ value: T) throws -> String {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
    let data = try encoder.encode(value)
    return String(decoding: data, as: UTF8.self)
}

extension SystemInfo: Encodable {
    enum CodingKeys: String, CodingKey {
        case chip
        case freeDiskBytes = "free_disk_bytes"
        case gpu
        case model
        case os
        case ramBytes = "ram_bytes"
        case swiftletVersion = "swiftlet_version"
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        // Use encode(_:forKey:) rather than encodeIfPresent so nil values
        // emit explicit JSON null instead of being omitted.
        try container.encode(model, forKey: .model)
        try container.encode(chip, forKey: .chip)
        try container.encode(gpu, forKey: .gpu)
        try container.encode(ram, forKey: .ramBytes)
        try container.encode(os, forKey: .os)
        try container.encode(freeDisk, forKey: .freeDiskBytes)
        try container.encode(version, forKey: .swiftletVersion)
    }
}

/// The model budget summary reported by `swiftlet info`, in both text and JSON forms.
struct ModelInfo: Equatable, Sendable {
    let config: ArchConfig
    var version = SwiftletVersion.string

    static func resolve(_ modelKey: String) throws -> ArchConfig? {
        var isDirectory: ObjCBool = false
        if FileManager.default.fileExists(atPath: modelKey, isDirectory: &isDirectory), isDirectory.boolValue {
            let dir = URL(fileURLWithPath: modelKey, isDirectory: true)
            let q = try QwenConfig(url: dir.appendingPathComponent("config.json"))
            return try ArchConfig(qwenConfig: q, name: dir.lastPathComponent, repackSource: modelKey)
        }
        return ArchConfig.known[modelKey]
    }

    var report: String {
        let cfg = config
        var lines = [
            "\(cfg.name)  [\(cfg.family.rawValue)]",
            "  layers: \(cfg.layerCount) (\(cfg.linearLayerCount) DeltaNet + \(cfg.fullAttentionLayerCount) GQA), hidden \(cfg.hiddenSize), vocab \(cfg.vocabSize)",
            "  experts: \(cfg.expertCount) x \(cfg.layerCount) layers = \(cfg.routedExpertTotal) blobs, top-\(cfg.expertTopK) + 1 shared",
            "  expert blob (int4 g64): \(mib(cfg.expertBlobBytesInt4G64)) -> layer file ~\(gib(cfg.expertBlobBytesInt4G64 * cfg.expertCount))",
            "  expert pool on SSD: ~\(gib(cfg.expertBlobBytesInt4G64 * cfg.routedExpertTotal))",
        ]
        if let table = cfg.ngramBudgetInt4G64 {
            lines.append("  n-gram table on SSD: ~\(gib(table.bytes)), \(table.rowsPerToken) rows per token")
        }
        lines.append(contentsOf: [
            "  cold IO per token: \(cfg.routedFetchesPerToken) fetches, ~\(mib(cfg.expertBlobBytesInt4G64 * cfg.routedFetchesPerToken))",
            "  KV per token (fp16, GQA layers only): \(cfg.kvBytesPerToken) B; 8K ctx = \(mib(cfg.kvBytesPerToken * 8192))",
            "  DeltaNet fixed state: \(mib(cfg.deltaNetStateBytes))",
            "  repack source: \(cfg.repackSource)",
        ])
        return lines.joined(separator: "\n")
    }

    func jsonReport() throws -> String {
        try encodeCLIJSON(self)
    }
}

extension ModelInfo: Encodable {
    enum CodingKeys: String, CodingKey {
        case coldIOBytesPerToken = "cold_io_bytes_per_token"
        case coldIOFetchesPerToken = "cold_io_fetches_per_token"
        case deltanetLayers = "deltanet_layers"
        case deltanetStateBytes = "deltanet_state_bytes"
        case expertBlobBytes = "expert_blob_bytes"
        case expertPoolBytes = "expert_pool_bytes"
        case expertTopK = "expert_top_k"
        case expertsPerLayer = "experts_per_layer"
        case family
        case gqaLayers = "gqa_layers"
        case hiddenSize = "hidden_size"
        case kvBytes8kCtx = "kv_bytes_8k_ctx"
        case kvBytesPerToken = "kv_bytes_per_token"
        case layerFileBytes = "layer_file_bytes"
        case layers
        case name
        case ngramRowsPerToken = "ngram_rows_per_token"
        case ngramTableBytes = "ngram_table_bytes"
        case repackSource = "repack_source"
        case routedExpertBlobs = "routed_expert_blobs"
        case sharedExpertsPerLayer = "shared_experts_per_layer"
        case swiftletVersion = "swiftlet_version"
        case vocabSize = "vocab_size"
    }

    func encode(to encoder: Encoder) throws {
        let cfg = config
        let ngram = cfg.ngramBudgetInt4G64
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(cfg.name, forKey: .name)
        try container.encode(cfg.family.rawValue, forKey: .family)
        try container.encode(cfg.layerCount, forKey: .layers)
        try container.encode(cfg.linearLayerCount, forKey: .deltanetLayers)
        try container.encode(cfg.fullAttentionLayerCount, forKey: .gqaLayers)
        try container.encode(cfg.hiddenSize, forKey: .hiddenSize)
        try container.encode(cfg.vocabSize, forKey: .vocabSize)
        try container.encode(cfg.expertCount, forKey: .expertsPerLayer)
        try container.encode(cfg.routedExpertTotal, forKey: .routedExpertBlobs)
        try container.encode(cfg.expertTopK, forKey: .expertTopK)
        try container.encode(1, forKey: .sharedExpertsPerLayer)
        try container.encode(cfg.expertBlobBytesInt4G64, forKey: .expertBlobBytes)
        try container.encode(cfg.expertBlobBytesInt4G64 * cfg.expertCount, forKey: .layerFileBytes)
        try container.encode(cfg.expertBlobBytesInt4G64 * cfg.routedExpertTotal, forKey: .expertPoolBytes)
        // Always emit n-gram keys (explicit JSON null when the model has no n-gram table).
        try container.encode(ngram?.bytes, forKey: .ngramTableBytes)
        try container.encode(ngram?.rowsPerToken, forKey: .ngramRowsPerToken)
        try container.encode(cfg.routedFetchesPerToken, forKey: .coldIOFetchesPerToken)
        try container.encode(cfg.expertBlobBytesInt4G64 * cfg.routedFetchesPerToken, forKey: .coldIOBytesPerToken)
        try container.encode(cfg.kvBytesPerToken, forKey: .kvBytesPerToken)
        try container.encode(cfg.kvBytesPerToken * 8192, forKey: .kvBytes8kCtx)
        try container.encode(cfg.deltaNetStateBytes, forKey: .deltanetStateBytes)
        try container.encode(cfg.repackSource, forKey: .repackSource)
        try container.encode(version, forKey: .swiftletVersion)
    }
}

enum ReportArgumentError: Error, Equatable, Sendable, CustomStringConvertible {
    case unknownFlag(command: String, flag: String)
    case unexpectedArgument(command: String, argument: String)
    case missingModel

    var description: String {
        switch self {
        case .unknownFlag(let command, let flag):
            "unknown flag \(String(reflecting: flag)) for \(command)"
        case .unexpectedArgument(let command, let argument):
            "unexpected argument \(String(reflecting: argument)) for \(command)"
        case .missingModel:
            "missing model name or path for info"
        }
    }
}

struct SysinfoOptions: Equatable, Sendable {
    let json: Bool
}

struct InfoOptions: Equatable, Sendable {
    let modelKey: String
    let json: Bool
}

func parseSysinfoArguments(_ arguments: ArraySlice<String>) throws -> SysinfoOptions {
    var json = false
    for arg in arguments {
        if arg == "--json" {
            json = true
        } else if arg.hasPrefix("-") {
            throw ReportArgumentError.unknownFlag(command: "sysinfo", flag: arg)
        } else {
            throw ReportArgumentError.unexpectedArgument(command: "sysinfo", argument: arg)
        }
    }
    return SysinfoOptions(json: json)
}

func parseInfoArguments(_ arguments: ArraySlice<String>) throws -> InfoOptions {
    var json = false
    var modelKey: String?
    var endOfOptions = false
    for arg in arguments {
        if !endOfOptions && arg == "--" {
            endOfOptions = true
            continue
        }
        if !endOfOptions && arg == "--json" {
            json = true
        } else if !endOfOptions && arg.hasPrefix("-") {
            throw ReportArgumentError.unknownFlag(command: "info", flag: arg)
        } else if modelKey == nil {
            modelKey = arg
        } else {
            throw ReportArgumentError.unexpectedArgument(command: "info", argument: arg)
        }
    }
    guard let modelKey else { throw ReportArgumentError.missingModel }
    return InfoOptions(modelKey: modelKey, json: json)
}
