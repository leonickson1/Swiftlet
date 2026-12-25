import Foundation
import Testing
@testable import SwiftletCore

/// Covers deterministic, component-bounded `Checkpoint.quantSpec` resolution,
/// non-trapping shape/bounds validation in `Checkpoint.dequantized` and
/// `moduleWeightSlice`, positive `group_size` validation in
/// `Checkpoint.quantization(fromConfig:)`, and strict `model.safetensors.index.json`
/// parsing shared by `Checkpoint` and `StreamingInstaller`.
@Suite struct CheckpointQuantAndIndexValidationTests {
    static let fixturesDir = MetalModelTests.fixturesDir

    private static func makeTempDir(prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("\(prefix)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private static func writeJSON(_ object: Any, to url: URL) throws {
        let data = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
        try data.write(to: url)
    }

    /// Writes a minimal synthetic single-file checkpoint containing one affine
    /// quantized module and/or plain tensors.
    private static func makeSyntheticCheckpoint(
        prefix: String,
        quantization: [String: Any]?,
        tensors: [(name: String, dtype: String, shape: [Int], bytes: Data)]
    ) throws -> URL {
        let dir = try makeTempDir(prefix: prefix)
        var cfg: [String: Any] = ["model_type": "qwen3_next"]
        if let quantization { cfg["quantization"] = quantization }
        try writeJSON(cfg, to: dir.appendingPathComponent("config.json"))
        try SafetensorsFile.write(to: dir.appendingPathComponent("model.safetensors"), tensors: tensors)
        return dir
    }

    private static func u32Data(_ values: [UInt32]) -> Data {
        values.withUnsafeBytes { Data($0) }
    }

    private static func f32Data(_ values: [Float]) -> Data {
        values.withUnsafeBytes { Data($0) }
    }

    // MARK: - quantSpec specificity & component-boundary matching

    @Test func quantSpecPrefersMostSpecificComponentSuffixDeterministically() {
        let defaultSpec = Checkpoint.QuantSpec(groupSize: 64, bits: 4)
        let gateSpec = Checkpoint.QuantSpec(groupSize: 16, bits: 2)
        let mlpGateSpec = Checkpoint.QuantSpec(groupSize: 32, bits: 4)
        let layer0GateSpec = Checkpoint.QuantSpec(groupSize: 64, bits: 8)

        // Include extra keys to vary dictionary layout across iterations.
        for noise in 0..<24 {
            var overrides: [String: Checkpoint.QuantSpec] = [
                "gate": gateSpec,
                "mlp.gate": mlpGateSpec,
                "model.layers.0.mlp.gate": layer0GateSpec,
            ]
            for i in 0..<noise {
                overrides["model.layers.\(i + 100).self_attn.q_proj"] = Checkpoint.QuantSpec(groupSize: 64, bits: 8)
            }

            let exact = Checkpoint.quantSpec(
                for: "model.layers.0.mlp.gate", default: defaultSpec, overrides: overrides)
            #expect(exact?.bits == 8 && exact?.groupSize == 64)

            let prefixed = Checkpoint.quantSpec(
                for: "language_model.model.layers.0.mlp.gate", default: defaultSpec, overrides: overrides)
            #expect(prefixed?.bits == 8 && prefixed?.groupSize == 64)

            let otherLayer = Checkpoint.quantSpec(
                for: "model.layers.1.mlp.gate", default: defaultSpec, overrides: overrides)
            #expect(otherLayer?.bits == 4 && otherLayer?.groupSize == 32)

            // `shared_expert_gate` must never match override `"gate"`.
            let sharedGate = Checkpoint.quantSpec(
                for: "model.layers.0.mlp.shared_expert_gate", default: defaultSpec, overrides: overrides)
            #expect(sharedGate?.bits == 4 && sharedGate?.groupSize == 64)
        }
    }

    @Test func quantSpecRespectsDotSegmentBoundariesAndRejectsEmptyKeys() {
        let defaultSpec = Checkpoint.QuantSpec(groupSize: 64, bits: 4)
        let overrideSpec = Checkpoint.QuantSpec(groupSize: 64, bits: 8)

        let gateOverrides: [String: Checkpoint.QuantSpec] = [
            "": Checkpoint.QuantSpec(groupSize: 16, bits: 2),
            "gate": overrideSpec,
        ]
        // Mid-identifier suffix must not match.
        #expect(Checkpoint.quantSpec(
            for: "model.layers.0.mlp.shared_expert_gate", default: defaultSpec, overrides: gateOverrides)?.bits == 4)
        #expect(Checkpoint.quantSpec(
            for: "model.layers.5.mlp.gate", default: defaultSpec, overrides: gateOverrides)?.bits == 8)

        // Mid-number suffix `"0.mlp.gate"` must not match `"model.layers.10.mlp.gate"`.
        let layer0Overrides: [String: Checkpoint.QuantSpec] = [
            "": Checkpoint.QuantSpec(groupSize: 16, bits: 2),
            "0.mlp.gate": overrideSpec,
        ]
        #expect(Checkpoint.quantSpec(
            for: "model.layers.10.mlp.gate", default: defaultSpec, overrides: layer0Overrides)?.bits == 4)
        #expect(Checkpoint.quantSpec(
            for: "model.layers.0.mlp.gate", default: defaultSpec, overrides: layer0Overrides)?.bits == 8)

        // Empty query path falls back to default instead of matching any override.
        #expect(Checkpoint.quantSpec(for: "", default: defaultSpec, overrides: gateOverrides)?.bits == 4)
    }

    @Test func quantSpecMatchesPrefixedConfigKeysDeterministically() {
        let defaultSpec = Checkpoint.QuantSpec(groupSize: 64, bits: 4)
        let overrides: [String: Checkpoint.QuantSpec] = [
            "mlp.gate": Checkpoint.QuantSpec(groupSize: 32, bits: 4),
            "language_model.model.layers.0.mlp.gate": Checkpoint.QuantSpec(groupSize: 64, bits: 8),
            "outer.language_model.model.layers.0.mlp.gate": Checkpoint.QuantSpec(groupSize: 16, bits: 2),
            "language_model.model.layers.0.mlp.shared_expert_gate": Checkpoint.QuantSpec(groupSize: 64, bits: 8),
        ]

        // Prefixed full-path match beats shorter suffix and minimal extra prefix wins.
        let resolved = Checkpoint.quantSpec(
            for: "model.layers.0.mlp.gate", default: defaultSpec, overrides: overrides)
        #expect(resolved?.bits == 8 && resolved?.groupSize == 64)

        // Unrelated suffix query `"gate"` must not match `...shared_expert_gate`, and
        // matches `mlp.gate` via component suffix.
        let gateOnly = Checkpoint.quantSpec(
            for: "gate", default: defaultSpec, overrides: [
                "language_model.model.layers.0.mlp.shared_expert_gate": Checkpoint.QuantSpec(groupSize: 64, bits: 8),
            ])
        #expect(gateOnly?.bits == 4 && gateOnly?.groupSize == 64)
    }

    // MARK: - Non-positive group_size refusal

    @Test(arguments: [0, -32])
    func nonPositiveGroupSizeIsRefusedAtConfigParse(_ badGroupSize: Int) throws {
        #expect(throws: Checkpoint.Error.self) {
            _ = try Checkpoint.quantization(fromConfig: [
                "quantization": ["group_size": badGroupSize, "bits": 4],
            ])
        }
        #expect(throws: Checkpoint.Error.self) {
            _ = try Checkpoint.quantization(fromConfig: [
                "quantization": [
                    "group_size": 32, "bits": 4,
                    "model.layers.0.mlp.gate": ["group_size": badGroupSize, "bits": 8],
                ],
            ])
        }
    }

    // MARK: - Dequantization and slice shape/bounds validation

    @Test func nonDivisibleLogicalWidthThrowsBadShapeInsteadOfTrapping() throws {
        // 4-bit: 3 U32 words/row -> 24 logical columns, not divisible by group_size 32.
        let dir = try Self.makeSyntheticCheckpoint(
            prefix: "ckpt-indivisible",
            quantization: ["group_size": 32, "bits": 4],
            tensors: [
                ("m.weight", "U32", [2, 3], Self.u32Data([UInt32](repeating: 0, count: 6))),
                ("m.scales", "F32", [2, 1], Self.f32Data([1, 1])),
                ("m.biases", "F32", [2, 1], Self.f32Data([0, 0])),
            ])
        defer { try? FileManager.default.removeItem(at: dir) }
        let ckpt = try Checkpoint(dir: dir)
        #expect(throws: Checkpoint.Error.self) { _ = try ckpt.moduleWeight("m") }
        #expect(throws: Checkpoint.Error.self) { _ = try ckpt.moduleWeightSlice("m", rowRange: 0..<1) }
    }

    @Test func mismatchedScalesOrBiasesShapeThrowsBadShapeInsteadOfTrappingOrCorrupting() throws {
        // 4-bit: 8 U32 words/row -> 64 logical columns, group_size 32 -> 2 groups/row, 2 rows -> 4 group elements.
        let weight = ("m.weight", "U32", [2, 8], Self.u32Data([UInt32](repeating: 0, count: 16)))
        let validScales = ("m.scales", "F32", [2, 2], Self.f32Data([Float](repeating: 1, count: 4)))
        let validBiases = ("m.biases", "F32", [2, 2], Self.f32Data([Float](repeating: 0, count: 4)))

        let badCases: [[(name: String, dtype: String, shape: [Int], bytes: Data)]] = [
            // Truncated scales (previously hit withTensorBytes precondition).
            [weight, ("m.scales", "F32", [2, 1], Self.f32Data([1, 1])), validBiases],
            // Extra scales (e.g. group_size mismatch — previously silently misread scales).
            [weight, ("m.scales", "F32", [2, 4], Self.f32Data([Float](repeating: 1, count: 8))), validBiases],
            // Truncated biases.
            [weight, validScales, ("m.biases", "F32", [1, 2], Self.f32Data([0, 0]))],
            // Transposed scales with matching element count (4) but wrong trailing group dimension.
            [weight, ("m.scales", "F32", [4, 1], Self.f32Data([Float](repeating: 1, count: 4))), validBiases],
        ]

        for (idx, tensors) in badCases.enumerated() {
            let dir = try Self.makeSyntheticCheckpoint(
                prefix: "ckpt-bad-sb-\(idx)",
                quantization: ["group_size": 32, "bits": 4],
                tensors: tensors)
            defer { try? FileManager.default.removeItem(at: dir) }
            let ckpt = try Checkpoint(dir: dir)
            #expect(throws: Checkpoint.Error.self) { _ = try ckpt.moduleWeight("m") }
            #expect(throws: Checkpoint.Error.self) { _ = try ckpt.moduleWeightSlice("m", rowRange: 0..<2) }
        }
    }

    @Test func outOfBoundsRowRangeAndZeroDimPlainWeightThrowBadShape() throws {
        // Quantized 2-row module + plain 2-row module + plain 0-D scalar tensor.
        let dir = try Self.makeSyntheticCheckpoint(
            prefix: "ckpt-row-bounds",
            quantization: ["group_size": 32, "bits": 4],
            tensors: [
                ("q.weight", "U32", [2, 4], Self.u32Data([UInt32](repeating: 0, count: 8))),
                ("q.scales", "F32", [2, 1], Self.f32Data([1, 1])),
                ("q.biases", "F32", [2, 1], Self.f32Data([0, 0])),
                ("p.weight", "F32", [2, 4], Self.f32Data([1, 2, 3, 4, 5, 6, 7, 8])),
                ("scalar.weight", "F32", [], Self.f32Data([42])),
            ])
        defer { try? FileManager.default.removeItem(at: dir) }
        let ckpt = try Checkpoint(dir: dir)

        // Empty slices at valid boundaries succeed.
        #expect(try ckpt.moduleWeightSlice("q", rowRange: 0..<0).isEmpty)
        #expect(try ckpt.moduleWeightSlice("q", rowRange: 2..<2).isEmpty)
        #expect(try ckpt.moduleWeightSlice("p", rowRange: 0..<0).isEmpty)
        #expect(try ckpt.moduleWeightSlice("p", rowRange: 2..<2).isEmpty)

        // Out-of-bounds slices throw Checkpoint.Error instead of trapping.
        for bad in [-1..<1, 0..<3, 2..<3, 3..<4] {
            #expect(throws: Checkpoint.Error.self) { _ = try ckpt.moduleWeightSlice("q", rowRange: bad) }
            #expect(throws: Checkpoint.Error.self) { _ = try ckpt.moduleWeightSlice("p", rowRange: bad) }
        }

        // 0-D scalar tensor throws badShape instead of force-unwrapping shape.last!.
        #expect(throws: Checkpoint.Error.self) { _ = try ckpt.moduleWeightSlice("scalar", rowRange: 0..<1) }
    }

    // MARK: - model.safetensors.index.json validation and sharded loading

    @Test(arguments: [
        "not json at all",
        "[]",
        "{}",
        "{\"weight_map\": []}",
        "{\"weight_map\": {\"a\": 123}}",
        "{\"weight_map\": {}}",
        "{\"weight_map\": {\"a\": \"\"}}",
        "{\"weight_map\": {\"\": \"model-00001-of-00001.safetensors\"}}",
    ])
    func malformedShardIndexIsRefusedByNameInsteadOfFallingBack(_ indexBody: String) throws {
        let dir = try Self.makeTempDir(prefix: "ckpt-bad-index")
        defer { try? FileManager.default.removeItem(at: dir) }
        try Self.writeJSON(["model_type": "qwen3_next"], to: dir.appendingPathComponent("config.json"))
        try Data(indexBody.utf8).write(to: dir.appendingPathComponent("model.safetensors.index.json"))

        do {
            _ = try Checkpoint(dir: dir)
            Issue.record("malformed model.safetensors.index.json was accepted: \(indexBody)")
        } catch Checkpoint.Error.malformedIndex(let path, let reason) {
            #expect(path.hasSuffix("model.safetensors.index.json"))
            #expect(!reason.isEmpty)
            #expect(Checkpoint.Error.malformedIndex(path: path, reason: reason).description
                .contains("model.safetensors.index.json"))
        } catch {
            Issue.record("expected Checkpoint.Error.malformedIndex for \(indexBody), got \(error)")
        }
    }

    @Test func streamingInstallerRefusesMalformedShardIndexByName() throws {
        let src = try Self.makeTempDir(prefix: "stream-bad-index-src")
        let out = FileManager.default.temporaryDirectory
            .appendingPathComponent("stream-bad-index-out-\(UUID().uuidString).qpack")
        defer {
            try? FileManager.default.removeItem(at: src)
            try? FileManager.default.removeItem(at: out)
        }
        // Copy a valid config.json from the tiny fixture so step 1 succeeds and step 2 reads the index.
        try FileManager.default.copyItem(
            at: Self.fixturesDir.appendingPathComponent("tiny-model-q4/config.json"),
            to: src.appendingPathComponent("config.json"))
        try Data("{\"weight_map\": {}}".utf8)
            .write(to: src.appendingPathComponent("model.safetensors.index.json"))

        let installer = StreamingInstaller(source: .localDirectory(src), outputDir: out)
        installer.log = { _ in }
        do {
            try installer.install()
            Issue.record("StreamingInstaller accepted an empty weight_map index")
        } catch Checkpoint.Error.malformedIndex(let path, _) {
            #expect(path == "model.safetensors.index.json")
        } catch {
            Issue.record("expected Checkpoint.Error.malformedIndex, got \(error)")
        }
    }

    @Test func validShardedCheckpointOpensAndDequantizesAcrossShards() throws {
        let dir = try Self.makeTempDir(prefix: "ckpt-sharded-ok")
        defer { try? FileManager.default.removeItem(at: dir) }

        // 8-bit: 4 elements per U32 word, 2 words/row -> 8 logical cols, group_size 4 -> 2 groups/row.
        // Row 0: q = [1, 2, 3, 4 | 5, 6, 7, 8], scale = [2.0, 0.5], bias = [1.0, -1.0]
        //   -> [3, 5, 7, 9, 1.5, 2.0, 2.5, 3.0]
        // Row 1: q = [0, 1, 0, 1 | 2, 2, 2, 2], scale = [10.0, 1.0], bias = [0.0, 3.0]
        //   -> [0, 10, 0, 10, 5, 5, 5, 5]
        let word00: UInt32 = 1 | (2 << 8) | (3 << 16) | (4 << 24)
        let word01: UInt32 = 5 | (6 << 8) | (7 << 16) | (8 << 24)
        let word10: UInt32 = 0 | (1 << 8) | (0 << 16) | (1 << 24)
        let word11: UInt32 = 2 | (2 << 8) | (2 << 16) | (2 << 24)

        try Self.writeJSON([
            "model_type": "qwen3_next",
            "quantization": ["group_size": 4, "bits": 8],
        ], to: dir.appendingPathComponent("config.json"))

        try SafetensorsFile.write(
            to: dir.appendingPathComponent("model-00001-of-00002.safetensors"),
            tensors: [("m.weight", "U32", [2, 2], Self.u32Data([word00, word01, word10, word11]))])
        try SafetensorsFile.write(
            to: dir.appendingPathComponent("model-00002-of-00002.safetensors"),
            tensors: [
                ("m.scales", "F32", [2, 2], Self.f32Data([2.0, 0.5, 10.0, 1.0])),
                ("m.biases", "F32", [2, 2], Self.f32Data([1.0, -1.0, 0.0, 3.0])),
            ])
        try Self.writeJSON([
            "weight_map": [
                "m.weight": "model-00001-of-00002.safetensors",
                "m.scales": "model-00002-of-00002.safetensors",
                "m.biases": "model-00002-of-00002.safetensors",
            ],
        ], to: dir.appendingPathComponent("model.safetensors.index.json"))

        let ckpt = try Checkpoint(dir: dir)
        let whole = try ckpt.moduleWeight("m")
        let expected: [Float] = [
            3, 5, 7, 9, 1.5, 2.0, 2.5, 3.0,
            0, 10, 0, 10, 5, 5, 5, 5,
        ]
        #expect(whole == expected)
        #expect(try ckpt.moduleWeightSlice("m", rowRange: 1..<2) == Array(expected[8..<16]))
    }
}
