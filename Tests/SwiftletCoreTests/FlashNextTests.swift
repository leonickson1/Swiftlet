import Foundation
import Testing
import Tokenizers
@testable import SwiftletCore

@Suite struct FlashNextTests {
    @Test func presetMatchesCheckpointDimensions() throws {
        let c = try #require(ArchConfig.known["qwen3.8-flash-next"])
        #expect(c.family == .qwen4Moe)
        #expect(c.repackSource == "mlx-community/Qwen3.8-Flash-Next-4bit")
        #expect(c.hiddenSize == 2560 && c.maxPositionEmbeddings == 262_144)
        #expect(c.linearLayerCount == 36 && c.fullAttentionLayerCount == 12)
        #expect(c.attnHeads == 24 && c.linearVHeads == 48)
        #expect(c.expertCount == 512 && c.expertTopK == 10)
        #expect(c.moeIntermediateSize == 640 && c.sharedExpertIntermediateSize == 640)
        let n = try #require(c.ngram)
        #expect(n.layers == [1] && n.headDim == 160)
        // The tables in the checkpoint have prime sizes. Only the stored
        // shards include padding to a multiple of 128.
        let hash = NGramHash(config: n, vocabSize: c.vocabSize, pleIndex: 0)
        #expect(hash.headSizes.count == 16)
        #expect(hash.headSizes.first == 20_000_003)
        #expect(hash.headSizes.reduce(0, +) == 320_001_446)
    }

    @Test(arguments: [false, true])
    func tinyFlashNextMatchesQwen4(split: Bool) throws {
        try Self.withTinyModel(split: split) { dir in
            let model = try QwenCPUModel(modelDir: dir)
            #expect(model.config.modelType == "qwen4_exp_text")
            #expect(model.config.isQwen4)
            let arch = try ArchConfig(qwenConfig: model.config, name: "tiny", repackSource: dir.path)
            #expect(arch.family == .qwen4Moe)

            let fixtures = FixtureForwardTests.fixturesDir
            let reference = try SafetensorsFile(url: fixtures.appendingPathComponent("tiny_forward_qwen4.safetensors"))
            let result = try model.forward(tokens: reference.ints("input_ids"))
            #expect(FixtureForwardTests.maxAbsDiff(result.logits, try reference.floats("logits")) < 0.05)
            let manifest = try JSONSerialization.jsonObject(
                with: Data(contentsOf: fixtures.appendingPathComponent("tiny_forward_qwen4.json"))
            ) as? [String: Any]
            let greedy = try #require(manifest?["greedy_next_tokens"] as? [Int])
            #expect(result.greedy == greedy)
        }
    }

    @Test func rejectsWrongShardWidthWithoutAdvancingHistory() throws {
        try Self.withTinyModel(split: true) { dir in
            let config = try QwenConfig(url: dir.appendingPathComponent("config.json"))
            var n = try #require(config.ngram)
            n.embedDim *= 2
            let table = try NGramTable(Checkpoint(dir: dir), prefix: "model.layers.1.ple.ple_embedding.ngram_embedding.",
                                       config: n, vocabSize: config.vocabSize, pleIndex: 0)
            var previous = [1, 2]
            #expect(throws: Checkpoint.Error.self) { _ = try table.embedding(token: 3, previous: &previous) }
            #expect(previous == [1, 2])
        }
    }

    @Test func rejectsTransposedInjectWithTheRightElementCount() throws {
        try Self.withTinyModel(split: true, injectShape: [256, 4]) { dir in
            let model = try QwenCPUModel(modelDir: dir)
            do {
                _ = try model.forward(tokens: [1])
                Issue.record("accepted a transposed block injection matrix")
            } catch Checkpoint.Error.badShape(let name) {
                #expect(name.contains("block_inject_weight"))
            }
        }
    }

    static func withTinyModel(split: Bool, injectShape: [Int] = [4, 256], _ run: (URL) throws -> Void) throws {
        let fixtures = FixtureForwardTests.fixturesDir
        let source = fixtures.appendingPathComponent("tiny-model-qwen4")
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.copyItem(at: source, to: dir)
        defer { try? FileManager.default.removeItem(at: dir) }
        let url = dir.appendingPathComponent("config.json")
        let json = try String(contentsOf: url, encoding: .utf8)
        try json.replacingOccurrences(of: "qwen4_moe", with: "qwen4_exp")
            .write(to: url, atomically: true, encoding: .utf8)
        if split { try Self.splitWeights(from: source, into: dir, injectShape: injectShape) }
        try run(dir)
    }

    /// Undo mlx-lm's checkpoint conversion on the tiny float weights. This
    /// exercises the layout of the published 4-bit model without storing it.
    private static func splitWeights(from source: URL, into dir: URL, injectShape: [Int]) throws {
        let ckpt = try Checkpoint(dir: source)
        var tensors: [(name: String, dtype: String, shape: [Int], bytes: Data)] = []
        let table = "model.layers.1.ple.ple_embedding.ngram_embedding."
        // Four prime-sized heads (240 rows) run across eight 32-row shards.
        var rows = Data()
        for h in 0..<4 { rows.append(try ckpt.rawTensor(table + "\(h).weight").bytes) }
        rows.append(Data(count: 16 * 8 * 4))
        let stride = 32 * 8 * 4
        for s in 0..<8 {
            tensors.append((table + "shards.\(s).weight", "F32", [32, 8],
                            rows.subdata(in: s * stride..<(s + 1) * stride)))
        }
        for name in ckpt.tensorNames where !name.hasPrefix(table) {
            let (info, data) = try ckpt.rawTensor(name)
            if name.hasSuffix("hyper_connection.input_mix_weight_down.weight") {
                let inject = name.replacingOccurrences(of: "input_mix_weight_down", with: "block_inject_weight")
                let bytes = 4 * 256 * 4
                tensors.append((name, "F32", [16, 256], Data(data.dropLast(bytes))))
                tensors.append((inject, "F32", injectShape, Data(data.suffix(bytes))))
            } else if (name.hasSuffix("norm.weight") && !name.hasSuffix("linear_attn.norm.weight"))
                        || name.contains(".ple.norm_") {
                let values = try ckpt.tensor(name).map { $0 - 1 }
                tensors.append((name, "F32", info.shape, values.withUnsafeBytes { Data($0) }))
            } else {
                tensors.append((name, info.dtype, info.shape, data))
            }
        }
        let file = try SafetensorsSliceTests.writeSafetensors(tensors: tensors, headerPadding: 0)
        defer { try? FileManager.default.removeItem(at: file) }
        try Data(contentsOf: file).write(to: dir.appendingPathComponent("model.safetensors"))
    }

    @Test func acceptsTopLevelType() throws {
        #expect(try QwenConfig.modelType(fromConfig: ["model_type": "qwen4_exp"]) == "qwen4_exp")
    }

    @Test func chatDisablesTheTemplatesReasoningInstructions() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: dir) }
        let tiny = FixtureForwardTests.fixturesDir.appendingPathComponent("tiny-model")
        for name in ["config.json", "tokenizer_config.json", "tokenizer.json"] {
            try FileManager.default.copyItem(at: tiny.appendingPathComponent(name), to: dir.appendingPathComponent(name))
        }
        let template = "{% if enable_thinking is undefined or enable_thinking %}xhigh{% endif %}{{ messages[0].content }}"
        try template.write(to: dir.appendingPathComponent("chat_template.jinja"), atomically: true, encoding: .utf8)
        let tokenizer = try await AutoTokenizer.from(modelFolder: dir)
        let messages = [["role": "user", "content": "hi"]]
        let ids = try SwiftletSession.renderChatTemplate(messages, tokenizer: tokenizer, modelType: "qwen4_exp_text")
        #expect(ids == tokenizer.encode(text: "hi"))
        let old = try SwiftletSession.renderChatTemplate(messages, tokenizer: tokenizer, modelType: "qwen3_5_moe")
        #expect(old == tokenizer.encode(text: "xhighhi"))
    }
}
