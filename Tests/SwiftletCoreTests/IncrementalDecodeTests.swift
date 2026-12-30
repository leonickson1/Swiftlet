import Foundation
import Testing
@testable import SwiftletCore

/// Incremental decode (KV cache + conv tail + delta state) must produce the
/// same logits as one whole-sequence pass, for both split points and pure
/// token-by-token decoding.
@Suite struct IncrementalDecodeTests {
    static let fixturesDir = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .appendingPathComponent("fixtures")

    @Test func incrementalMatchesWholeSequence() throws {
        let model = try QwenCPUModel(modelDir: Self.fixturesDir.appendingPathComponent("tiny-model"))
        let tokens = [1, 5, 9, 42, 7, 99, 3, 17, 64, 2]
        let V = model.config.vocabSize

        let full = try model.forward(tokens: tokens, captureLayers: false)
        let fullLast = Array(full.logits[(tokens.count - 1) * V..<tokens.count * V])

        // Prefill 6, then decode 4 one at a time.
        let state = QwenCPUModel.DecodeState()
        var logits = try model.step(Array(tokens[0..<6]), state: state)
        for t in tokens[6...] { logits = try model.step([t], state: state) }
        #expect(state.position == tokens.count)

        var maxDiff: Float = 0
        for i in 0..<V { maxDiff = max(maxDiff, abs(logits[i] - fullLast[i])) }
        #expect(maxDiff < 1e-4, "incremental vs whole-sequence logits maxAbsDiff \(maxDiff)")

        // Pure token-by-token from scratch too.
        let s2 = QwenCPUModel.DecodeState()
        var logits2 = [Float]()
        for t in tokens { logits2 = try model.step([t], state: s2) }
        maxDiff = 0
        for i in 0..<V { maxDiff = max(maxDiff, abs(logits2[i] - fullLast[i])) }
        #expect(maxDiff < 1e-4, "token-by-token vs whole-sequence logits maxAbsDiff \(maxDiff)")
    }

    /// Qwen4 carries more state across steps: the n-gram history and conv
    /// rows of its PLE block and the indexer's keys. The fixture prompt runs
    /// well past the indexer budget, so the later steps attend sparsely.
    @Test func qwen4IncrementalMatchesWholeSequence() throws {
        let model = try QwenCPUModel(modelDir: Self.fixturesDir.appendingPathComponent("tiny-model-qwen4"))
        model.retainAllLayers = true
        let fixtures = try SafetensorsFile(url: Self.fixturesDir.appendingPathComponent("tiny_forward_qwen4.safetensors"))
        let tokens = try fixtures.ints("input_ids")
        let V = model.config.vocabSize
        let full = try fixtures.floats("logits")

        func maxDiff(_ logits: [Float], at position: Int) -> Float {
            var m: Float = 0
            for i in 0..<V { m = max(m, abs(logits[i] - full[position * V + i])) }
            return m
        }
        // Prefill 25 (an EOS, a complete block and the budget all come
        // later), then one token at a time; every step's logits checked.
        let state = QwenCPUModel.DecodeState()
        var logits = try model.step(Array(tokens[0..<25]), state: state)
        #expect(maxDiff(logits, at: 24) < 2e-3, "qwen4 prefill logits")
        for p in 25..<tokens.count {
            logits = try model.step([tokens[p]], state: state)
            let d = maxDiff(logits, at: p)
            #expect(d < 2e-3, "qwen4 step \(p) logits maxAbsDiff \(d)")
        }
        #expect(state.position == tokens.count)
    }

    @Test func greedyContinuationIsDeterministic() throws {
        let model = try QwenCPUModel(modelDir: Self.fixturesDir.appendingPathComponent("tiny-model-q4"))
        model.retainAllLayers = true
        let V = model.config.vocabSize

        func generate() throws -> [Int] {
            let state = QwenCPUModel.DecodeState()
            var logits = try model.step([1, 5, 9], state: state)
            var out: [Int] = []
            for _ in 0..<8 {
                var best = 0
                for v in 1..<V where logits[v] > logits[best] { best = v }
                out.append(best)
                logits = try model.step([best], state: state)
            }
            return out
        }
        let a = try generate()
        let b = try generate()
        #expect(a == b)
        #expect(a.count == 8)
    }
}
