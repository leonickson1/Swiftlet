import Foundation
import Testing
@testable import SwiftletCore

/// Regression tests for `SwiftletSession.sample`:
/// - Token IDs outside `0..<logits.count` (from `added_tokens_decoder` or
///   `eos_token_id` in checkpoint metadata) must be ignored instead of trapping.
/// - The `noRepeatNGram` guard must not ban the last remaining finite candidate
///   and force greedy/sampling selection onto a masked token or `NaN` weights.
@Suite struct SamplingGuardTests {
    private static let fixturesDir = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .appendingPathComponent("fixtures")

    private final class FixedLogitsModel: InferenceModel, @unchecked Sendable {
        let config: QwenConfig
        let modelDir: URL
        let logitsTemplate: [Float]

        init(modelDir: URL, logits: [Float]) throws {
            self.modelDir = modelDir
            self.config = try QwenConfig(url: modelDir.appendingPathComponent("config.json"))
            self.logitsTemplate = logits
        }

        func step(_ tokens: [Int], state: QwenCPUModel.DecodeState) throws -> [Float] {
            state.position += tokens.count
            return logitsTemplate
        }
    }

    private func collect(_ stream: AsyncThrowingStream<String, Swift.Error>) async throws -> String {
        var output = ""
        for try await delta in stream { output += delta }
        return output
    }

    /// When every token except one is already masked to `-inf` (suppressed or
    /// non-finite), banning that last finite token via `noRepeatNGram` used to
    /// leave all logits at `-inf` and fall back to token 0 (even when token 0
    /// was itself suppressed) or produce `NaN` softmax weights under sampling.
    @Test(arguments: [Float(0), Float(0.7)])
    func nGramBanDoesNotEmitSuppressedTokenWhenNoFiniteAlternativeExists(
        temperature: Float
    ) async throws {
        let modelDir = Self.fixturesDir.appendingPathComponent("tiny-model")
        let config = try QwenConfig(url: modelDir.appendingPathComponent("config.json"))
        var logits = [Float](repeating: -.infinity, count: config.vocabSize)
        logits[65] = 5.0 // "A" is the sole finite candidate

        let model = try FixedLogitsModel(modelDir: modelDir, logits: logits)
        let session = SwiftletSession(
            testingModel: model,
            modelDir: modelDir,
            encodeText: { _ in [10] },
            decodeTokens: { tokens in
                String(String.UnicodeScalarView(tokens.compactMap { Unicode.Scalar($0) }))
            },
            renderMessages: { _ in [10] },
            suppressedIds: [0]
        )

        var options = SwiftletSession.GenerationOptions.greedy
        options.temperature = temperature
        options.noRepeatNGram = 2
        options.minNew = 0

        let output = try await collect(session.streamChat(
            messages: [["role": "user", "content": "hi"]],
            maxNew: 3,
            options: options
        ))
        #expect(output == "AAA", "n-gram guard must not fall back to suppressed token 0")
    }

    /// Out-of-range IDs in `suppressedIds` (from `added_tokens_decoder`) or
    /// `eos_token_id` (from `generation_config.json`) must be ignored rather
    /// than trapping on `logits[t]`, while in-range IDs still take effect.
    @Test(arguments: [Float(0), Float(0.7)])
    func outOfRangeSuppressedAndEOSTokenIDsAreIgnoredSafely(temperature: Float) async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("swiftlet-sampling-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let srcConfig = Self.fixturesDir
            .appendingPathComponent("tiny-model/config.json")
        try FileManager.default.copyItem(
            at: srcConfig,
            to: tempDir.appendingPathComponent("config.json")
        )
        let genConfig = try JSONSerialization.data(withJSONObject: [
            "eos_token_id": [66, 999_999, -5] // 66 ("B") is in-range EOS; others are out-of-range
        ])
        try genConfig.write(to: tempDir.appendingPathComponent("generation_config.json"))

        let config = try QwenConfig(url: tempDir.appendingPathComponent("config.json"))
        var logits = [Float](repeating: -.infinity, count: config.vocabSize)
        logits[66] = 12.0 // "B" — in-range EOS (banned while generated.count < minNew)
        logits[67] = 10.0 // "C" — in-range suppressed
        logits[65] = 5.0  // "A" — highest allowed token

        let model = try FixedLogitsModel(modelDir: tempDir, logits: logits)
        let session = SwiftletSession(
            testingModel: model,
            modelDir: tempDir,
            encodeText: { _ in [10] },
            decodeTokens: { tokens in
                String(String.UnicodeScalarView(tokens.compactMap { Unicode.Scalar($0) }))
            },
            renderMessages: { _ in [10] },
            suppressedIds: [67, 999_998, -1]
        )

        var options = SwiftletSession.GenerationOptions.greedy
        options.temperature = temperature
        options.noRepeatNGram = 0
        options.minNew = 2
        options.earlyStopProbability = nil

        let output = try await collect(session.streamChat(
            messages: [["role": "user", "content": "hi"]],
            maxNew: 5,
            options: options
        ))
        // Tokens 0 and 1 pick "A" (67 is suppressed, 66 is banned EOS until minNew == 2).
        // Token 2 allows EOS (66 > 65) and stops cleanly.
        #expect(output == "AA")
        #expect(session.lastMetrics.finishReason == .stop)
    }

    /// A session over the tiny model whose EOS is token 66 ("B"), returning
    /// the same logits at every step, with greedy options and no repetition
    /// guards so only the EOS gate decides when generation ends.
    private func eosSession(
        _ logits: [Float], tokenizerConfig: Data? = nil, thinking: Bool = false
    ) throws -> (SwiftletSession, URL) {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("swiftlet-early-stop-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        try FileManager.default.copyItem(
            at: Self.fixturesDir.appendingPathComponent("tiny-model/config.json"),
            to: tempDir.appendingPathComponent("config.json"))
        try JSONSerialization.data(withJSONObject: ["eos_token_id": [66]])
            .write(to: tempDir.appendingPathComponent("generation_config.json"))
        let model = try FixedLogitsModel(modelDir: tempDir, logits: logits)
        let session = SwiftletSession(
            testingModel: model,
            modelDir: tempDir,
            encodeText: { _ in [10] },
            decodeTokens: { tokens in
                String(String.UnicodeScalarView(tokens.compactMap { Unicode.Scalar($0) }))
            },
            renderMessages: { _ in [10] },
            renderStructured: { _, _, _ in [10] },
            tokenizerConfig: tokenizerConfig, usesThinkPrompt: thinking)
        return (session, tempDir)
    }

    private func tinyLogits(_ values: [Int: Float]) throws -> [Float] {
        let config = try QwenConfig(url: Self.fixturesDir
            .appendingPathComponent("tiny-model/config.json"))
        var logits = [Float](repeating: -.infinity, count: config.vocabSize)
        for (token, value) in values { logits[token] = value }
        return logits
    }

    private var guardlessGreedy: SwiftletSession.GenerationOptions {
        var options = SwiftletSession.GenerationOptions.greedy
        options.frequencyPenalty = 0
        options.noRepeatNGram = 0
        return options
    }

    @Test func reasoningCannotBanTheAnswer() async throws {
        // A, C, </think> win in order. The answer should be able to
        // repeat AC even with both repetition controls turned on.
        let config = Data(#"{"added_tokens_decoder":{"10":{"content":"</think>"}}}"#.utf8)
        let logits = try tinyLogits([65: 5, 67: 4.9, 10: 4.8, 68: 4.7])
        let (session, dir) = try eosSession(logits, tokenizerConfig: config, thinking: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        var options = SwiftletSession.GenerationOptions.greedy
        options.noRepeatNGram = 2
        let result = try await collect(session.streamChat(
            prompt: .structured(messages: [], definitions: nil, thinking: true),
            maxNew: 5, options: options))
        #expect(result == "AC\nAC")
    }

    @Test func onlyThinkingCanCloseTheBlockAndOnlyOnce() async throws {
        // 10 = closing tag, 65 = text, 67 = tool, 68 = opening tag.
        let config = Data("""
        {"added_tokens_decoder": {
            "10": {"content": "</think>"},
            "67": {"content": "<tool_call>"},
            "68": {"content": "<think>"}
        }}
        """.utf8)
        let logits = try tinyLogits([10: 6, 65: 2, 67: 8, 68: 9])
        let (session, dir) = try eosSession(logits, tokenizerConfig: config, thinking: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        func sample(_ prompt: SwiftletSession.ChatPrompt) async throws -> String {
            try await collect(session.streamChat(prompt: prompt, maxNew: 2, options: guardlessGreedy))
        }
        #expect(try await sample(.text([])) == "AA")
        #expect(try await sample(.structured(messages: [], definitions: nil, thinking: true)) == "\nA")
        let tools = SwiftletSession.ChatPrompt.structured(
            messages: [], definitions: [["type": "function"]], thinking: true)
        #expect(try await sample(tools) == "\nC")
        #expect(try await sample(.text([])) == "AA")
    }

    // Qwen3-Next-80B lists the tool tags with special=false, Qwen4 with
    // special=true. Remap the tokens to tiny vocab IDs. EOS ("B") beats
    // either tag individually but has less than half the probability when
    // both are available. FIM must stay suppressed throughout.
    @Test(arguments: [67, 68], [false, true])
    func onlyActiveToolsCanSampleToolTags(tag: Int, special: Bool) async throws {
        let config = Data("""
        {"added_tokens_decoder": {
            "66": {"content": "<|im_end|>", "special": true},
            "67": {"content": "<tool_call>", "special": \(special)},
            "68": {"content": "</tool_call>", "special": \(special)},
            "69": {"content": "<|fim_middle|>", "special": true}
        }}
        """.utf8)
        var logits = try tinyLogits([65: 1, 66: 10, 67: 9.5, 68: 9.5, 69: 12])
        logits[tag] = 9.8
        let (session, dir) = try eosSession(logits, tokenizerConfig: config)
        defer { try? FileManager.default.removeItem(at: dir) }

        func sample(_ prompt: SwiftletSession.ChatPrompt) async throws -> String {
            try await collect(session.streamChat(prompt: prompt, maxNew: 2, options: guardlessGreedy))
        }
        let plain = SwiftletSession.ChatPrompt.text([["role": "user", "content": "hi"]])
        #expect(try await sample(plain) == "A")
        let active = SwiftletSession.ChatPrompt.structured(messages: [], definitions: [["type": "function"]])
        #expect(try await sample(active) == (tag == 67 ? "CC" : "DD"))
        // A previous call may still require structured rendering when
        // tool_choice is none on the current request.
        #expect(try await sample(.structured(messages: [], definitions: nil)) == "A")
        #expect(try await sample(.structured(messages: [], definitions: [])) == "A")
        #expect(try await sample(plain) == "A")
    }

    /// A short answer the model is sure of ends before `minNew`: EOS ("B")
    /// has nearly all the probability, so the reply stops after one token.
    /// The first token is never EOS, so the reply is not empty.
    @Test func confidentStopEndsAShortAnswerBeforeMinNew() async throws {
        let (session, dir) = try eosSession(try tinyLogits([66: 12, 65: 5]))
        defer { try? FileManager.default.removeItem(at: dir) }
        let options = guardlessGreedy
        #expect(options.minNew == 8)
        let output = try await collect(session.streamChat(
            messages: [["role": "user", "content": "hi"]], maxNew: 20, options: options))
        #expect(output == "A")
        #expect(session.lastMetrics.finishReason == .stop)
    }

    /// An unsure stop waits for `minNew`. EOS is the top token here but has
    /// only about 45% of the probability (logits 10, 9.5, 9.5), the shape of
    /// a curt non-answer, so the reply runs to the minimum and then stops.
    @Test func unsureStopWaitsForMinNew() async throws {
        let (session, dir) = try eosSession(try tinyLogits([66: 10, 65: 9.5, 67: 9.5]))
        defer { try? FileManager.default.removeItem(at: dir) }
        var options = guardlessGreedy
        options.minNew = 3
        let p = session.eosProbability(try tinyLogits([66: 10, 65: 9.5, 67: 9.5]))
        #expect(abs(p - 0.4519) < 0.001)
        let output = try await collect(session.streamChat(
            messages: [["role": "user", "content": "hi"]], maxNew: 20, options: options))
        #expect(output == "AAA")
    }

    /// With no early-stop threshold `minNew` is a hard minimum, as the server
    /// uses it when a client sends `min_tokens`.
    @Test func minNewIsHardWithoutAnEarlyStopThreshold() async throws {
        let (session, dir) = try eosSession(try tinyLogits([66: 12, 65: 5]))
        defer { try? FileManager.default.removeItem(at: dir) }
        var options = guardlessGreedy
        options.minNew = 3
        options.earlyStopProbability = nil
        let output = try await collect(session.streamChat(
            messages: [["role": "user", "content": "hi"]], maxNew: 20, options: options))
        #expect(output == "AAA")
    }

    /// Normal n-gram blocking is unchanged when at least one unbanned finite
    /// alternative remains.
    @Test func nGramBanStillBreaksCycleWhenAlternativeExists() async throws {
        let modelDir = Self.fixturesDir.appendingPathComponent("tiny-model")
        let config = try QwenConfig(url: modelDir.appendingPathComponent("config.json"))
        var logits = [Float](repeating: -.infinity, count: config.vocabSize)
        logits[65] = 10.0 // "A"
        logits[66] = 5.0  // "B"

        let model = try FixedLogitsModel(modelDir: modelDir, logits: logits)
        let session = SwiftletSession(
            testingModel: model,
            modelDir: modelDir,
            encodeText: { _ in [10] },
            decodeTokens: { tokens in
                String(String.UnicodeScalarView(tokens.compactMap { Unicode.Scalar($0) }))
            },
            renderMessages: { _ in [10] }
        )

        var options = SwiftletSession.GenerationOptions.greedy
        options.frequencyPenalty = 0
        options.noRepeatNGram = 2
        options.minNew = 0

        let output = try await collect(session.streamChat(
            messages: [["role": "user", "content": "hi"]],
            maxNew: 3,
            options: options
        ))
        // [A, A] creates the 2-gram (A, A), so step 3 bans A and selects B.
        #expect(output == "AAB")
    }
}
