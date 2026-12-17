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
