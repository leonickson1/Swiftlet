import Foundation
import Testing
@testable import SwiftletCore

/// A request-supplied seed makes sampling reproducible: the same prompt,
/// options and seed pick the same tokens, run after run. Absent seed, the
/// system RNG serves exactly as before. Only the sampler draw is seeded —
/// penalties and the n-gram guard were already deterministic history
/// functions.
@Suite struct SeededSamplingTests {
    private static let fixturesDir = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .appendingPathComponent("fixtures")

    /// Returns the same logits on every step: low scores for the small token
    /// ids (where EOS and specials live), a rising ramp above them, so
    /// temperature sampling has a real candidate set to draw from.
    private final class FixedLogitsModel: InferenceModel, @unchecked Sendable {
        let config: QwenConfig
        let modelDir: URL
        var contextCapacity: Int { 4096 }

        init(modelDir: URL) throws {
            self.modelDir = modelDir
            config = try QwenConfig(url: modelDir.appendingPathComponent("config.json"))
        }

        private var logits: [Float] {
            (0..<config.vocabSize).map { $0 < 32 ? -100 : Float($0) * 0.01 }
        }

        func step(_ tokens: [Int], state: QwenCPUModel.DecodeState) throws -> [Float] {
            state.position += tokens.count
            return logits
        }

        func step(
            _ tokens: [Int], state: QwenCPUModel.DecodeState, shouldCancel: () -> Bool
        ) throws -> [Float] {
            try step(tokens, state: state)
        }
    }

    private func makeSession() throws -> SwiftletSession {
        let modelDir = Self.fixturesDir.appendingPathComponent("tiny-model")
        let model = try FixedLogitsModel(modelDir: modelDir)
        return SwiftletSession(
            testingModel: model,
            modelDir: modelDir,
            encodeText: { _ in [40] },
            decodeTokens: { tokens in
                String(String.UnicodeScalarView(tokens.compactMap { Unicode.Scalar($0) }))
            },
            renderMessages: { _ in [40] }
        )
    }

    private func sampledOptions(seed: UInt64?) -> SwiftletSession.GenerationOptions {
        var o = SwiftletSession.GenerationOptions()
        o.temperature = 0.8
        o.topK = 20
        o.presencePenalty = 0
        o.frequencyPenalty = 0
        o.noRepeatNGram = 0
        o.minNew = 0
        o.seed = seed
        return o
    }

    private func generate(_ session: SwiftletSession, seed: UInt64?) async throws -> String {
        var text = ""
        for try await delta in session.streamChat(
            messages: [["role": "user", "content": "hi"]],
            maxNew: 12,
            options: sampledOptions(seed: seed)
        ) {
            text += delta
        }
        // A fresh conversation per run: reuse must not turn the second run
        // into a continuation of the first.
        session.resetConversation()
        return text
    }

    /// The acceptance criterion: same seed + prompt + options at
    /// temperature > 0 → the identical token stream, twice.
    @Test func sameSeedReproducesTheStream() async throws {
        let session = try makeSession()
        let first = try await generate(session, seed: 1234)
        let second = try await generate(session, seed: 1234)
        #expect(!first.isEmpty)
        #expect(first == second, "two runs with seed 1234 must pick the same tokens")

        let other = try await generate(session, seed: 987_654_321)
        let otherAgain = try await generate(session, seed: 987_654_321)
        #expect(other == otherAgain)
    }

    /// No seed: the system RNG serves, and generation still completes. (No
    /// distribution claim — only that the unseeded path is intact.)
    @Test func absentSeedStillGenerates() async throws {
        let session = try makeSession()
        let text = try await generate(session, seed: nil)
        #expect(!text.isEmpty)
    }

    /// The seeded stream is a pure function of the seed: two generators with
    /// one seed agree draw for draw; the raw-UInt64 path feeding
    /// `Float.random(in:using:)` is what the sampler consumes.
    @Test func samplerRNGIsDeterministicPerSeed() {
        var a = SwiftletSession.SamplerRNG(seed: 42)
        var b = SwiftletSession.SamplerRNG(seed: 42)
        for _ in 0..<64 {
            #expect(a.next() == b.next())
        }
        var c = SwiftletSession.SamplerRNG(seed: 43)
        var d = SwiftletSession.SamplerRNG(seed: 42)
        var identical = true
        for _ in 0..<64 where c.next() != d.next() { identical = false }
        #expect(!identical, "different seeds must not replay one stream")
    }
}
