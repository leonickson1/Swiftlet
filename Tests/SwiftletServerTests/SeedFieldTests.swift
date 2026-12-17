import Foundation
import Testing
@testable import SwiftletServer

/// The `seed` request field: honoured when it is a JSON integer, refused by
/// its own name otherwise. Codable would have dropped the unknown field in
/// silence — the client would read an unreproducible stream as a reproducible
/// one — or failed the whole body as "malformed request" without naming it.
@Suite struct SeedFieldTests {
    private func decode(_ json: String) throws -> ChatRequest {
        try JSONDecoder().decode(ChatRequest.self, from: Data(json.utf8))
    }

    @Test func integerSeedIsAccepted() throws {
        let r = try decode(#"{"messages":[{"role":"user","content":"hi"}],"seed":1234}"#)
        #expect(try requestedSeed(r) == 1234)
    }

    /// OpenAI allows any integer; a negative one maps onto the sampler's
    /// UInt64 seed by bit pattern, stably.
    @Test func negativeSeedIsAccepted() throws {
        let r = try decode(#"{"messages":[{"role":"user","content":"hi"}],"seed":-1}"#)
        #expect(try requestedSeed(r) == UInt64.max)
    }

    @Test func absentOrNullSeedMeansSystemRNG() throws {
        #expect(try requestedSeed(decode(#"{"messages":[{"role":"user","content":"hi"}]}"#)) == nil)
        #expect(try requestedSeed(decode(#"{"messages":[{"role":"user","content":"hi"}],"seed":null}"#)) == nil)
    }

    @Test func nonIntegerSeedIsRefusedByName() throws {
        for (json, shown) in [
            (#"{"messages":[],"seed":1.5}"#, "1.5"),
            (#"{"messages":[],"seed":"abc"}"#, "\"abc\""),
            (#"{"messages":[],"seed":true}"#, "true"),
        ] {
            let request = try decode(json)
            do {
                let s = try requestedSeed(request)
                Issue.record("seed \(shown) was admitted as \(String(describing: s))")
            } catch let refusal as RequestRefusal {
                #expect(refusal.status == .badRequest)
                #expect(refusal.description.hasPrefix("seed "), "the refusal must name the field: \(refusal)")
                #expect(refusal.description.contains(shown))
            }
        }
    }

    /// An integer too large for Int64 arrives as a JSON number Double can
    /// hold; it is not a seed the sampler takes, so it is refused, named.
    @Test func overflowingSeedIsRefused() throws {
        let r = try decode(#"{"messages":[],"seed":99999999999999999999999}"#)
        #expect(throws: RequestRefusal.self) { _ = try requestedSeed(r) }
    }
}
