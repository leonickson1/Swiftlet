//
//  ReplyStatsTests.swift
//  Swiftlet Chat
//
//  The speed line under a reply, measured from made-up stream events.
//  Needs no server and no model.
//

import XCTest
@testable import macai

final class ReplyStatsTests: XCTestCase {
    private func event(_ json: String) -> Data { Data(json.utf8) }

    private func delta(_ text: String, key: String = "content") -> Data {
        event(#"{"choices":[{"index":0,"delta":{"\#(key)":"\#(text)"},"finish_reason":null}]}"#)
    }

    /// The last chunk swiftlet-server sends: an empty delta and the usage.
    private func finalChunk(tokens: Int) -> Data {
        event(#"{"choices":[{"index":0,"delta":{"content":""},"finish_reason":"stop"}],"#
              + #""usage":{"prompt_tokens":21,"completion_tokens":\#(tokens),"total_tokens":61}}"#)
    }

    func testNormalReply() {
        var meter = ReplyMeter(sentAt: 100)
        meter.read(delta("Can"), at: 101.125)
        meter.read(delta("berra"), at: 105.125)
        // The usage chunk comes late and carries no text, so it does not stretch the reply.
        meter.read(finalChunk(tokens: 40), at: 110)
        XCTAssertEqual(meter.stats, ReplyStats(tokens: 40, tokensPerSecond: 10, secondsToFirstToken: 1.125))
        XCTAssertEqual(meter.stats.line, "40 tokens, 10.0 tok/s, first token 1.1 s")
    }

    func testReasoningBeforeContentIsTheFirstToken() {
        for key in ["reasoning_content", "reasoning"] {
            var meter = ReplyMeter(sentAt: 0)
            meter.read(delta("Hmm", key: key), at: 2)
            meter.read(delta("Yes"), at: 6)
            meter.read(finalChunk(tokens: 8), at: 6)
            XCTAssertEqual(meter.stats, ReplyStats(tokens: 8, tokensPerSecond: 2, secondsToFirstToken: 2), key)
        }
    }

    func testOneDeltaHasNoSpeed() {
        var meter = ReplyMeter(sentAt: 0)
        meter.read(delta("OK"), at: 0.5)
        meter.read(finalChunk(tokens: 1), at: 0.5)
        XCTAssertEqual(meter.stats, ReplyStats(tokens: 1, tokensPerSecond: nil, secondsToFirstToken: 0.5))
        XCTAssertEqual(meter.stats.line, "1 token, first token 0.5 s")
    }

    func testMissingUsageLeavesOutTokensAndSpeed() {
        var meter = ReplyMeter(sentAt: 0)
        meter.read(delta("a"), at: 1)
        meter.read(delta("b"), at: 2)
        meter.read(event(#"{"choices":[{"delta":{},"finish_reason":"stop"}],"usage":null}"#), at: 2)
        XCTAssertEqual(meter.stats.line, "first token 1.0 s")
    }

    func testNoTextAndUnreadableEventsSayNothing() {
        var meter = ReplyMeter(sentAt: 0)
        meter.read(event("[DONE]"), at: 1)
        meter.read(event(""), at: 2)
        meter.read(event(#"{"choices":[{"delta":{"role":"assistant","content":""}}]}"#), at: 3)
        XCTAssertNil(meter.stats.line)
    }

    func testStatsSurviveSaving() throws {
        let stats = ReplyStats(tokens: 40, tokensPerSecond: 8.6, secondsToFirstToken: 1.1)
        XCTAssertEqual(try JSONDecoder().decode(ReplyStats.self, from: JSONEncoder().encode(stats)), stats)
    }
}
