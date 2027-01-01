import Foundation
import Testing
import SwiftletCore
@testable import SwiftletServer

@Suite struct ToolCallTests {
    private let tools = #"""
        [{"type":"function","function":{"name":"forecast","description":"Look up the weather",
        "parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},
        "details":{"type":"boolean"},"units":{"type":"array"}},"required":["city"],
        "additionalProperties":false},"strict":true}}]
        """#
    private let jsonCall = #"<tool_call>{"name":"forecast","arguments":{"city":"東京"}}</tool_call>"#
    private let qwenCall = """
        <tool_call>
        <function=forecast>
        <parameter=city>
        007
        </parameter>
        <parameter=days>
        2
        </parameter>
        <parameter=details>
        false
        </parameter>
        <parameter=units>
        ["C","F"]
        </parameter>
        </function>
        </tool_call>
        """

    private func request(_ fields: String = "") throws -> ChatRequest {
        let body = #"{"messages":[{"role":"user","content":"Weather?"}],"tools":\#(tools)\#(fields)}"#
        return try JSONDecoder().decode(ChatRequest.self, from: Data(body.utf8))
    }

    @Test func promptIncludesSchemaCallsAndResults() throws {
        let raw = #"""
            {"tools":\#(tools),"tool_choice":"auto","messages":[
            {"role":"developer","content":"be brief"},{"role":"user","content":"weather?"},
            {"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{
            "name":"forecast","arguments":"{\"city\":\"Oslo\",\"days\":2,\"units\":[\"C\"]}"}}]},
            {"role":"tool","tool_call_id":"c1","content":"sunny"}]}
            """#
        let r = try JSONDecoder().decode(ChatRequest.self, from: Data(raw.utf8))
        guard case .structured(let messages, let definitions, false) = try r.prompt(foldDeveloperRole: true)
        else { Issue.record("expected the tool template"); return }
        let definition = try #require(definitions?.first?["function"] as? [String: Any])
        #expect(definition["strict"] as? Bool == true)
        let schema = try #require(definition["parameters"] as? [String: Any])
        #expect(schema["additionalProperties"] as? Bool == false)
        #expect(schema["required"] as? [String] == ["city"])
        #expect(messages[0]["role"] as? String == "system")
        #expect(messages[2]["content"] as? String == "")
        let calls = try #require(messages[2]["tool_calls"] as? [[String: Any]])
        #expect(calls[0]["id"] as? String == "c1")
        let function = try #require(calls[0]["function"] as? [String: Any])
        let args = try #require(function["arguments"] as? [String: Any])
        #expect(args["days"] as? Int == 2)
        #expect(args["units"] as? [String] == ["C"])
        #expect(messages[3]["content"] as? String == "sunny")
        #expect(messages[3]["tool_call_id"] as? String == "c1")
    }

    @Test func unsupportedChoicesAreNamedBeforeStreaming() throws {
        for (choice, name) in [(#""required""#, "required"),
            (#"{"type":"function","function":{"name":"forecast"}}"#, "forecast")] {
            do {
                _ = try request(#","stream":true,"tool_choice":\#(choice)"#)
                Issue.record("accepted unsupported tool choice")
            } catch let refusal as RequestRefusal {
                #expect(refusal.status == .badRequest)
                #expect(refusal.param == "tool_choice")
                #expect(refusal.description.contains(name))
            }
        }
        let custom = #"{"messages":[],"tools":[{"type":"custom"}]}"#
        #expect(throws: RequestRefusal.self) {
            try JSONDecoder().decode(ChatRequest.self, from: Data(custom.utf8))
        }
    }

    @Test func toolMarkupMayRepeatUnlessTheCallerSpecifiesALimit() throws {
        #expect(try request().requestedNGram == 0)
        #expect(try request(#","no_repeat_ngram":5"#).requestedNGram == 5)
        #expect(try request(#","tool_choice":"none""#).requestedNGram == nil)
        let plain = try JSONDecoder().decode(ChatRequest.self, from: Data(#"{"messages":[]}"#.utf8))
        #expect(plain.requestedNGram == nil)
    }

    @Test func noToolsOrDisabledLeavesOrdinaryTextAlone() throws {
        let disabled = try request(#","tool_choice":"none""#)
        guard case .text(let plain) = try disabled.prompt(foldDeveloperRole: false)
        else { Issue.record("expected the plain chat path"); return }
        #expect(plain == [["role": "user", "content": "Weather?"]])
        var stream = ToolCallStream(tools: disabled.activeTools)
        let part = stream.consume(jsonCall)
        #expect(part.count == 1)
        #expect(stream.text == jsonCall)
        #expect(stream.calls.isEmpty)
    }

    @Test func wholeAndSplitCallsAgreeAtEveryBoundary() throws {
        let enabled = try request().activeTools
        let input = "🌦before" + jsonCall + qwenCall + "after"
        // Includes an empty first or last delta and both tags cut anywhere.
        for split in 0...input.count {
            var stream = ToolCallStream(tools: enabled)
            let first = stream.consume(String(input.prefix(split)))
            let rest = stream.consume(String(input.dropFirst(split)))
            var text = ""
            var indexes: [Int] = []
            for part in first + rest + stream.finish() {
                switch part {
                case .text(let delta): text += delta
                case .call(let call, let index):
                    indexes.append(index)
                    #expect(call.id == stream.calls[index].id)
                }
            }
            #expect(text == "🌦beforeafter")
            #expect(stream.text == text)
            try #require(indexes == [0, 1])
            #expect(stream.calls[0].id != stream.calls[1].id)
            #expect(stream.calls[0].function.name == "forecast")
            #expect(stream.calls[0].function.arguments == #"{"city":"東京"}"#)
            let second = stream.calls[1].function
            #expect(second.arguments == #"{"city":"007","days":2,"details":false,"units":["C","F"]}"#)
        }
    }

    @Test func onlyWhitespaceBetweenValidCallsIsSkipped() throws {
        let enabled = try request().activeTools
        for (suffix, expected) in [
            (qwenCall, ""),
            ("", " \r\n\t"),
            ("after", " \r\n\tafter"),
            ("after " + qwenCall, " \r\n\tafter "),
            (" \u{301}" + qwenCall, " \r\n\t \u{301}"),
            ("<tool_call>bad</tool_call>", " \r\n\t<tool_call>bad</tool_call>"),
            ("<tool_", " \r\n\t<tool_"),
        ] {
            var stream = ToolCallStream(tools: enabled)
            var text = ""
            for c in jsonCall + " \r\n\t" + suffix {
                for case .text(let delta) in stream.consume(String(c)) { text += delta }
            }
            for case .text(let delta) in stream.finish() { text += delta }
            #expect(stream.text == expected)
            #expect(text == expected)
        }
    }

    @Test func qwenBooleansRespectTheDeclaredType() throws {
        let enabled = try request().activeTools
        for (value, expected) in [("True", true), ("False", false)] {
            var stream = ToolCallStream(tools: enabled)
            _ = stream.consume(qwenCall.replacingOccurrences(of: "false", with: value)
                .replacingOccurrences(of: "007", with: value))
            let call = try #require(stream.calls.first)
            let data = Data(call.function.arguments.utf8)
            let arguments = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
            #expect(arguments["details"] as? Bool == expected)
            #expect(arguments["city"] as? String == value)
        }
    }

    @Test func quotedDelimiterIsArgumentData() throws {
        let tagged = #"<tool_call>{"name":"forecast","arguments":{"city":"say \"</tool_call>\" 🌦"}}</tool_call>"#
        var stream = ToolCallStream(tools: try request().activeTools)
        for c in tagged { _ = stream.consume(String(c)) }
        _ = stream.finish()
        #expect(stream.text.isEmpty)
        let call = try #require(stream.calls.first)
        let args = try JSONDecoder().decode([String: String].self, from: Data(call.function.arguments.utf8))
        #expect(args["city"] == #"say "</tool_call>" 🌦"#)
    }

    @Test func brokenUnknownAndUnfinishedTagsStayText() throws {
        let enabled = try request().activeTools
        for input in [
            "α<tool_", "<tool_call>", "<tool_call>raw</tool_call>", "<to<too>go",
            #"<tool_call>{"name":"forecast","arguments":[]}</tool_call>"#,
            #"<tool_call>{"name":"unknown","arguments":{}}</tool_call>"#,
            "<tool_call><function=forecast><parameter=days>?</parameter></function></tool_call>",
            "<tool_call><function=forecast><parameter=city>x</function></tool_call>",
        ] {
            var stream = ToolCallStream(tools: enabled)
            for c in input { _ = stream.consume(String(c)) }
            _ = stream.finish()
            #expect(stream.text == input)
            #expect(stream.calls.isEmpty)
        }
    }

    @Test func noTagBytesEscapeUntilTheDecision() throws {
        var stream = ToolCallStream(tools: try request().activeTools)
        _ = stream.consume("hi<tool_")
        #expect(stream.text == "hi")
        _ = stream.consume("boat>ok")
        #expect(stream.text == "hi<tool_boat>ok")
        for c in jsonCall { _ = stream.consume(String(c)) }
        #expect(stream.text == "hi<tool_boat>ok")
        #expect(stream.calls.count == 1)
        _ = stream.consume("<tool_call>truncated")
        #expect(stream.text == "hi<tool_boat>ok")
        _ = stream.finish()
        #expect(stream.text == "hi<tool_boat>ok<tool_call>truncated")
        #expect(stream.finish().isEmpty)
    }

    @Test func wirePayloadsHaveIndexesOnlyInStreamingDeltas() throws {
        var stream = ToolCallStream(tools: try request().activeTools)
        _ = stream.consume(jsonCall + "\n" + jsonCall)
        _ = stream.finish()
        try #require(stream.calls.count == 2)
        let full = completionPayload(
            id: "answer", text: stream.text, delta: nil, finish: "tool_calls",
            calls: stream.calls, model: "test")
        let choices = try #require(full["choices"] as? [[String: Any]])
        let message = try #require(choices[0]["message"] as? [String: Any])
        #expect(message["content"] is NSNull)
        let calls = try #require(message["tool_calls"] as? [[String: Any]])
        #expect(calls.count == 2)
        #expect(calls[1]["index"] == nil)
        let data = try JSONSerialization.data(withJSONObject: ["messages": [message], "tool_choice": "none"])
        let history = try JSONDecoder().decode(ChatRequest.self, from: data)
        // Suppress new calls without erasing the previous ones.
        guard case .structured(let rendered, let tools, false) = try history.prompt(foldDeveloperRole: false)
        else { Issue.record("dropped previous calls"); return }
        #expect(tools == nil)
        #expect((rendered[0]["tool_calls"] as? [[String: Any]])?.count == 2)

        let chunk = completionPayload(
            id: "answer", text: nil, delta: "", finish: nil,
            calls: [stream.calls[1]], firstIndex: 1, model: "test")
        let deltas = try #require(chunk["choices"] as? [[String: Any]])
        #expect(deltas[0]["finish_reason"] is NSNull)
        let delta = try #require(deltas[0]["delta"] as? [String: Any])
        #expect(delta["content"] == nil)
        let streamed = try #require(delta["tool_calls"] as? [[String: Any]])
        #expect(streamed[0]["index"] as? Int == 1)
        #expect(streamed[0]["id"] as? String == stream.calls[1].id)
        #expect(JSONSerialization.isValidJSONObject(chunk))
    }
}
