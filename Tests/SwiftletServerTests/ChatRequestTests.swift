import Foundation
import Testing
import SwiftletCore
@testable import SwiftletServer

@Suite struct ChatRequestTests {
    private func decode(_ json: String) throws -> ChatRequest {
        try JSONDecoder().decode(ChatRequest.self, from: Data(json.utf8))
    }

    @Test func thinkingDefaultsHistoryAndOverrides() throws {
        let off = try decode(#"{"messages":[]}"#)
        let disabled = try decode(#"{"messages":[],"chat_template_kwargs":{"enable_thinking":false}}"#)
        for r in [off, disabled] {
            #expect(!r.thinking)
            try refuseUnsupportedFields(r, supportsThinking: false)
            #expect(r.generationOptions(qwen4: true, seed: nil).temperature == 0.7)
            #expect(r.generationOptions(qwen4: false, seed: nil).topP == 0.8)
        }
        let on = try decode(#"""
        {"messages":[{"role":"assistant","content":"42","reasoning_content":"draft"}],
         "chat_template_kwargs":{"enable_thinking":true}}
        """#)
        try refuseUnsupportedFields(on)
        #expect(throws: RequestRefusal.self) { try refuseUnsupportedFields(on, supportsThinking: false) }
        guard case .structured(let messages, nil, true) = try on.prompt(foldDeveloperRole: true)
        else { Issue.record("expected thinking template"); return }
        #expect(messages.first?["reasoning_content"] as? String == "draft")
        let defaults = on.generationOptions(qwen4: false, seed: nil)
        #expect(defaults.temperature == 1 && defaults.topP == 0.95 && defaults.topK == 20)
        #expect(defaults.presencePenalty == 1.5)
        #expect(on.generationOptions(qwen4: true, seed: nil).presencePenalty == 0)

        let greedy = try decode(#"""
        {"messages":[], "chat_template_kwargs":{"enable_thinking":true}, "temperature":0}
        """#).generationOptions(qwen4: false, seed: nil)
        #expect(greedy.temperature == 0 && greedy.presencePenalty == 0)

        let explicit = try decode(#"""
        {"messages":[],"chat_template_kwargs":{"enable_thinking":true},
         "temperature":0,"top_p":0.4,"presence_penalty":0.25,"frequency_penalty":0.1}
        """#).generationOptions(qwen4: true, seed: 8)
        #expect(explicit.temperature == 0 && explicit.topP == 0.4 && explicit.seed == 8)
        #expect(explicit.presencePenalty == 0.25 && explicit.frequencyPenalty == 0.1)
    }

    @Test func refusesTemplateOptionsByName() {
        for (value, field) in [
            (#"{"preserve_thinking":true,"enable_thinking":false}"#, ".preserve_thinking"),
            (#"{"effort":"high"}"#, ".effort"),
            (#"{"enable_thinking":1}"#, ".enable_thinking"),
            (#"{"enable_thinking":null}"#, ".enable_thinking"),
            ("[]", ""),
        ] {
            do {
                try refuseUnsupportedFields(decode(#"{"messages":[],"chat_template_kwargs":\#(value)}"#))
                Issue.record("accepted \(value)")
            } catch {
                let refusal = requestRefusal(for: error)
                #expect(refusal.status == .badRequest)
                #expect(refusal.param == "chat_template_kwargs" + field)
            }
        }
    }

    @Test func reasoningPayloadsKeepTheChannelsSeparate() throws {
        func choice(_ text: String?, _ delta: String?, _ finish: String?) throws -> [String: Any] {
            let json = completionPayload(id: "x", text: text, delta: delta, finish: finish,
                                         reasoning: "draft", model: "tiny")
            let choices = try #require(json["choices"] as? [[String: Any]])
            return try #require(choices.first)
        }
        let chunk = try choice(nil, "", nil)
        #expect(chunk["delta"] as? [String: String] == ["reasoning_content": "draft"])
        #expect(chunk["finish_reason"] is NSNull)
        let cutoff = try choice("", nil, "length")
        #expect(cutoff["finish_reason"] as? String == "length")
        let partial = try #require(cutoff["message"] as? [String: Any])
        #expect(partial["content"] is NSNull)
        #expect(partial["reasoning_content"] as? String == "draft")
        let complete = try choice("42", nil, "stop")
        let message = try #require(complete["message"] as? [String: String])
        #expect(message["reasoning_content"] == "draft")
        #expect(message["content"] == "42")
    }

    @Test func plainStringContent() throws {
        let r = try decode(
            #"{"messages":[{"role":"system","content":"sys"},{"role":"user","content":"hi"}],"stream":true,"max_tokens":512,"temperature":0.7}"#
        )
        #expect(r.messages.map(\.role) == ["system", "user"])
        #expect(r.messages.map(\.content.text) == ["sys", "hi"])
        #expect(r.stream == true)
        #expect(r.max_tokens == 512)
    }

    @Test func arrayOfPartsContent() throws {
        let r = try decode(
            #"{"messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}]}"#
        )
        #expect(r.messages[0].content.text == "hi")
    }

    @Test func multipleTextPartsJoined() throws {
        let r = try decode(
            #"{"messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}]}"#
        )
        #expect(r.messages[0].content.text == "ab")
    }

    private func expectRefused(type: String, _ json: String) {
        do {
            _ = try decode(json)
            Issue.record("a \"\(type)\" content part was accepted")
        } catch let part as ChatContent.UnsupportedContentPart {
            #expect(part.type == type)
            #expect(part.description.contains("\"\(type)\""), "the refusal must name the part type")
        } catch {
            Issue.record("refused with \(error), not by content part type")
        }
    }

    /// A non-text part is refused by name, not dropped. Before this the part
    /// vanished at decode and the model answered the empty text around it.
    @Test func imagePartIsRefusedByName() {
        expectRefused(type: "image_url",
            #"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,xxx"}}]}]}"#)
    }

    /// Refusal is whole-request: the text beside the image would have been
    /// answered as if the image had never been sent.
    @Test func textBesideAnImagePartIsStillRefused() {
        expectRefused(type: "image_url",
            #"{"messages":[{"role":"user","content":[{"type":"text","text":"what is in this picture?"},{"type":"image_url","image_url":{"url":"data:image/png;base64,xxx"}}]}]}"#)
    }

    /// Every foreign type is named as itself, so a client sees which one.
    @Test func otherPartTypesAreRefusedByTheirOwnName() {
        expectRefused(type: "input_audio",
            #"{"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"xx","format":"wav"}}]}]}"#)
        expectRefused(type: "input_image",
            #"{"messages":[{"role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,xxx"}]}]}"#)
    }

    /// Only the part type decides: a text part in a later message after an
    /// image part in an earlier one is still refused, and a request with
    /// text parts alone still decodes.
    @Test func imagePartInAnEarlierMessageIsRefused() {
        expectRefused(type: "image_url",
            #"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,xxx"}}]},{"role":"assistant","content":"?"},{"role":"user","content":[{"type":"text","text":"hi"}]}]}"#)
    }

    /// A part that names no type but carries text is text (unchanged
    /// leniency); a `text` part with no text is a malformed body.
    @Test func typelessTextPartIsText() throws {
        let r = try decode(
            #"{"messages":[{"role":"user","content":[{"text":"hi"}]}]}"#
        )
        #expect(r.messages[0].content.text == "hi")
    }

    @Test func textPartWithoutTextIsMalformed() {
        #expect(throws: DecodingError.self) {
            _ = try decode(
                #"{"messages":[{"role":"user","content":[{"type":"text"}]}]}"#
            )
        }
    }

    @Test func nullContentWithToolCalls() throws {
        let r = try decode(
            #"{"messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"bash","arguments":"{}"}}]}]}"#
        )
        #expect(r.messages[0].role == "assistant")
        #expect(r.messages[0].content.text == "")
    }

    @Test func unknownTopLevelKeysIgnored() throws {
        let r = try decode(
            #"{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"bash"}}],"stream_options":{},"store":false,"max_completion_tokens":256}"#
        )
        #expect(r.messages.count == 1)
        #expect(r.max_tokens == nil)
        #expect(r.max_completion_tokens == 256)
    }

    @Test func stopAcceptsStringOrArray() throws {
        let one = try decode(
            #"{"messages":[{"role":"user","content":"hi"}],"stop":"END"}"#
        )
        #expect(one.stop?.values == ["END"])

        let many = try decode(
            #"{"messages":[{"role":"user","content":"hi"}],"stop":["END","USER:"]}"#
        )
        #expect(many.stop?.values == ["END", "USER:"])
    }

    @Test func nonStringStopThrows() {
        #expect(throws: DecodingError.self) {
            _ = try decode(
                #"{"messages":[{"role":"user","content":"hi"}],"stop":42}"#
            )
        }
    }

    @Test func finishReasonMappingIsTruthful() {
        #expect(openAIFinishReason(.stop) == "stop")
        #expect(openAIFinishReason(.length) == "length")
        #expect(openAIFinishReason(.cancelled) == "length")
        #expect(openAIFinishReason(nil) == nil)
    }

    @Test func nonterminalStreamingPayloadCarriesNullFinishReason() throws {
        let payload = completionPayload(
            id: "chatcmpl-test", text: nil, delta: "piece", finish: nil,
            model: "swiftlet-test"
        )
        let choices = try #require(payload["choices"] as? [[String: Any]])
        let choice = try #require(choices.first)
        #expect(choice["finish_reason"] is NSNull)

        let encoded = try JSONSerialization.data(withJSONObject: payload)
        let json = try #require(String(data: encoded, encoding: .utf8))
        #expect(json.contains(#""finish_reason":null"#))
    }

    @Test func terminalStreamingPayloadCarriesConcreteFinishReason() throws {
        let payload = completionPayload(
            id: "chatcmpl-test", text: nil, delta: "", finish: "length"
        )
        let choices = try #require(payload["choices"] as? [[String: Any]])
        let choice = try #require(choices.first)
        #expect(choice["finish_reason"] as? String == "length")
    }

    @Test func connectionOwnerCancelsQueuedAndActiveWork() {
        let owner = ConnectionGenerationOwner()
        let first = GenerationCancellation()
        let second = GenerationCancellation()
        owner.register(id: "first", cancellation: first)
        owner.register(id: "second", cancellation: second)

        owner.cancelAll()

        #expect(first.isCancelled)
        #expect(second.isCancelled)
    }

    @Test func completedWorkIsNoLongerOwnedByConnection() {
        let owner = ConnectionGenerationOwner()
        let completed = GenerationCancellation()
        owner.register(id: "done", cancellation: completed)
        owner.finish(id: "done")

        owner.cancelAll()

        #expect(!completed.isCancelled)
    }

    @Test func disconnectCancellationIsScopedToItsConnection() {
        let disconnectedOwner = ConnectionGenerationOwner()
        let liveOwner = ConnectionGenerationOwner()
        let disconnectedRequest = GenerationCancellation()
        let liveRequest = GenerationCancellation()
        disconnectedOwner.register(id: "queued", cancellation: disconnectedRequest)
        liveOwner.register(id: "active", cancellation: liveRequest)

        disconnectedOwner.cancelAll()

        #expect(disconnectedRequest.isCancelled)
        #expect(!liveRequest.isCancelled)
    }

    @Test func writeFailureCancelsOnlyItsOwnedRequest() {
        let owner = ConnectionGenerationOwner()
        let failedRequest = GenerationCancellation()
        let neighboringRequest = GenerationCancellation()
        owner.register(id: "failed", cancellation: failedRequest)
        owner.register(id: "neighbor", cancellation: neighboringRequest)

        #expect(owner.failWrite(id: "failed"))
        #expect(failedRequest.isCancelled)
        #expect(!neighboringRequest.isCancelled)
        #expect(!owner.failWrite(id: "unknown"))

        owner.cancelAll()
        #expect(neighboringRequest.isCancelled)
    }

    @Test func malformedInputThrows() {
        #expect(throws: DecodingError.self) {
            _ = try decode(#"{"messages":"nope"}"#)
        }
    }

    @Test func nonSpecContentTypeThrows() {
        #expect(throws: DecodingError.self) {
            _ = try decode(#"{"messages":[{"role":"user","content":42}]}"#)
        }
    }

    // MARK: OpenAI error objects

    @Test func errorObjectSeparatesClientAndServerErrors() throws {
        for (refusal, type) in [
            (RequestRefusal(status: .notFound, description: "why", code: "a_code"), "invalid_request_error"),
            (RequestRefusal(status: .internalServerError, description: "why", code: "a_code"), "server_error"),
        ] {
            let payload = try #require(JSONSerialization.jsonObject(
                with: jsonData(refusal.payload)) as? [String: Any])
            let error = try #require(payload["error"] as? [String: Any])
            #expect(error["message"] as? String == "why")
            #expect(error["type"] as? String == type)
            #expect(error["param"] is NSNull, "param is present and null when no field is at fault")
            #expect(error["code"] as? String == "a_code")
        }
    }

    @Test func undecodableBodyIsRefusedByPathAndProblem() {
        for (json, param, problem) in [
            (#"{}"#, "messages", "missing"),
            (#"{"messages":[{"role":"user","content":"hi"},{"content":"hi"}]}"#, "messages[1].role", "missing"),
            (#"{"messages":5}"#, "messages", "number"),
            (#"{"messages":[{"role":null,"content":"hi"}]}"#, "messages[0].role", "null"),
            (#"{"messages":[{"role":"user","content":[{"type":"text"}]}]}"#, "messages[0].content", "has no text"),
            (#"{"messages":[],"max_tokens":1.5}"#, nil, "1.5"),
            (#"{"messages":"#, nil, "not valid JSON"),
        ] as [(String, String?, String)] {
            do {
                _ = try decode(json)
                Issue.record("\(json) was decoded")
            } catch {
                let refusal = requestRefusal(for: error)
                #expect(refusal.status == .badRequest)
                #expect(refusal.code == "malformed_request")
                #expect(refusal.param == param)
                #expect(refusal.description.hasPrefix(param.map { $0 + ": " } ?? ""))
                #expect(refusal.description.contains(problem), "\(refusal)")
            }
        }
    }

    @Test func generationFailureKeepsItsStatus() {
        let full = generationRefusal(for: ContextWindowError.capacityExceeded(
            processed: 0, incoming: 9, maximum: 8))
        #expect(full.status == .badRequest)
        #expect(full.code == "context_length_exceeded")
        #expect(generationRefusal(for: ContextWindowError.emptyInput).status == .badRequest)
        #expect(generationRefusal(for: CancellationError()).status == .internalServerError)
    }

    // MARK: request limits, decided before the model is touched

    /// Neither a batch of choices nor best-of sampling is supported. The
    /// admission check must refuse the field before streaming can begin.
    @Test func multipleChoicesAreRefusedByName() throws {
        for field in ["n", "best_of"] {
            for value in [0, -5, 2, Int.max] {
                for stream in [false, true] {
                    let request = try decode(
                        #"{"messages":[],"\#(field)":\#(value),"stream":\#(stream)}"#)
                    do {
                        _ = try requestedMaxNew(request)
                        Issue.record("\(field)=\(value), stream=\(stream) was admitted")
                    } catch let refusal as RequestRefusal {
                        #expect(refusal.status == .badRequest)
                        #expect(refusal.description.hasPrefix(field + " "), "the refusal must name the field: \(refusal)")
                        #expect(refusal.description.contains("got \(value)"))
                        let payload = try #require(JSONSerialization.jsonObject(
                            with: jsonData(refusal.payload)) as? [String: Any])
                        let error = try #require(payload["error"] as? [String: String])
                        #expect(error["message"] == refusal.description)
                        #expect(error["type"] == "invalid_request_error")
                        #expect(error["param"] == field)
                        #expect(error["code"] == "unsupported_value")
                    }
                }
            }
        }
    }

    /// Absent, null and explicit single-choice fields keep the same budget.
    @Test func singleChoiceIsAdmittedAsBefore() throws {
        for json in [
            #"{"messages":[],"max_tokens":7}"#,
            #"{"messages":[],"max_tokens":7,"n":1}"#,
            #"{"messages":[],"max_tokens":7,"best_of":1}"#,
            #"{"messages":[],"max_tokens":7,"n":1,"best_of":1,"stream":true}"#,
            #"{"messages":[],"max_tokens":7,"n":null,"best_of":null}"#,
        ] {
            #expect(try requestedMaxNew(decode(json)) == 7)
        }
    }

    /// Fields the server cannot honour (`response_format`, `logprobs`,
    /// `top_logprobs`, `logit_bias`) are refused by name with `unsupported_value`
    /// — including wrong JSON types and streaming requests — before the prompt
    /// is rendered or a 200 head goes out.
    @Test func unsupportedFieldsAreRefusedByName() throws {
        let cases: [(field: String, valueJSON: String, detail: String)] = [
            // response_format
            ("response_format", #"{"type":"json_object"}"#, #"type "json_object""#),
            ("response_format", #"{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"object"}}}"#, #"type "json_schema""#),
            ("response_format", #"{"type":"text","extra":true}"#, "extra"),
            ("response_format", #"{"type":"text","extra":null}"#, "extra"),
            ("response_format", #"{}"#, "{}"),
            ("response_format", #"{"type":1}"#, "an object"),
            ("response_format", #""text""#, #""text""#),
            ("response_format", #"123"#, "123"),
            ("response_format", #"false"#, "false"),
            ("response_format", #"[]"#, "[]"),
            // logprobs
            ("logprobs", #"true"#, "true"),
            ("logprobs", #"0"#, "0"),
            ("logprobs", #"1"#, "1"),
            ("logprobs", #""false""#, #""false""#),
            ("logprobs", #"{}"#, "{}"),
            ("logprobs", #"[]"#, "[]"),
            // top_logprobs
            ("top_logprobs", "1e400", "out-of-range"),
            ("logit_bias", #"{"123":1e400}"#, "1 entry"),
            ("top_logprobs", #"1"#, "1"),
            ("top_logprobs", #"5"#, "5"),
            ("top_logprobs", #"-1"#, "-1"),
            ("top_logprobs", #"0.5"#, "0.5"),
            ("top_logprobs", #"99999999999999999999999"#, "1e+23"),
            ("top_logprobs", #"false"#, "false"),
            ("top_logprobs", #"true"#, "true"),
            ("top_logprobs", #""0""#, #""0""#),
            ("top_logprobs", #"{}"#, "{}"),
            ("top_logprobs", #"[]"#, "[]"),
            // logit_bias
            ("logit_bias", #"{"123":-100}"#, "1 entry"),
            ("logit_bias", #"{"123":0,"456":1}"#, "2 entries"),
            ("logit_bias", #"{"123":"bad"}"#, "1 entry"),
            ("logit_bias", #"[]"#, "[]"),
            ("logit_bias", #""{}""#, #""{}""#),
            ("logit_bias", #"false"#, "false"),
            ("logit_bias", #"0"#, "0"),
        ]
        for (field, valueJSON, detail) in cases {
            for stream in [false, true] {
                let request = try decode(
                    #"{"messages":[],"\#(field)":\#(valueJSON),"stream":\#(stream)}"#)
                do {
                    try refuseUnsupportedFields(request)
                    Issue.record("\(field)=\(valueJSON), stream=\(stream) was admitted")
                } catch let refusal as RequestRefusal {
                    #expect(refusal.status == .badRequest)
                    #expect(refusal.description.hasPrefix(field + " "),
                            "the refusal must name the field: \(refusal)")
                    #expect(refusal.description.contains(detail),
                            "expected \(detail) in \(refusal)")
                    let payload = try #require(JSONSerialization.jsonObject(
                        with: jsonData(refusal.payload)) as? [String: Any])
                    let error = try #require(payload["error"] as? [String: String])
                    #expect(error["message"] == refusal.description)
                    #expect(error["type"] == "invalid_request_error")
                    #expect(error["param"] == field)
                    #expect(error["code"] == "unsupported_value")
                }
            }
        }
    }

    /// Absent, null, and explicit no-op values for the unsupported fields are
    /// admitted without error, both streaming and non-streaming.
    @Test func noOpUnsupportedFieldsAreAdmitted() throws {
        for json in [
            #"{"messages":[]}"#,
            #"{"messages":[],"response_format":null}"#,
            #"{"messages":[],"response_format":{"type":"text"}}"#,
            #"{"messages":[],"logprobs":null}"#,
            #"{"messages":[],"logprobs":false}"#,
            #"{"messages":[],"top_logprobs":null}"#,
            #"{"messages":[],"top_logprobs":0}"#,
            #"{"messages":[],"logit_bias":null}"#,
            #"{"messages":[],"logit_bias":{}}"#,
            #"{"messages":[],"response_format":{"type":"text"},"logprobs":false,"top_logprobs":0,"logit_bias":{},"stream":true}"#,
            #"{"messages":[],"response_format":null,"logprobs":null,"top_logprobs":null,"logit_bias":null,"stream":true}"#,
        ] {
            try refuseUnsupportedFields(decode(json))
        }
    }

    /// `max_tokens: 0` is refused by the field's name. mlx-lm's server
    /// accepted 0 and let the generator reject it (mlx-lm `bacd9e8`); here it
    /// ran prefill and returned an empty completion. A negative value is
    /// refused the same way; before this it reached `ContextWindow`, whose
    /// error named an internal parameter.
    @Test func zeroOrNegativeMaxTokensIsRefusedByName() throws {
        for (json, field, value) in [
            (#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":0}"#, "max_tokens", 0),
            (#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":-5}"#, "max_tokens", -5),
            (#"{"messages":[{"role":"user","content":"hi"}],"max_completion_tokens":0}"#, "max_completion_tokens", 0),
            (#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":0,"max_completion_tokens":8}"#, "max_tokens", 0),
            (#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":8,"max_completion_tokens":-1}"#, "max_completion_tokens", -1),
        ] {
            let request = try decode(json)
            do {
                let n = try requestedMaxNew(request)
                Issue.record("\(field)=\(value) was admitted as a budget of \(n)")
            } catch let refusal as RequestRefusal {
                #expect(refusal.status == .badRequest)
                #expect(refusal.description.hasPrefix(field + " "), "the refusal must name the field: \(refusal)")
                #expect(refusal.description.contains("got \(value)"))
                #expect(refusal.param == field)
            }
        }
    }

    /// The unchanged acceptance: a positive budget passes through, the
    /// `max_tokens` spelling wins over `max_completion_tokens`, and a request
    /// naming neither gets the default.
    @Test func positiveMaxTokensIsAdmittedAsBefore() throws {
        #expect(try requestedMaxNew(decode(#"{"messages":[],"max_tokens":7}"#)) == 7)
        #expect(try requestedMaxNew(decode(#"{"messages":[],"max_completion_tokens":9}"#)) == 9)
        #expect(try requestedMaxNew(decode(#"{"messages":[],"max_tokens":7,"max_completion_tokens":9}"#)) == 7)
        #expect(try requestedMaxNew(decode(#"{"messages":[]}"#)) == RequestLimits.defaultMaxNew)
        #expect(RequestLimits.defaultMaxNew == 512, "the default budget is unchanged")
    }

    /// A `Content-Length` above the cap is refused from the head, before a
    /// body byte is read, as 413 naming the header, the value and the limit.
    /// At the cap it is admitted. A header that is not a non-negative integer
    /// is 400 naming the header; no header is not a refusal (chunked bodies
    /// are bounded as they arrive).
    @Test func contentLengthIsDecidedFromTheHead() {
        let limit = RequestLimits.maxBodyBytes
        #expect(limit == 256 << 20)
        #expect(requestBodyRefusal(contentLength: nil) == nil)
        #expect(requestBodyRefusal(contentLength: "0") == nil)
        #expect(requestBodyRefusal(contentLength: "\(limit)") == nil)
        #expect(requestBodyRefusal(contentLength: " 42 ") == nil)

        let over = requestBodyRefusal(contentLength: "\(limit + 1)")
        #expect(over?.status == .payloadTooLarge)
        #expect(over?.description.contains("Content-Length \(limit + 1)") == true)
        #expect(over?.description.contains("\(limit) bytes") == true)

        for bad in ["abc", "-1", "1e9", "", "12abc"] {
            let refusal = requestBodyRefusal(contentLength: bad)
            #expect(refusal?.status == .badRequest, "Content-Length \"\(bad)\" must be refused")
            #expect(refusal?.description.contains("Content-Length") == true)
            #expect(refusal?.description.contains("\"\(bad)\"") == true)
        }
        // A smaller limit is honoured, so the cap is one number in one place.
        #expect(requestBodyRefusal(contentLength: "11", limit: 10)?.status == .payloadTooLarge)
        #expect(requestBodyRefusal(contentLength: "10", limit: 10) == nil)
    }

    /// A body that declared no length is bounded chunk by chunk: the chunk
    /// that would carry the total past the limit is refused as 413.
    @Test func chunkedBodyIsBoundedAsItArrives() {
        let limit = RequestLimits.maxBodyBytes
        #expect(bodyLimitRefusal(accumulated: 0, incoming: limit) == nil)
        #expect(bodyLimitRefusal(accumulated: limit - 1, incoming: 1) == nil)
        let over = bodyLimitRefusal(accumulated: limit - 1, incoming: 2)
        #expect(over?.status == .payloadTooLarge)
        #expect(over?.description.contains("\(limit) bytes") == true)
        #expect(bodyLimitRefusal(accumulated: 5, incoming: 6, limit: 10)?.status == .payloadTooLarge)
        #expect(bodyLimitRefusal(accumulated: 5, incoming: 5, limit: 10) == nil)
    }
}
