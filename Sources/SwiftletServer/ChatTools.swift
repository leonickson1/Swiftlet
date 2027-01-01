import Foundation
import SwiftletCore

/// Preserve arbitrary JSON Schema fields and the types of nested arguments
/// when handing them to the tokenizer, including booleans and explicit nulls.
private struct ToolValue: Decodable, Sendable {
    let value: (any Sendable)?

    init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()
        if c.decodeNil() { value = nil }
        else if let s = try? c.decode(String.self) { value = s }
        else if let b = try? c.decode(Bool.self) { value = b }
        else if let n = try? c.decode(Int.self) { value = n }
        else if let n = try? c.decode(Double.self) { value = n }
        else if let a = try? c.decode([ToolValue].self) { value = a.map(\.value) }
        else { value = try c.decode([String: ToolValue].self).mapValues(\.value) }
    }
}

struct ChatTool: Decodable, Sendable {
    let name: String
    let definition: [String: any Sendable]
    let parameterTypes: [String: String]

    init(from decoder: Decoder) throws {
        struct Spec: Decodable {
            let type: String
            let function: [String: ToolValue]?
        }
        let spec = try Spec(from: decoder)
        guard spec.type == "function", let function = spec.function,
              let name = function["name"]?.value as? String, !name.isEmpty else {
            throw RequestRefusal(status: .badRequest,
                description: "tools must be named functions, got \(spec.type)", param: "tools")
        }
        self.name = name
        definition = ["type": "function", "function": function.mapValues(\.value)]
        let parameters = function["parameters"]?.value as? [String: Any]
        let properties = parameters?["properties"] as? [String: Any] ?? [:]
        parameterTypes = properties.compactMapValues { ($0 as? [String: Any])?["type"] as? String }
    }
}

struct ToolChoice: Decodable {
    let enabled: Bool

    init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()
        let value: String
        if let mode = try? c.decode(String.self) {
            if mode == "auto" || mode == "none" {
                enabled = mode == "auto"
                return
            }
            value = mode
        } else {
            value = try c.decode(ChatTool.self).name
        }
        throw RequestRefusal(status: .badRequest,
            description: "unsupported tool_choice \"\(value)\": use auto or none", param: "tool_choice")
    }
}

struct ChatToolCall: Decodable, Sendable {
    struct Function: Decodable, Sendable {
        let name: String
        let arguments: String
    }
    let id: String
    let type: String
    let function: Function

    // Chat Completions carries a JSON string. Qwen iterates the argument
    // object, so passing the wire representation straight through loses it.
    func forTemplate() throws -> [String: any Sendable] {
        guard type == "function",
              let args = try? JSONDecoder().decode([String: ToolValue].self,
                                                   from: Data(function.arguments.utf8)) else {
            throw RequestRefusal(status: .badRequest,
                description: "tool_calls must be functions with JSON object arguments", param: "messages")
        }
        let fn: [String: any Sendable] = ["name": function.name, "arguments": args.mapValues(\.value)]
        return ["type": type, "id": id, "function": fn]
    }

    func payload(index: Int? = nil) -> [String: Any] {
        var result: [String: Any] = [
            "id": id, "type": type,
            "function": ["name": function.name, "arguments": function.arguments],
        ]
        if let index { result["index"] = index }
        return result
    }
}

extension ChatRequest {
    var activeTools: [ChatTool] { tool_choice?.enabled == false ? [] : tools ?? [] }

    // Qwen repeats the same markup for every argument. The standard
    // three-token ban can force a call to end after its first parameter.
    var requestedNGram: Int? {
        no_repeat_ngram ?? (activeTools.isEmpty ? nil : 0)
    }

    func prompt(foldDeveloperRole: Bool) throws -> SwiftletSession.ChatPrompt {
        let plain = chatMessages(self, foldDeveloperRole: foldDeveloperRole)
        let definitions = activeTools.map(\.definition)
        guard thinking || !definitions.isEmpty || messages.contains(where: {
            $0.tool_calls?.isEmpty == false || $0.tool_call_id != nil
        }) else { return .text(plain) }

        var history: [[String: any Sendable]] = plain
        for (i, message) in messages.enumerated() {
            if thinking, message.role == "assistant" {
                history[i]["reasoning_content"] = message.reasoning_content ?? ""
            }
            if let calls = message.tool_calls, !calls.isEmpty {
                history[i]["tool_calls"] = try calls.map { try $0.forTemplate() }
            }
            if let id = message.tool_call_id { history[i]["tool_call_id"] = id }
        }
        return .structured(messages: history, definitions: definitions.isEmpty ? nil : definitions,
                           thinking: thinking)
    }
}
