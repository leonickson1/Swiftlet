import Foundation

/// Parse once for both streamed deltas and the assembled assistant message.
/// A partial tag, an unfinished call or a possible separator can delay text.
struct ToolCallStream {
    enum Part {
        case text(String)
        case call(ChatToolCall, index: Int)
    }

    private static let open = Array("<tool_call>".utf8)
    private static let close = Array("</tool_call>".utf8)
    private let tools: [ChatTool]
    private var buffer: [UInt8] = []
    private var inside = false
    private var matched = 0
    private(set) var calls: [ChatToolCall] = []
    private(set) var text = ""

    // A newline after a call may separate it from the next call. Hold only
    // that whitespace until we know whether another valid call follows.
    private var separator: String?

    init(tools: [ChatTool]) { self.tools = tools }

    // A JSON string can contain a literal closing tag. Scan across chunks,
    // counting escaped quotes correctly, without interpreting Qwen's raw text.
    private enum Body { case start, json, string, escaped, other }
    private var body = Body.start

    private mutating func quoted(_ byte: UInt8) -> Bool {
        switch (body, byte) {
        case (.start, 9), (.start, 10), (.start, 13), (.start, 32): break
        case (.start, UInt8(ascii: "{")): body = .json
        case (.start, _): body = .other
        case (.json, UInt8(ascii: "\"")): body = .string
        case (.string, UInt8(ascii: "\\")): body = .escaped
        case (.string, UInt8(ascii: "\"")): body = .json
        case (.escaped, _): body = .string
        default: break
        }
        return body == .string || body == .escaped
    }

    mutating func consume(_ delta: String) -> [Part] {
        guard !tools.isEmpty else {
            text += delta
            return [.text(delta)]
        }
        var parts: [Part] = []
        for byte in delta.utf8 {
            buffer.append(byte)
            if inside && quoted(byte) {
                matched = 0
                continue
            }
            let tag = inside ? Self.close : Self.open
            // Neither delimiter contains '<' except as its first byte.
            matched = byte == tag[matched] ? matched + 1 : (byte == tag[0] ? 1 : 0)
            guard matched == tag.count else { continue }
            let body = String(decoding: buffer.dropLast(tag.count), as: UTF8.self)
            if !inside {
                emit(body, into: &parts)
            } else if let call = parse(body) {
                separator = ""
                parts.append(.call(call, index: calls.count))
                calls.append(call)
            } else {
                emit("<tool_call>" + body + "</tool_call>", into: &parts)
            }
            buffer.removeAll(keepingCapacity: true)
            inside.toggle()
            self.body = .start
            matched = 0
        }
        if !inside && buffer.count > matched {
            emit(String(decoding: buffer.dropLast(matched), as: UTF8.self), into: &parts)
            buffer.removeFirst(buffer.count - matched)
        }
        return parts
    }

    /// A truncated tag or unfinished call is still part of the model's answer.
    mutating func finish() -> [Part] {
        let tail = (inside ? "<tool_call>" : "") + String(decoding: buffer, as: UTF8.self)
        buffer.removeAll()
        inside = false
        matched = 0
        var parts: [Part] = []
        emit(tail, into: &parts, final: true)
        return parts
    }

    private mutating func emit(_ value: String, into parts: inout [Part], final: Bool = false) {
        if !final, separator != nil, value.unicodeScalars.allSatisfy(\.properties.isWhitespace) {
            separator?.append(value)
            return
        }
        let delta = (separator ?? "") + value
        separator = nil
        if !delta.isEmpty {
            text += delta
            parts.append(.text(delta))
        }
    }

    private func parse(_ body: String) -> ChatToolCall? {
        let name: String
        let arguments: [String: Any]
        if let obj = try? JSONSerialization.jsonObject(with: Data(body.utf8)) as? [String: Any],
           let fn = obj["name"] as? String, tools.contains(where: { $0.name == fn }),
           let args = obj["arguments"] as? [String: Any] {
            name = fn
            arguments = args
        } else if let (fn, args) = qwenCall(body) {
            name = fn
            arguments = args
        } else {
            return nil
        }
        guard let data = try? JSONSerialization.data(withJSONObject: arguments, options: [.sortedKeys]) else {
            return nil
        }
        return ChatToolCall(id: "call_" + UUID().uuidString, type: "function",
            function: .init(name: name, arguments: String(decoding: data, as: UTF8.self)))
    }

    /// Qwen3.6's own chat_template.jinja uses a function tag with one
    /// parameter tag per argument. A string like "001" must stay a string.
    private func qwenCall(_ body: String) -> (String, [String: Any])? {
        let scanner = Scanner(string: body.trimmingCharacters(in: .whitespacesAndNewlines))
        scanner.charactersToBeSkipped = nil
        scanner.caseSensitive = true
        guard scanner.scanString("<function=") != nil,
              let name = scanner.scanUpToString(">"), scanner.scanString(">") != nil,
              let tool = tools.first(where: { $0.name == name }) else { return nil }
        var args: [String: Any] = [:]
        while true {
            _ = scanner.scanCharacters(from: .whitespacesAndNewlines)
            if scanner.scanString("</function>") != nil { break }
            guard scanner.scanString("<parameter=") != nil,
                  let key = scanner.scanUpToString(">"), scanner.scanString(">") != nil,
                  args[key] == nil else { return nil }
            var value = scanner.scanUpToString("</parameter>") ?? ""
            guard scanner.scanString("</parameter>") != nil else { return nil }
            if value.first?.isNewline == true { value.removeFirst() }
            if value.last?.isNewline == true { value.removeLast() }
            if let type = tool.parameterTypes[key], type != "string" {
                // Qwen can spell a boolean as True or False in a parameter tag.
                if type == "boolean" { value = value.lowercased() }
                guard let decoded = try? JSONSerialization.jsonObject(
                    with: Data(value.utf8), options: [.fragmentsAllowed]) else { return nil }
                args[key] = decoded
            } else {
                args[key] = value
            }
        }
        return scanner.isAtEnd ? (name, args) : nil
    }
}
