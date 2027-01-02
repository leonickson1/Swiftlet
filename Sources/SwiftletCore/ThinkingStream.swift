package struct UnsupportedThinking: Error, CustomStringConvertible {
    package init() {}
    package var description: String { "this model's chat template does not support thinking" }
}

/// The template already supplied the opening tag. Only the first closing
/// tag changes channels. A length stop before it has no answer.
package struct ThinkingStream {
    package typealias Delta = (reasoning: String, content: String)

    private static let close = Array("</think>".utf8)
    private var pending: [UInt8] = []
    private var thinking: Bool
    private var expectSeparator: Bool

    package init(enabled: Bool, bareTag: Bool) {
        thinking = enabled
        expectSeparator = enabled && !bareTag
    }

    package mutating func consume(_ delta: String) -> Delta {
        guard thinking || expectSeparator else { return ("", delta) }
        pending.append(contentsOf: delta.utf8)
        var reasoning = ""
        if thinking {
            guard let tag = pending.firstRange(of: Self.close) else {
                // Only a proper prefix of the ASCII delimiter can be unstable.
                var hold = min(pending.count, Self.close.count - 1)
                while hold > 0 && !pending.suffix(hold).elementsEqual(Self.close.prefix(hold)) {
                    hold -= 1
                }
                let text = String(decoding: pending.dropLast(hold), as: UTF8.self)
                pending.removeFirst(pending.count - hold)
                return (text, "")
            }
            reasoning = String(decoding: pending[..<tag.lowerBound], as: UTF8.self)
            pending.removeFirst(tag.upperBound)
            thinking = false
        }
        // Qwen3.6 separates the answer with two newlines. Qwen4's bare
        // tag has no separator. Preserve any other leading whitespace.
        if expectSeparator {
            if pending.isEmpty || pending == [10] { return (reasoning, "") }
            if pending.starts(with: [10, 10]) { pending.removeFirst(2) }
            expectSeparator = false
        }
        let content = String(decoding: pending, as: UTF8.self)
        pending.removeAll()
        return (reasoning, content)
    }

    package mutating func finish() -> Delta {
        let tail = String(decoding: pending, as: UTF8.self)
        pending.removeAll()
        return thinking ? (tail, "") : ("", tail)
    }
}
