struct UnknownChatFlag: Error, Equatable, CustomStringConvertible {
    let flag: String

    var description: String { "unknown flag \(String(reflecting: flag)) for chat" }
}

/// Collect positional turns after the model directory. The caller reads flag values.
func parseChatTurns(_ arguments: ArraySlice<String>) throws -> [String] {
    var args = arguments.makeIterator()
    var turns: [String] = []
    while let arg = args.next() {
        switch arg {
        case "--max-new", "--cache-gb", "--system":
            _ = args.next()
        case "--greedy":
            continue
        default:
            if arg.hasPrefix("--") { throw UnknownChatFlag(flag: arg) }
            turns.append(arg)
        }
    }
    return turns
}
