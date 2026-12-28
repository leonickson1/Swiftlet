/// An unrecognized command-line flag in the chat command.
struct ChatFlagError: Error, Equatable, CustomStringConvertible {
    let flag: String

    var description: String { "unknown flag \"\(flag)\" for chat" }
}

/// Positional arguments after the model directory are user turns; recognized
/// flags and their values are excluded from the conversation.
func parseChatTurns(_ args: [String]) throws -> [String] {
    var turns: [String] = []
    var skip = false
    for arg in args {
        if skip { skip = false; continue }
        switch arg {
        case "--max-new", "--cache-gb", "--system":
            skip = true
        case "--greedy":
            continue
        default:
            if arg.hasPrefix("--") { throw ChatFlagError(flag: arg) }
            turns.append(arg)
        }
    }
    return turns
}
