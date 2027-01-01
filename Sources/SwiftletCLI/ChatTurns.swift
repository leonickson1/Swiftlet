import Foundation

struct UnknownChatFlag: Error, Equatable, CustomStringConvertible {
    let flag: String

    var description: String { "unknown flag \(String(reflecting: flag)) for chat" }
}

struct InvalidChatStdin: Error, Equatable, CustomStringConvertible {
    var description: String { "stdin is not valid UTF-8" }
}

let defaultChatTurn = "What is the capital of Spain?"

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

/// Decode piped stdin bytes as UTF-8, failing cleanly on invalid byte sequences.
func decodeChatStdin(_ data: Data) throws -> String {
    guard let text = String(data: data, encoding: .utf8) else {
        throw InvalidChatStdin()
    }
    return text
}

/// Combine parsed CLI turns with optional piped stdin text.
/// Empty or whitespace-only stdin behaves as if nothing were piped.
func buildChatTurns(_ parsedTurns: [String], stdin: String?) -> [String] {
    var piped = stdin ?? ""
    while piped.last?.isNewline == true {
        piped.removeLast()
    }
    guard !piped.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
        return parsedTurns.isEmpty ? [defaultChatTurn] : parsedTurns
    }
    guard !parsedTurns.isEmpty else {
        return [piped]
    }
    var turns = parsedTurns
    turns[turns.count - 1] += "\n\n" + piped
    return turns
}
