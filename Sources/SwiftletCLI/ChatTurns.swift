import Foundation

struct UnknownChatFlag: Error, Equatable, CustomStringConvertible {
    let flag: String

    var description: String { "unknown flag \(String(reflecting: flag)) for chat" }
}

struct InvalidChatStdin: Error, Equatable, CustomStringConvertible {
    var description: String { "stdin is not valid UTF-8" }
}

/// Collect positional turns after the model directory. The caller reads flag values.
func parseChatTurns(_ arguments: ArraySlice<String>) throws -> (turns: [String], thinking: Bool) {
    var args = arguments.makeIterator()
    var turns: [String] = []
    var thinking = false
    while let arg = args.next() {
        switch arg {
        case "--max-new", "--cache-gb", "--system", "--temperature", "--top-p", "--seed":
            _ = args.next()
        case "--think":
            thinking = true
        case "--greedy":
            continue
        default:
            if arg.hasPrefix("--") { throw UnknownChatFlag(flag: arg) }
            turns.append(arg)
        }
    }
    return (turns, thinking)
}

/// Save the answer pipe before routing process-wide diagnostics to stderr.
/// This is only used by the standalone chat command, never by the library.
func reserveAnswerOutput() throws -> FileHandle {
    fflush(stdout)
    let fd = dup(STDOUT_FILENO)
    guard fd >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
    let output = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
    guard dup2(STDERR_FILENO, STDOUT_FILENO) >= 0 else {
        throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
    }
    return output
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
        return parsedTurns
    }
    guard !parsedTurns.isEmpty else {
        return [piped]
    }
    var turns = parsedTurns
    turns[turns.count - 1] += "\n\n" + piped
    return turns
}

/// Read one turn: a line, or the lines between two `"""` lines. Nil is end of input.
func readChatTurn(_ readLine: (_ prompt: String) -> String?) -> String? {
    // Only at the start of a line: pasted Python has indented ones of its own.
    func isDelimiter(_ line: String) -> Bool {
        line.hasPrefix("\"\"\"") && line.dropFirst(3).allSatisfy(\.isWhitespace)
    }
    guard let first = readLine(">>> ") else { return nil }
    guard isDelimiter(first) else { return first }
    var block: [String] = []
    while let line = readLine("... ") {
        if isDelimiter(line) { return block.joined(separator: "\n") }
        block.append(line)
    }
    return nil
}

enum ChatLineAction: Equatable { case answer, ignore, exit }

/// Apply one turn typed in interactive chat to the conversation. Nil is end of input.
func handleChatLine(_ line: String?, messages: inout [[String: String]]) -> ChatLineAction {
    guard let line else { return .exit }
    switch line.trimmingCharacters(in: .whitespacesAndNewlines) {
    case "":
        return .ignore
    case "/exit":
        return .exit
    case "/reset":
        messages.removeAll { $0["role"] != "system" }
        return .ignore
    default:
        messages.append(["role": "user", "content": line])
        return .answer
    }
}
