import CEditline
import Foundation

/// Reads lines for interactive chat: through libedit when stdin and stdout are
/// both terminals, otherwise with plain `readLine()`.
///
/// On the main actor because the threads that run other async code block
/// signals: libedit would never see Ctrl-C there.
@MainActor struct LineEditor {
    private let editing = isatty(STDIN_FILENO) != 0 && isatty(STDOUT_FILENO) != 0

    init() {
        guard editing else { return }
        // In the C locale libedit edits bytes: a backspace would remove half
        // of an accented letter.
        setlocale(LC_CTYPE, "UTF-8")
        // Tab completes file names by default, which would garble pasted code.
        rl_bind_key(9, rl_insert)
    }

    /// Read one turn and make it available to the up arrow, for this session only.
    func readTurn() -> String? {
        guard let turn = readChatTurn(readLine(prompt:)) else { return nil }
        // libedit would cut a longer turn short when recalling it.
        if editing, !turn.allSatisfy(\.isWhitespace), turn.unicodeScalars.count <= 1000 {
            add_history(turn)
        }
        return turn
    }

    private func readLine(prompt: String) -> String? {
        guard editing else {
            print(prompt, terminator: "")
            fflush(stdout)
            return Swift.readLine()
        }
        fflush(stdout)
        guard let line = readline(prompt) else { return nil }
        defer { free(line) }
        return String(cString: line)
    }
}
