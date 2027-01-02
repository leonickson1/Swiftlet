import Foundation
import Testing
@testable import SwiftletCLI

@Suite struct ChatTurnsTests {
    @Test func flagsAndValuesAreNotTurns() throws {
        let args = ["hi", "--system", "be brief", "--greedy", "next", "--max-new", "64",
                    "--cache-gb", "0.5", "--temperature", "0.2", "--top-p", "0.9", "--seed", "7", "-1"]
        #expect(try parseChatTurns(args[...]).turns == ["hi", "next", "-1"])
    }

    @Test func flagsAloneLeaveTheDefaultTurnToTheCaller() throws {
        #expect(try parseChatTurns(["--greedy", "--system", "--literal"]).turns == [])
    }

    @Test func thinkingIsAFlagOnlyOutsideAValue() throws {
        let parsed = try parseChatTurns(["one", "--think", "--greedy", "two"])
        #expect(parsed.thinking)
        #expect(parsed.turns == ["one", "two"])
        #expect(try !parseChatTurns(["--system", "--think"]).thinking)
    }

    @Test func typoIsRejectedBeforeItsValueBecomesATurn() {
        #expect(throws: UnknownChatFlag(flag: "--max_new")) {
            try parseChatTurns(["hi", "--max_new", "64"])
        }
    }

    @Test func pipedStdinWithoutPromptBecomesThePrompt() {
        #expect(buildChatTurns([], stdin: "What is the capital of France?\n")
                == ["What is the capital of France?"])
        #expect(buildChatTurns([], stdin: "What is the capital of France?")
                == ["What is the capital of France?"])
    }

    @Test func pipedStdinWithPromptIsAppendedAfterBlankLine() {
        #expect(buildChatTurns(["Review this diff"], stdin: "  context\n+added\n")
                == ["Review this diff\n\n  context\n+added"])
    }

    @Test func pipedStdinWithSeveralTurnsAppendsToTheLastTurn() {
        #expect(buildChatTurns(["Be brief.", "Review this diff"], stdin: "+added\n")
                == ["Be brief.", "Review this diff\n\n+added"])
    }

    @Test func emptyOrAbsentStdinAddsNothing() {
        #expect(buildChatTurns([], stdin: nil) == [])
        #expect(buildChatTurns([], stdin: "") == [])
        #expect(buildChatTurns([], stdin: "   \n\t\n") == [])
        #expect(buildChatTurns(["Hello"], stdin: nil) == ["Hello"])
        #expect(buildChatTurns(["Hello"], stdin: "") == ["Hello"])
        #expect(buildChatTurns(["Hello"], stdin: "\n") == ["Hello"])
        #expect(buildChatTurns(["First", "Second"], stdin: "") == ["First", "Second"])
    }

    @Test func decodeChatStdinRejectsInvalidUTF8() throws {
        #expect(try decodeChatStdin(Data()) == "")
        #expect(try decodeChatStdin(Data("hello\n".utf8)) == "hello\n")
        #expect(throws: InvalidChatStdin()) {
            _ = try decodeChatStdin(Data([0xFF, 0xFE]))
        }
    }

    @Test func quotedBlockIsOneTurn() {
        func turns(_ lines: [String]) -> [String] {
            var input = lines.makeIterator()
            var turns: [String] = []
            while let turn = readChatTurn({ _ in input.next() }) { turns.append(turn) }
            return turns
        }
        #expect(turns(["one", "\"\"\"", "  two", "", "  \"\"\"", "/exit", "\"\"\" ", "three"])
                == ["one", "  two\n\n  \"\"\"\n/exit", "three"])
        #expect(turns(["say \"\"\"", "\"\"\"", "\"\"\""]) == ["say \"\"\"", ""])
        #expect(turns(["\"\"\"", "never closed"]) == [])
    }

    @Test func chatLineAppendsAUserTurn() {
        var messages = [["role": "system", "content": "be brief"]]
        #expect(handleChatLine("  /etc/hosts ", messages: &messages) == .answer)
        #expect(messages == [["role": "system", "content": "be brief"],
                             ["role": "user", "content": "  /etc/hosts "]])
    }

    @Test func blankChatLineIsIgnored() {
        var messages = [["role": "user", "content": "hi"]]
        for line in ["", "   ", "\t"] {
            #expect(handleChatLine(line, messages: &messages) == .ignore)
        }
        #expect(messages == [["role": "user", "content": "hi"]])
    }

    @Test func resetClearsTheConversationButKeepsTheSystemPrompt() {
        let system = ["role": "system", "content": "be brief"]
        var messages = [system, ["role": "user", "content": "hi"], ["role": "assistant", "content": "hello"]]
        #expect(handleChatLine("/reset", messages: &messages) == .ignore)
        #expect(messages == [system])

        messages = [["role": "user", "content": "hi"]]
        #expect(handleChatLine(" /reset ", messages: &messages) == .ignore)
        #expect(messages == [])
    }

    @Test func exitCommandAndEndOfInputLeaveTheLoop() {
        var messages: [[String: String]] = []
        #expect(handleChatLine("/exit", messages: &messages) == .exit)
        #expect(handleChatLine(nil, messages: &messages) == .exit)
        #expect(messages == [])
    }
}
