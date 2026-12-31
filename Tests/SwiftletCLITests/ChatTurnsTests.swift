import Foundation
import Testing
@testable import SwiftletCLI

@Suite struct ChatTurnsTests {
    @Test func flagsAndValuesAreNotTurns() throws {
        let args = ["hi", "--system", "be brief", "--greedy", "next", "--max-new", "64",
                    "--cache-gb", "0.5", "-1"]
        #expect(try parseChatTurns(args[...]) == ["hi", "next", "-1"])
    }

    @Test func flagsAloneLeaveTheDefaultTurnToTheCaller() throws {
        #expect(try parseChatTurns(["--greedy", "--system", "--literal"]) == [])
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

    @Test func emptyOrAbsentStdinBehavesAsBefore() {
        #expect(buildChatTurns([], stdin: nil) == [defaultChatTurn])
        #expect(buildChatTurns([], stdin: "") == [defaultChatTurn])
        #expect(buildChatTurns([], stdin: "   \n\t\n") == [defaultChatTurn])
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
}
