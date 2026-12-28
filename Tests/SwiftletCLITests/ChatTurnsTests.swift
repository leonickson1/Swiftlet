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
}
