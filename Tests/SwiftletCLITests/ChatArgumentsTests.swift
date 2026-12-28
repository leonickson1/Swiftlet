import Testing
@testable import SwiftletCLI

@Suite struct ChatArgumentsTests {
    @Test func preservesTurnsAndSkipsKnownFlags() throws {
        #expect(try parseChatTurns(["Hi", "--max-new", "64", "--greedy", "Next",
                                    "--cache-gb", "0.5", "--system", "System prompt", "Last"])
                == ["Hi", "Next", "Last"])
        #expect(try parseChatTurns([]).isEmpty)
        #expect(try parseChatTurns(["--system", "--literal", "-single-dash"]) == ["-single-dash"])
    }

    @Test(arguments: ["--max_new", "--unknown", "--greedy=true"])
    func refusesUnknownFlagsBeforeTheirValues(_ flag: String) {
        #expect(throws: ChatFlagError(flag: flag)) {
            try parseChatTurns(["Hi", "--greedy", flag, "64"])
        }
    }

    @Test func messageNamesTheUnknownFlag() {
        #expect(ChatFlagError(flag: "--max_new").description == "unknown flag \"--max_new\" for chat")
    }
}
