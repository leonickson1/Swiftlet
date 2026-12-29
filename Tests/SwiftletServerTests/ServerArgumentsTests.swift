import Testing
@testable import SwiftletServer

@Suite struct ServerArgumentsTests {
    @Test func acceptsKnownFlagsAndValuesInAnyOrder() throws {
        try validateServerFlags(["--cache-gb", "4", "--model", "my models/local.qpack", "--port", "9000"])
        try validateServerFlags(["--model", "./--model"])
        try validateServerFlags([])
    }

    @Test(arguments: ["--cache_gb", "--prot", "-x", "stray"])
    func unknownArgumentsAreRejected(argument: String) {
        #expect(throws: ServerArgumentError.unknownFlag(argument)) {
            try validateServerFlags(["--model", "local.qpack", argument, "4"])
        }
    }

    @Test func missingValuesAreRejected() {
        #expect(throws: ServerArgumentError.missingValue("--port")) {
            try validateServerFlags(["--model", "local.qpack", "--port"])
        }
        #expect(throws: ServerArgumentError.missingValue("--model")) {
            try validateServerFlags(["--model", "--port", "9000"])
        }
    }

    @Test func unknownFlagCannotBeSwallowedAsAValue() {
        #expect(throws: ServerArgumentError.unknownFlag("--cache_gb")) {
            try validateServerFlags(["--model", "--cache_gb", "4"])
        }
    }

    @Test func numericValuesRemainTheNumericParsersResponsibility() throws {
        try validateServerFlags(["--model", "local.qpack", "--port", "-1", "--cache-gb", "bad"])
    }
}
