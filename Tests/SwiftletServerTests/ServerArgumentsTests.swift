import Foundation
import Testing
@testable import SwiftletServer

@Suite struct ServerArgumentsTests {
    @Test func acceptsKnownFlagsAndValuesInAnyOrder() throws {
        try validateServerFlags(["--cache-gb", "4", "--model", "my models/local.qpack", "--port", "9000"])
        try validateServerFlags(["--model", "./--model"])
        try validateServerFlags(["--model-name", "team/checkpoint", "--model", "local.qpack"])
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

    @Test(arguments: ["", " \t"])
    func blankModelNameIsRejected(name: String) {
        #expect(throws: ServerArgumentError.missingValue("--model-name")) {
            try validateServerFlags(["--model-name", name])
        }
    }

    @Test func modelIDStripsOnlyTheFinalQpackSuffix() {
        func id(_ path: String) -> String {
            servedModelID(for: URL(fileURLWithPath: path), override: nil)
        }
        #expect(id("/models/qwen3.6-35b.qpack/") == "qwen3.6-35b")
        #expect(id("local.qpack.qpack") == "local.qpack")
        #expect(id("local.qpack.backup") == "local.qpack.backup")
        #expect(id("models/.qpack") == ".qpack")
    }

    @Test func explicitIDIsUsedVerbatim() {
        let directory = URL(fileURLWithPath: "local.qpack")
        #expect(servedModelID(for: directory, override: "team/other.qpack") == "team/other.qpack")
    }

    @Test func startupFillSwitchTakesNoValue() throws {
        try validateServerFlags(["--no-startup-fill"])
        try validateServerFlags(["--no-startup-fill", "--model", "local.qpack", "--port", "9000"])
        try validateServerFlags(["--model", "local.qpack", "--no-startup-fill"])
        #expect(throws: ServerArgumentError.unknownFlag("off")) {
            try validateServerFlags(["--model", "local.qpack", "--no-startup-fill", "off"])
        }
        #expect(throws: ServerArgumentError.missingValue("--model")) {
            try validateServerFlags(["--model", "--no-startup-fill"])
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
