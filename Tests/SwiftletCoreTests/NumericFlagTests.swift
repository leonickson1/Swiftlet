import Testing
@testable import SwiftletCore

@Suite struct NumericFlagTests {
    private func port(_ args: String...) throws -> Int {
        try parseNumericFlag(args, "--port", default: 8080, in: 1...65535)
    }

    private func cacheGB(_ args: String...) throws -> Double {
        try parseNumericFlag(args, "--cache-gb", default: 2, in: cacheGBRange)
    }

    @Test func absentFlagUsesTheDefault() throws {
        #expect(try port("--model", "dir") == 8080)
        #expect(try cacheGB() == 2)
    }

    @Test func validValuesParse() throws {
        #expect(try port("--port", "1") == 1)
        #expect(try port("--model", "dir", "--port", "65535") == 65535)
        #expect(try cacheGB("--cache-gb", "0.5") == 0.5)
        #expect(try cacheGB("--cache-gb", "8") == 8)
    }

    @Test(arguments: ["80800x", "", "0", "-1", "65536", "80.5", "--model"])
    func badPortIsRefusedByName(_ value: String) {
        #expect(throws: NumericFlagError(flag: "--port", value: value)) {
            try port("--port", value)
        }
    }

    @Test(arguments: ["2GB", "0", "-1", "nan", "inf", "1e30"])
    func badCacheSizeIsRefusedByName(_ value: String) {
        #expect(throws: NumericFlagError(flag: "--cache-gb", value: value)) {
            try cacheGB("--cache-gb", value)
        }
    }

    @Test func flagWithoutAValueIsRefused() {
        #expect(throws: NumericFlagError(flag: "--port", value: nil)) {
            try port("--port")
        }
    }

    @Test func messageNamesTheFlagAndTheValue() {
        #expect(NumericFlagError(flag: "--port", value: "80800x").description
            == "invalid value \"80800x\" for --port")
        #expect(NumericFlagError(flag: "--port", value: nil).description
            == "missing value for --port")
    }
}
