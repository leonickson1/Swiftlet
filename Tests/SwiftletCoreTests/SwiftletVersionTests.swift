import Testing
@testable import SwiftletCore

struct SwiftletVersionTests {
    @Test func isMajorMinorPatch() throws {
        #expect(try /(0|[1-9][0-9]*)(\.(0|[1-9][0-9]*)){2}/.wholeMatch(in: SwiftletVersion.string) != nil)
    }
}
