import Foundation
import Metal
import Testing
@testable import SwiftletCore

/// The check every blocking command-buffer wait runs before reading results
/// back. A buffer that did not complete leaves the shared output buffers
/// holding whatever the last successful command wrote, so the step must stop
/// with a thrown error instead of reading them back and continuing.
@Suite struct GPUCommandErrorTests {
    @Test func completedBufferIsNoFailure() {
        #expect(GPUCommandError.check(
            status: .completed, error: nil, label: "a model step") == nil)
    }

    @Test func failedBufferNamesTheWorkAndTheCause() throws {
        let underlying = NSError(
            domain: MTLCommandBufferErrorDomain,
            code: Int(MTLCommandBufferError.timeout.rawValue),
            userInfo: [NSLocalizedDescriptionKey: "Caused GPU Timeout Error"])
        let failure = try #require(GPUCommandError.check(
            status: .error, error: underlying, label: "a model step"))
        #expect(failure.description.contains("a model step"))
        #expect(failure.description.contains("Caused GPU Timeout Error"))
        #expect(failure.description.contains("error"))
    }

    @Test func notCompletedWithoutADriverErrorStillFails() {
        let failure = GPUCommandError.check(
            status: .notEnqueued, error: nil, label: "gated_delta_step")
        #expect(failure != nil)
        #expect(failure?.description.contains("gated_delta_step") == true)
    }
}
