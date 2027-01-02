import Foundation
import Testing
@testable import SwiftletCore

/// The numeric host-memory probe and the budget check it feeds. The decision
/// is a pure function over injected numbers; the probe itself is exercised
/// on the platforms that have one.
@Suite struct HostMemoryTests {
    private func gb(_ n: Double) -> UInt64 { UInt64(n * Double(1 << 30)) }

    /// host_statistics64 already folds the speculative pages into free_count
    /// (XNU reports free_count = vm_page_free_count + vm_page_speculative_count),
    /// so available is free + inactive; adding speculative_count again counts
    /// those pages twice. Measured on two 16 GB M1 minis, the double count
    /// overstated available memory by 622 MB and 126 MB.
    @Test func speculativePagesAreNotCountedTwice() {
        #expect(HostMemory.availablePages(free: 1000, inactive: 500, speculative: 200) == 1500)
    }

    @Test func budgetWithinAvailableRoomSaysNothing() {
        let probe = HostMemory(totalBytes: gb(16), availableBytes: gb(8))
        #expect(HostMemory.budgetAssessment(budgetBytes: Int(gb(2)), probe: probe) == nil)
        #expect(HostMemory.budgetAssessment(budgetBytes: Int(gb(8)), probe: probe) == nil,
                "at the measured room exactly, no warning")
    }

    @Test func budgetPastAvailableRoomWarnsAndNamesTheNumbers() {
        let probe = HostMemory(totalBytes: gb(16), availableBytes: gb(3))
        let warning = HostMemory.budgetAssessment(budgetBytes: Int(gb(8)), probe: probe)
        #expect(warning != nil)
        #expect(warning?.contains("8.00 GB") == true, "the budget is named")
        #expect(warning?.contains("3.00 GB") == true, "the measured room is named")
        #expect(warning?.contains("explicit budget wins") == true,
                "the probe informs; it never overrides the operator's flag")
    }

    /// No probe (non-Darwin stub, or a Mach refusal): the server behaves
    /// exactly as before — no warning, no decision.
    @Test func absentProbeSaysNothing() {
        #expect(HostMemory.budgetAssessment(budgetBytes: Int(gb(64)), probe: nil) == nil)
    }

    @Test func zeroOrNegativeBudgetSaysNothing() {
        let probe = HostMemory(totalBytes: gb(16), availableBytes: gb(1))
        #expect(HostMemory.budgetAssessment(budgetBytes: 0, probe: probe) == nil)
        #expect(HostMemory.budgetAssessment(budgetBytes: -1, probe: probe) == nil)
    }

    /// On a Mac the probe reads real numbers: present, positive, and the
    /// available figure never exceeds the physical total.
    @Test func probeReadsThisHost() throws {
        #if canImport(Darwin)
        let probe = try #require(HostMemory.probe())
        #expect(probe.totalBytes > 0)
        #expect(probe.availableBytes > 0)
        #expect(probe.availableBytes <= probe.totalBytes)
        #expect(probe.totalBytes == ProcessInfo.processInfo.physicalMemory)
        #else
        #expect(HostMemory.probe() == nil)
        #endif
    }
}
