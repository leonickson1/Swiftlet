import Foundation
#if canImport(Darwin)
import Darwin
#endif

/// A numeric probe of the host's memory, beside the event-level pressure
/// monitor: the monitor says "shrink now", this says how much room actually
/// exists. On macOS, total is the machine's physical memory and available is
/// the pages the VM can hand out without swapping — free + inactive, where
/// free already contains the speculative pages — capped at total. Elsewhere
/// the probe reports nothing (the stub returns nil) and callers proceed
/// exactly as before.
///
/// The probe informs; it never decides. An operator's explicit budget always
/// wins over whatever the probe measures.
public struct HostMemory: Sendable, Equatable {
    public let totalBytes: UInt64
    public let availableBytes: UInt64

    public init(totalBytes: UInt64, availableBytes: UInt64) {
        self.totalBytes = totalBytes
        self.availableBytes = availableBytes
    }

    /// Measures the host, or nil where the numbers cannot be read (non-Darwin
    /// builds, or a Mach call refusing). Never throws, never blocks.
    public static func probe() -> HostMemory? {
        #if canImport(Darwin)
        var stats = vm_statistics64_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<vm_statistics64_data_t>.stride / MemoryLayout<integer_t>.stride)
        let kr = withUnsafeMutablePointer(to: &stats) { statsPtr in
            statsPtr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return nil }
        var pageSize: vm_size_t = 0
        guard host_page_size(mach_host_self(), &pageSize) == KERN_SUCCESS else { return nil }
        let total = ProcessInfo.processInfo.physicalMemory
        let pages = availablePages(
            free: UInt64(stats.free_count),
            inactive: UInt64(stats.inactive_count),
            speculative: UInt64(stats.speculative_count))
        let (available, overflow) = pages.multipliedReportingOverflow(by: UInt64(pageSize))
        guard !overflow else { return nil }
        return HostMemory(totalBytes: total, availableBytes: min(total, available))
        #else
        return nil
        #endif
    }

    /// The pages the VM can hand out without swapping. host_statistics64
    /// already folds the speculative pages into free_count (XNU reports
    /// free_count = vm_page_free_count + vm_page_speculative_count), so they
    /// must not be added again: on two 16 GB M1 minis the double count
    /// overstated available memory by 622 MB and 126 MB. The speculative
    /// figure is accepted and ignored so the call site names every number
    /// it read. Pure, so the arithmetic is testable with injected counts.
    static func availablePages(
        free: UInt64, inactive: UInt64, speculative: UInt64
    ) -> UInt64 {
        _ = speculative
        return free + inactive
    }

    /// One warning line when `budgetBytes` exceeds what the host measures as
    /// available, nil otherwise (including when there is no probe). Pure, so
    /// the decision is testable with injected numbers. The budget is never
    /// changed here: the explicit flag wins, the warning names the gap.
    public static func budgetAssessment(budgetBytes: Int, probe: HostMemory?) -> String? {
        guard let probe, budgetBytes > 0,
              UInt64(budgetBytes) > probe.availableBytes else { return nil }
        return String(
            format: "expert cache budget %.2f GB exceeds the host's measured available "
                + "memory (%.2f GB of %.2f GB); the explicit budget wins — expect "
                + "pressure shrinks",
            Double(budgetBytes) / Double(1 << 30),
            Double(probe.availableBytes) / Double(1 << 30),
            Double(probe.totalBytes) / Double(1 << 30))
    }
}
