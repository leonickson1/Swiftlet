import Metal
import Testing
@testable import SwiftletCore

/// Hardware gate for the GPU tests.
///
/// GitHub's hosted macOS runners are virtual machines, so a Metal device may
/// be missing or too limited to compile the runtime's kernels. Tests that need
/// the GPU carry `.enabled(if: MetalSupport.isAvailable, "no usable Metal GPU")`
/// so such a host skips them with a reason instead of failing; on a Mac with a
/// working GPU the check passes and every test runs.
enum MetalSupport {
    /// True when a Metal device exists and the runtime's kernel library
    /// compiles on it. Building a `MetalEngine` exercises the same device,
    /// command queue and shader compile the GPU tests rely on.
    static let isAvailable: Bool = {
        guard let device = MTLCreateSystemDefaultDevice(),
              device.makeCommandQueue() != nil
        else { return false }
        return (try? MetalEngine()) != nil
    }()

    /// True when the GPU has SIMD-group matrices (Apple7 family: M1 and
    /// later). GitHub's virtual Macs expose a Metal GPU without them, so the
    /// engine leaves the gemm_block kernels out and keeps the tile kernels,
    /// as it does on A12 and A13. Tests that check the block kernels
    /// themselves carry `.enabled(if: MetalSupport.hasSimdgroupMatrices, ...)`.
    static let hasSimdgroupMatrices: Bool =
        MTLCreateSystemDefaultDevice()?.supportsFamily(.apple7) ?? false
}
