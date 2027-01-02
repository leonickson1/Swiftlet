import Foundation
import Metal
import Testing
@testable import SwiftletCore

/// The startup fill: free slots are loaded in container file order, the
/// engine's residents are never evicted, filled bytes equal the container's,
/// and filled slots rank below every normally-used slot so real traffic
/// evicts them first.
@Suite struct ExpertCacheStartupFillTests {
    private func makeCache(slots: Int, container: URL) throws -> ExpertCache {
        let device = try #require(MTLCreateSystemDefaultDevice())
        return try ExpertCache(
            containerDir: container, device: device,
            budgetBytes: ExpertCacheTests.budget(slots: slots, container: container))
    }

    private func session(for model: QwenMetalModel, at dir: URL) -> SwiftletSession {
        SwiftletSession(
            testingModel: model, modelDir: dir,
            encodeText: { _ in [] }, decodeTokens: { _ in "" },
            renderMessages: { _ in [] }, cacheBudgetGB: 1)
    }

    @Test(.enabled(if: MetalSupport.isAvailable, "no usable Metal GPU"))
    func statsFollowTrafficFillAndPressure() async throws {
        let out = try ExpertCacheTests.repackedTiny()
        defer { try? FileManager.default.removeItem(at: out) }
        let model = try QwenMetalModel(modelDir: out, cacheBudgetGB: 1)
        let session = session(for: model, at: out)
        let cache = try #require(model.expertCache)

        _ = try cache.buffers(layer: 0, experts: [0, 1])
        _ = try cache.buffers(layer: 0, experts: [1])
        var stats = await session.cacheStats()
        #expect(stats.fillState == .disabled)
        #expect(stats.totalExperts == 64)
        #expect(stats.residentExperts == 2)
        #expect(stats.hits == 1 && stats.misses == 2)
        #expect(stats.hitRate == 1.0 / 3.0)

        session.startStartupCacheFill(batchExperts: 1)
        // Each snapshot queues behind at least one batch until the fill ends.
        for _ in 0...stats.totalExperts {
            stats = await session.cacheStats()
            #expect(stats.residentExperts == 2 + stats.startupFilled)
            if stats.fillState != .running { break }
        }
        #expect(stats.fillState == .done)
        #expect(stats.startupFilled == 62)
        #expect(stats.hits == 1 && stats.misses == 2)

        session.handleMemoryPressure(.warning)
        stats = await session.cacheStats()
        #expect(stats.configuredBudgetGB == 1)
        #expect(stats.budgetGB == SwiftletSession.pressureShrinkGB)
        #expect(stats.residentExperts == 0 && stats.totalExperts == 64)
        #expect(stats.hits == 0 && stats.misses == 0 && stats.hitRate == 0)
        #expect(stats.fillState == .done && stats.startupFilled == 0)

        session.handleMemoryPressure(.normal)
        stats = await session.cacheStats()
        #expect(stats.budgetGB == 1)

        // Force the next cache open to fail. The existing cache stays installed.
        try FileManager.default.removeItem(at: out.appendingPathComponent("packed_experts/layout.json"))
        session.handleMemoryPressure(.warning)
        stats = await session.cacheStats()
        #expect(stats.budgetGB == 1)
    }

    @Test(.enabled(if: MetalSupport.isAvailable, "no usable Metal GPU"))
    func statsExcludeFreeSlotsAfterFailedFill() async throws {
        let out = try ExpertCacheTests.repackedTiny()
        defer { try? FileManager.default.removeItem(at: out) }
        let model = try QwenMetalModel(modelDir: out, cacheBudgetGB: 1)
        let session = session(for: model, at: out)
        let cache = try #require(model.expertCache)
        let file = out.appendingPathComponent("packed_experts/layer_00.bin")
        let handle = try FileHandle(forWritingTo: file)
        try handle.truncate(atOffset: 0)
        try handle.close()

        session.startStartupCacheFill(batchExperts: 4)
        let stats = await session.cacheStats()
        #expect(stats.fillState == .failed)
        #expect(cache.allocatedSlots == 4)
        #expect(stats.residentExperts == 0 && stats.startupFilled == 0)

        // An unreadable prefetch reserves keys until reaped. Neither its
        // pending reads nor the failed batch should count as residents.
        try cache.prefetch(layer: 0, experts: [0, 1])
        #expect(cache.prefetchIssued == 2)
        #expect(cache.residentCount == 0)
        cache.drainPrefetches()
        #expect(cache.residentCount == 0)
    }

    /// A fill over a cache big enough for the whole container loads every
    /// blob, in order, and reports exhaustion as nil.
    @Test func fillsTheWholeContainerWhenItFits() throws {
        let out = try ExpertCacheTests.repackedTiny()
        defer { try? FileManager.default.removeItem(at: out) }
        let cache = try makeCache(slots: 64, container: out)
        let layers = cache.reader.layout.layerCount
        let experts = cache.reader.layout.expertCount

        var cursor: ExpertCache.FillCursor? = ExpertCache.FillCursor()
        var steps = 0
        while let c = cursor {
            cursor = try cache.startupFill(from: c, count: 8)
            steps += 1
            #expect(steps <= layers * experts + 1, "the cursor must advance")
        }
        #expect(cache.startupFilled == min(64, layers * experts))
        for layer in 0..<layers {
            for e in 0..<experts where layer * experts + e < 64 {
                #expect(cache.residentSlot(layer: layer, expert: e) != nil,
                        "(\(layer), \(e)) must be resident after the fill")
            }
        }
    }

    /// The core promise: a full cache ends the fill; nothing resident is
    /// evicted to make room for a fill.
    @Test func neverEvictsAndStopsWhenFull() throws {
        let out = try ExpertCacheTests.repackedTiny()
        defer { try? FileManager.default.removeItem(at: out) }
        let cache = try makeCache(slots: 16, container: out)
        // The engine's own residents, placed before the fill. Deliberately
        // keys the fill cursor would otherwise claim late (layer 3).
        _ = try cache.buffers(layer: 3, experts: [0, 1])
        let engineSlots = [cache.residentSlot(layer: 3, expert: 0),
                           cache.residentSlot(layer: 3, expert: 1)]

        var cursor: ExpertCache.FillCursor? = ExpertCache.FillCursor()
        var steps = 0
        while let c = cursor, steps < 1000 {
            cursor = try cache.startupFill(from: c, count: 4)
            steps += 1
        }
        #expect(cursor == nil, "a full cache must end the fill")
        #expect(cache.startupFilled == 14, "16 slots minus the engine's 2 residents")
        #expect(cache.residentSlot(layer: 3, expert: 0) == engineSlots[0],
                "the engine's resident stayed in its slot")
        #expect(cache.residentSlot(layer: 3, expert: 1) == engineSlots[1])
    }

    /// Filled bytes are the container's bytes: a later request hits (no
    /// re-read) and sees exactly what a cold read returns.
    @Test func filledBytesMatchAColdRead() throws {
        let out = try ExpertCacheTests.repackedTiny()
        defer { try? FileManager.default.removeItem(at: out) }
        let warm = try makeCache(slots: 16, container: out)
        _ = try warm.startupFill(from: ExpertCache.FillCursor(), count: 4)
        let missesBefore = warm.misses
        let warmBuffer = try warm.buffers(layer: 0, experts: [2])[0]
        #expect(warm.misses == missesBefore, "a filled blob must be a hit")

        let cold = try makeCache(slots: 16, container: out)
        let coldBuffer = try cold.buffers(layer: 0, experts: [2])[0]
        let n = warm.stride
        #expect(memcmp(warmBuffer.contents(), coldBuffer.contents(), n) == 0,
                "filled bytes must equal a cold read's")
    }

    /// Filled-but-unused blobs rank below used ones: the next real miss
    /// evicts a startup fill, not the engine's resident.
    @Test func realTrafficEvictsStartupFillsFirst() throws {
        let out = try ExpertCacheTests.repackedTiny()
        defer { try? FileManager.default.removeItem(at: out) }
        let cache = try makeCache(slots: 16, container: out)
        _ = try cache.buffers(layer: 7, experts: [5])   // the engine's resident
        var cursor: ExpertCache.FillCursor? = ExpertCache.FillCursor()
        var steps = 0
        while let c = cursor, steps < 1000 {
            cursor = try cache.startupFill(from: c, count: 8)
            steps += 1
        }
        // Cache now full: 1 engine resident + 15 fills. A fresh miss must
        // displace a fill and leave the engine's pick resident.
        _ = try cache.buffers(layer: 6, experts: [6])
        #expect(cache.residentSlot(layer: 7, expert: 5) != nil,
                "the engine's resident survived the displacement")
        #expect(cache.residentSlot(layer: 6, expert: 6) != nil)
    }

    /// An exhausted container (cursor past the last layer) reports nil
    /// without touching anything.
    @Test func exhaustedCursorIsANoop() throws {
        let out = try ExpertCacheTests.repackedTiny()
        defer { try? FileManager.default.removeItem(at: out) }
        let cache = try makeCache(slots: 16, container: out)
        let layers = cache.reader.layout.layerCount
        let done = try cache.startupFill(
            from: ExpertCache.FillCursor(layer: layers, expert: 0), count: 8)
        #expect(done == nil)
        #expect(cache.startupFilled == 0)
    }
}
