import Foundation
import SwiftletCore

/// Every generation the server still owes a response, across all connections,
/// so a shutdown can cut them short and wait until their responses are sent.
final class ServerShutdown: @unchecked Sendable {
    private let lock = NSLock()
    private var begun = false
    private var active: [ObjectIdentifier: GenerationCancellation] = [:]
    private let unfinished = DispatchGroup()

    /// Counts a generation in, or returns false once a shutdown has begun.
    func admit(_ generation: GenerationCancellation) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard !begun else { return false }
        active[ObjectIdentifier(generation)] = generation
        unfinished.enter()
        return true
    }

    /// The generation's response is sent, or its client is gone.
    func finish(_ generation: GenerationCancellation) {
        lock.lock()
        defer { lock.unlock() }
        if active.removeValue(forKey: ObjectIdentifier(generation)) != nil { unfinished.leave() }
    }

    /// Refuses new generations and cancels the ones in flight. Returns false
    /// if a shutdown had already begun.
    func begin() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard !begun else { return false }
        begun = true
        for generation in active.values { generation.cancel() }
        return true
    }

    /// Waits for the last response. Returns false if the time ran out first.
    func drain(seconds: Double) async -> Bool {
        await withCheckedContinuation { continuation in
            DispatchQueue.global().async {
                continuation.resume(returning: self.unfinished.wait(timeout: .now() + seconds) == .success)
            }
        }
    }
}
