import Testing
import SwiftletCore
@testable import SwiftletServer

@Suite struct ServerShutdownTests {
    @Test func beginCancelsEveryConnectionAndRefusesNewWork() {
        let shutdown = ServerShutdown()
        let owners = [ConnectionGenerationOwner(shutdown: shutdown), ConnectionGenerationOwner(shutdown: shutdown)]
        let generations = [GenerationCancellation(), GenerationCancellation()]
        for (owner, generation) in zip(owners, generations) {
            #expect(owner.register(id: "a", cancellation: generation))
        }

        #expect(shutdown.begin())
        #expect(!shutdown.begin())

        #expect(generations.allSatisfy { $0.isCancelled })
        #expect(!owners[0].register(id: "late", cancellation: GenerationCancellation()))
    }

    @Test func drainWaitsForEveryResponse() async {
        let shutdown = ServerShutdown()
        #expect(await shutdown.drain(seconds: 0))

        let owner = ConnectionGenerationOwner(shutdown: shutdown)
        for id in ["sent", "failed", "disconnected"] {
            owner.register(id: id, cancellation: GenerationCancellation())
        }
        #expect(shutdown.begin())
        owner.finish(id: "sent")
        owner.failWrite(id: "failed")
        #expect(await !shutdown.drain(seconds: 0.05))
        owner.cancelAll()
        #expect(await shutdown.drain(seconds: 0))
    }
}
