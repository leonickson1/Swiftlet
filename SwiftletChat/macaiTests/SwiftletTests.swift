//
//  SwiftletTests.swift
//  Swiftlet Chat
//
//  Tests for the Swiftlet service. The live tests run only when
//  SWIFTLET_TEST_MODEL names a model folder (pass it to xcodebuild as
//  TEST_RUNNER_SWIFTLET_TEST_MODEL); SWIFTLET_TEST_SERVER may name the
//  swiftlet-server binary.
//

import CoreData
import XCTest
@testable import macai

final class SwiftletTests: XCTestCase {
    private var savedDefaults: [String: Any?] = [:]
    private let keys = [
        SwiftletServer.serverPathKey, SwiftletServer.maxTokensKey,
        SwiftletServer.cacheGBKey, SwiftletModels.extraFoldersKey,
    ]

    override func setUp() {
        super.setUp()
        for key in keys { savedDefaults[key] = UserDefaults.standard.object(forKey: key) }
        if let server = ProcessInfo.processInfo.environment["SWIFTLET_TEST_SERVER"] {
            UserDefaults.standard.set(server, forKey: SwiftletServer.serverPathKey)
        }
    }

    override func tearDown() {
        for (key, value) in savedDefaults {
            if let value { UserDefaults.standard.set(value, forKey: key) }
            else { UserDefaults.standard.removeObject(forKey: key) }
        }
        super.tearDown()
    }

    // MARK: - Without a server

    func testLocalChatNameKeepsShortMessages() {
        XCTAssertEqual(MessageManager.localChatName(from: "What is the capital of Australia?"),
                       "What is the capital of Australia?")
    }

    func testLocalChatNameCutsAtAWordAndDropsAttachments() {
        let name = MessageManager.localChatName(
            from: "Explain   how a mixture-of-experts model\nstreams its experts from the SSD <image-uuid>\(UUID().uuidString)</image-uuid>"
        )
        XCTAssertEqual(name, "Explain how a mixture-of-experts model…")
        XCTAssertEqual(MessageManager.localChatName(from: "   "), "New Chat")
    }

    func testDiscoverFindsModelFoldersAndSkipsOthers() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("swiftlet-models-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        for name in ["b-model.qpack", "a-model.qpack", "not-a-model"] {
            try FileManager.default.createDirectory(at: root.appendingPathComponent(name), withIntermediateDirectories: true)
        }
        for name in ["a-model.qpack", "b-model.qpack"] {
            for file in ["manifest.json", "config.json"] {
                try Data("{}".utf8).write(to: root.appendingPathComponent(name).appendingPathComponent(file))
            }
        }
        UserDefaults.standard.set([root.path], forKey: SwiftletModels.extraFoldersKey)

        let found = SwiftletModels.discover().filter { $0.path.hasPrefix(root.standardizedFileURL.path) }
        XCTAssertEqual(found.map(\.lastPathComponent), ["a-model.qpack", "b-model.qpack"])
        XCTAssertEqual(SwiftletModels.displayName(found[0].path), "a-model")
    }

    func testFactoryMakesSwiftletAndGenericHandlers() {
        let swiftlet = APIServiceFactory.createAPIService(config: APIServiceConfig(
            name: "swiftlet", apiUrl: URL(string: "http://127.0.0.1/v1/chat/completions")!, apiKey: "", model: "/m"))
        XCTAssertTrue(swiftlet is SwiftletHandler)
        let generic = APIServiceFactory.createAPIService(config: APIServiceConfig(
            name: "chatgpt", apiUrl: URL(string: "http://localhost:11434/v1/chat/completions")!, apiKey: "", model: "m"))
        XCTAssertTrue(generic is ChatGPTHandler)
    }

    @MainActor
    func testMissingModelIsAClearError() async throws {
        try XCTSkipIf(SwiftletServer.locateServer() == nil, "swiftlet-server not installed")
        do {
            _ = try await SwiftletServer.shared.ensureRunning(model: "/nonexistent/model.qpack")
            XCTFail("expected an error")
        }
        catch let error as SwiftletServerError {
            XCTAssertEqual(error, .modelMissing("/nonexistent/model.qpack"))
        }
        do {
            _ = try await SwiftletServer.shared.ensureRunning(model: "")
            XCTFail("expected an error")
        }
        catch let error as SwiftletServerError {
            XCTAssertEqual(error, .noModel)
        }
    }

    // MARK: - Server version

    /// An executable shell script standing in for swiftlet-server.
    private func fakeServer(_ body: String) throws -> URL {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("fake-server-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: folder) }
        let binary = folder.appendingPathComponent("swiftlet-server")
        try "#!/bin/sh\n\(body)\n".write(to: binary, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: binary.path)
        return binary
    }

    @MainActor
    func testFailedStartOfAnOlderServerSaysHowToUpgrade() async throws {
        let binary = try fakeServer("""
        [ "$1" = --version ] && { echo "swiftlet-server 0.0.1"; exit 0; }
        echo "swiftlet-server: unknown flag" >&2
        exit 2
        """)
        UserDefaults.standard.set(binary.path, forKey: SwiftletServer.serverPathKey)
        defer { SwiftletServer.shared.stop(waitForExit: true) }
        do {
            _ = try await SwiftletServer.shared.ensureRunning(model: binary.deletingLastPathComponent().path)
            XCTFail("expected an error")
        }
        catch {
            XCTAssertTrue(error.localizedDescription.contains("brew upgrade leonickson1/tap/swiftlet"),
                          error.localizedDescription)
        }
    }

    func testVersionsCompareAsNumbers() async throws {
        let binary = try fakeServer(#"echo "swiftlet-server 0.9.0""#)
        let older = await SwiftletVersionCheck(appVersion: "0.10.0").check(binary)
        XCTAssertEqual(older.status, .older("0.9.0"))
        for app in ["0.9.0", "0.8.5"] {
            let result = await SwiftletVersionCheck(appVersion: app).check(binary)
            XCTAssertEqual(result.status, .current, app)
        }
    }

    func testUnreadableVersionsAreUnknown() async throws {
        let check = SwiftletVersionCheck(appVersion: "0.2.0", timeout: 0.5)
        for body in [
            "exit 2", "echo 'swiftlet-server 0.1.0'; exit 1", "true", "echo hello", "echo swiftlet-server",
            "echo 'swiftlet-server banana'", "echo 'other 0.1.0'", "exec sleep 30", "exec yes",
        ] {
            let started = Date()
            let result = await check.check(try fakeServer(body))
            XCTAssertEqual(result.status, .unknown, body)
            XCTAssertLessThan(Date().timeIntervalSince(started), 10, body)
        }
        let missing = await check.check(URL(fileURLWithPath: "/nonexistent/swiftlet-server"))
        XCTAssertEqual(missing.status, .unknown)
    }

    func testAChildHoldingThePipeDoesNotBlockTheCheck() async throws {
        let started = Date()
        let result = await SwiftletVersionCheck(appVersion: "0.2.0")
            .check(try fakeServer("sleep 20 &\necho 'swiftlet-server 0.2.0'"))
        XCTAssertEqual(result.status, .current)
        XCTAssertLessThan(Date().timeIntervalSince(started), 10)
    }

    func testVersionIsReadAgainOnlyWhenTheLinkedFileChanges() async throws {
        let binary = try fakeServer(#"echo run >> "$0.runs"; echo "swiftlet-server 0.1.0""#)
        let link = binary.deletingLastPathComponent().appendingPathComponent("linked")
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: binary)
        let check = SwiftletVersionCheck(appVersion: "0.2.0")

        let first = await check.check(link)
        let second = await check.check(link)
        XCTAssertTrue(first.isNew)
        XCTAssertFalse(second.isNew)
        XCTAssertEqual(second.status, .older("0.1.0"))

        try FileManager.default.setAttributes(
            [.modificationDate: Date().addingTimeInterval(60)], ofItemAtPath: binary.path)
        let third = await check.check(link)
        XCTAssertTrue(third.isNew)
        let runs = try String(contentsOf: binary.appendingPathExtension("runs"), encoding: .utf8)
        XCTAssertEqual(runs, "run\nrun\n")
    }

    @MainActor
    func testStopDuringTheVersionCheckLaunchesNothing() async throws {
        let binary = try fakeServer(#"[ "$1" = --version ] && exec sleep 2; echo run > "$0.launched""#)
        UserDefaults.standard.set(binary.path, forKey: SwiftletServer.serverPathKey)
        defer { SwiftletServer.shared.stop(waitForExit: true) }
        // Before the start task runs, and while --version is running.
        for delay: UInt64 in [0, 500_000_000] {
            let start = Task {
                try await SwiftletServer.shared.ensureRunning(model: binary.deletingLastPathComponent().path)
            }
            await Task.yield()
            try await Task.sleep(nanoseconds: delay)
            SwiftletServer.shared.stop()
            let result = await start.result
            XCTAssertThrowsError(try result.get()) {
                XCTAssertEqual($0 as? SwiftletServerError, .stopped)
            }
            // An earlier .failed state survives stop(); .starting would be stuck.
            if case .starting = SwiftletServer.shared.state { XCTFail("still starting") }
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: binary.path + ".launched"))
    }

    // MARK: - Live, against a real model

    private func liveModel() throws -> String {
        guard let model = ProcessInfo.processInfo.environment["SWIFTLET_TEST_MODEL"] else {
            throw XCTSkip("set SWIFTLET_TEST_MODEL to run the live tests")
        }
        return model
    }

    private func collect(_ stream: AsyncThrowingStream<String, Error>) async throws -> String {
        var text = ""
        for try await part in stream { text += part }
        return text
    }

    @MainActor
    func testLiveStreamingChatAndServerLifecycle() async throws {
        let model = try liveModel()
        UserDefaults.standard.set(2.0, forKey: SwiftletServer.cacheGBKey)
        UserDefaults.standard.removeObject(forKey: SwiftletServer.maxTokensKey)
        let handler = SwiftletHandler(config: APIServiceConfig(
            name: "swiftlet", apiUrl: URL(string: "http://127.0.0.1/v1/chat/completions")!, apiKey: "", model: model))

        let first = try await collect(handler.sendMessageStream([
            ["role": "system", "content": AppConstants.PersonaPresets.defaultAssistant.message],
            ["role": "user", "content": "What is the capital of Australia? Answer in one sentence."],
        ], temperature: 0.7))
        XCTAssertTrue(first.contains("Canberra"), first)
        guard case .ready(let servedModel, let port, let modelID) = SwiftletServer.shared.state else {
            return XCTFail("server not ready: \(SwiftletServer.shared.state)")
        }
        XCTAssertEqual(servedModel, model)
        XCTAssertFalse(modelID.isEmpty)

        // A second message reuses the running server (same port).
        let second = try await collect(handler.sendMessageStream([
            ["role": "system", "content": AppConstants.PersonaPresets.defaultAssistant.message],
            ["role": "user", "content": "What is the capital of Australia? Answer in one sentence."],
            ["role": "assistant", "content": first],
            ["role": "user", "content": "Answer in one word: is it in the north or the south of the country?"],
        ], temperature: 0.7))
        XCTAssertFalse(second.isEmpty)
        if case .ready(_, let samePort, _) = SwiftletServer.shared.state {
            XCTAssertEqual(samePort, port)
        }

        // The non-streaming path works too.
        let plain: Result<String, APIError> = await withCheckedContinuation { continuation in
            handler.sendMessage([["role": "user", "content": "Say OK."]], temperature: 0.7) {
                continuation.resume(returning: $0)
            }
        }
        XCTAssertNoThrow(try plain.get())

        // A reply cut by the limit says so.
        UserDefaults.standard.set(8, forKey: SwiftletServer.maxTokensKey)
        let cut = try await collect(handler.sendMessageStream([
            ["role": "user", "content": "Count from 1 to 50, one number per line."],
        ], temperature: 0.7))
        XCTAssertTrue(cut.contains("8-token limit"), cut)

        // Stopping ends the process and frees the port.
        SwiftletServer.shared.stop(waitForExit: true)
        XCTAssertEqual(SwiftletServer.shared.state, .stopped)
        var request = URLRequest(url: SwiftletServer.baseURL(port: port).appendingPathComponent("v1/models"))
        request.timeoutInterval = 2
        let stillUp = (try? await URLSession.shared.data(for: request)) != nil
        XCTAssertFalse(stillUp)
    }

    /// The path the chat window takes: a fresh database gets a default
    /// Swiftlet service, the user's message is saved, MessageManager streams
    /// the reply into the chat, and the chat is named from its first message.
    @MainActor
    func testLiveChatThroughMessageManager() async throws {
        let model = try liveModel()
        UserDefaults.standard.set(2.0, forKey: SwiftletServer.cacheGBKey)
        UserDefaults.standard.removeObject(forKey: SwiftletServer.maxTokensKey)
        let context = PersistenceController(inMemory: true).container.viewContext

        let services = try context.fetch(NSFetchRequest<APIServiceEntity>(entityName: "APIServiceEntity"))
        XCTAssertEqual(services.count, 1)
        let service = try XCTUnwrap(services.first)
        XCTAssertEqual(service.type, "swiftlet")
        XCTAssertTrue(service.isDefault)
        XCTAssertEqual(service.contextSize, 1000)
        // Default assistants are added once per Mac (a UserDefaults flag), so
        // a second database may have none; when they exist, the service uses one.
        let personas = try context.fetch(NSFetchRequest<PersonaEntity>(entityName: "PersonaEntity"))
        if !personas.isEmpty {
            XCTAssertEqual(service.defaultPersona?.name, "Default Assistant")
        }
        service.model = model

        let chat = ChatEntity(context: context)
        chat.id = UUID()
        chat.createdDate = Date()
        chat.updatedDate = Date()
        chat.name = ""
        chat.apiService = service
        chat.gptModel = model
        chat.systemMessage = AppConstants.PersonaPresets.defaultAssistant.message

        func say(_ text: String) {
            let message = MessageEntity(context: context)
            let sequence = chat.nextSequence()
            message.id = sequence
            message.sequence = sequence
            message.body = text
            message.timestamp = Date()
            message.own = true
            message.chat = chat
            chat.addToMessages(message)
        }

        let manager = MessageManager(
            apiService: APIServiceFactory.createAPIService(config: APIServiceConfig(
                name: "swiftlet", apiUrl: service.url!, apiKey: "", model: chat.gptModel)),
            viewContext: context
        )
        func send(_ text: String) async throws {
            say(text)
            let result: Result<Void, Error> = await withCheckedContinuation { continuation in
                manager.sendMessageStream(text, in: chat, contextSize: Int(service.contextSize)) {
                    continuation.resume(returning: $0)
                }
            }
            try result.get()
        }

        try await send("What is the capital of Australia? Answer in one sentence.")
        let first = try XCTUnwrap(chat.lastMessage)
        XCTAssertFalse(first.own)
        XCTAssertTrue(first.body.contains("Canberra"), first.body)

        manager.generateChatNameIfNeeded(chat: chat)
        XCTAssertEqual(chat.name, "What is the capital of Australia?…")

        try await send("Roughly how many people live there?")
        XCTAssertEqual(chat.messagesArray.count, 4)
        XCTAssertFalse(chat.lastMessage!.own)
        XCTAssertFalse(chat.lastMessage!.body.isEmpty)

        SwiftletServer.shared.stop(waitForExit: true)
    }

    @MainActor
    func testLiveTooSmallCacheExplainsTheFailure() async throws {
        let model = try liveModel()
        UserDefaults.standard.set(0.01, forKey: SwiftletServer.cacheGBKey)
        defer { SwiftletServer.shared.stop(waitForExit: true) }
        do {
            _ = try await SwiftletServer.shared.ensureRunning(model: model)
            XCTFail("a 0.01 GB cache should not fit")
        }
        catch let error as SwiftletServerError {
            guard case .exited(let code, _) = error else { return XCTFail("\(error)") }
            XCTAssertEqual(code, 5)
            XCTAssertTrue(error.localizedDescription.contains("expert cache"), error.localizedDescription)
        }
    }
}
