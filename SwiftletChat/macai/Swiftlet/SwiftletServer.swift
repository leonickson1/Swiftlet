//
//  SwiftletServer.swift
//  Swiftlet Chat
//
//  Starts, watches and stops the local swiftlet-server that the Swiftlet
//  service talks to. Added in the Swiftlet Chat fork of macai.
//

import AppKit
import Darwin
import Foundation

enum SwiftletServerError: LocalizedError, Equatable {
    case notInstalled
    case noModel
    case modelMissing(String)
    case exited(code: Int32, detail: String)
    case timedOut
    case stopped

    var errorDescription: String? {
        switch self {
        case .notInstalled:
            return "swiftlet-server was not found. Install it with: brew install leonickson1/tap/swiftlet"
        case .noModel:
            return "No model is selected. Download one into ~/models (see the Swiftlet README), then pick it in Settings > API Services > Swiftlet."
        case .modelMissing(let path):
            return "The model folder \(path) does not exist. Pick a model in Settings > API Services > Swiftlet."
        case .exited(let code, let detail):
            let reason: String
            switch code {
            case 2: reason = "swiftlet-server rejected its options."
            case 3: reason = "The model folder could not be opened."
            case 4: reason = "This model's configuration is not supported by this swiftlet-server version."
            case 5: reason = "The model did not fit the expert cache. Try another cache size in Settings."
            case 6: reason = "The Metal GPU backend failed to start."
            default: reason = "swiftlet-server stopped (exit code \(code))."
            }
            return detail.isEmpty ? reason : "\(reason) \(detail)"
        case .timedOut:
            return "swiftlet-server did not finish loading the model within 10 minutes."
        case .stopped:
            return "swiftlet-server was stopped before the model finished loading."
        }
    }
}

/// Compares an installed swiftlet-server's `--version` with the app's, running
/// each binary once per modification date.
actor SwiftletVersionCheck {
    enum Status: Equatable {
        case current
        case older(String)
        case unknown
    }

    private let appVersion: String
    private let timeout: TimeInterval
    private var cache: [String: (modified: Date?, status: Status)] = [:]

    init(appVersion: String, timeout: TimeInterval = 5) {
        self.appVersion = appVersion
        self.timeout = timeout
    }

    /// `isNew` is false when the answer came from the cache.
    func check(_ binary: URL) async -> (status: Status, isNew: Bool) {
        // Homebrew's path is a link; `brew upgrade` changes what it points to.
        let path = binary.resolvingSymlinksInPath().path
        let modified = (try? FileManager.default.attributesOfItem(atPath: path))?[.modificationDate] as? Date
        if let cached = cache[path], cached.modified == modified {
            return (cached.status, false)
        }
        let status: Status
        if let version = Self.parse(await Self.versionOutput(path, timeout: timeout)) {
            let older = version.compare(appVersion, options: .numeric) == .orderedAscending
            status = older ? .older(version) : .current
        }
        else {
            status = .unknown
        }
        // A cancelled start kills the run early, which says nothing about the binary.
        if !Task.isCancelled {
            cache[path] = (modified, status)
        }
        return (status, true)
    }

    /// The number in `swiftlet-server 0.2.0`.
    static func parse(_ output: String) -> String? {
        let words = output.split(whereSeparator: \.isWhitespace)
        guard words.count >= 2, words[0] == "swiftlet-server",
              words[1].range(of: #"^[0-9]+(\.[0-9]+)*$"#, options: .regularExpression) != nil
        else { return nil }
        return String(words[1])
    }

    /// What `--version` prints, or "" if it fails or outlasts the timeout.
    private static func versionOutput(_ path: String, timeout: TimeInterval) async -> String {
        let process = Process()
        let pipe = Pipe()
        process.executableURL = URL(fileURLWithPath: path)
        process.arguments = ["--version"]
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = pipe
        process.standardError = FileHandle.nullDevice
        guard (try? process.run()) != nil else { return "" }
        let deadline = Date().addingTimeInterval(timeout)
        while process.isRunning && Date() < deadline && !Task.isCancelled {
            try? await Task.sleep(nanoseconds: 20_000_000)
        }
        guard !process.isRunning else {
            kill(process.processIdentifier, SIGKILL)
            return ""
        }
        guard process.terminationStatus == 0 else { return "" }
        // Never wait for end of file: a child of the binary may hold the pipe open.
        let fd = pipe.fileHandleForReading.fileDescriptor
        _ = fcntl(fd, F_SETFL, O_NONBLOCK)
        var buffer = [UInt8](repeating: 0, count: 256)
        let count = read(fd, &buffer, buffer.count)
        return String(decoding: buffer.prefix(max(0, count)), as: UTF8.self)
    }
}

@MainActor
final class SwiftletServer: ObservableObject {
    static let shared = SwiftletServer()

    enum State: Equatable {
        case stopped
        case starting(model: String)
        case ready(model: String, port: Int, modelID: String)
        case failed(String)
    }

    @Published private(set) var state: State = .stopped
    @Published private(set) var recentOutput: [String] = []

    nonisolated static let cacheGBKey = "swiftletCacheGB"
    nonisolated static let serverPathKey = "swiftletServerPath"
    nonisolated static let maxTokensKey = "swiftletMaxTokens"
    nonisolated static let defaultCacheGB = 2.0
    nonisolated static let defaultMaxTokens = 4096

    nonisolated static var cacheGB: Double {
        let value = UserDefaults.standard.double(forKey: cacheGBKey)
        return value > 0 ? value : defaultCacheGB
    }

    nonisolated static var maxTokens: Int {
        let value = UserDefaults.standard.integer(forKey: maxTokensKey)
        return value > 0 ? value : defaultMaxTokens
    }

    nonisolated static var logURL: URL {
        SwiftletPersistentContainer.defaultDirectoryURL().appendingPathComponent("swiftlet-server.log")
    }

    private static var pidURL: URL {
        SwiftletPersistentContainer.defaultDirectoryURL().appendingPathComponent("swiftlet-server.pid")
    }

    private var process: Process?
    private var cacheGBInUse: Double?
    private var startTask: Task<URL, Error>?
    private var startingModel: String?
    private var partialLine = ""
    private let versionCheck = SwiftletVersionCheck(appVersion: SwiftletServer.appVersion)
    private var unsaidVersionNotice: String?

    nonisolated static var appVersion: String {
        Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "0"
    }

    private init() {
        Self.stopLeftoverServer()
        NotificationCenter.default.addObserver(
            forName: NSApplication.willTerminateNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.stop(waitForExit: true)
            }
        }
    }

    // MARK: - Public

    /// Returns the server's base URL once it answers, starting or restarting
    /// it when the model or cache size changed.
    func ensureRunning(model: String) async throws -> URL {
        if case .ready(let current, let port, _) = state,
           current == model,
           cacheGBInUse == Self.cacheGB,
           process?.isRunning == true
        {
            return Self.baseURL(port: port)
        }
        if let startTask, startingModel == model {
            return try await startTask.value
        }

        stop()
        let task = Task { @MainActor in try await self.start(model: model) }
        startTask = task
        startingModel = model
        defer {
            if startingModel == model {
                startTask = nil
                startingModel = nil
            }
        }
        return try await task.value
    }

    /// The note about an old or unreadable server version, once per binary.
    func takeVersionNotice() -> String? {
        defer { unsaidVersionNotice = nil }
        return unsaidVersionNotice
    }

    var servedModelID: String? {
        if case .ready(_, _, let id) = state { return id }
        return nil
    }

    func stop(waitForExit: Bool = false) {
        startTask?.cancel()
        startTask = nil
        startingModel = nil
        cacheGBInUse = nil
        try? FileManager.default.removeItem(at: Self.pidURL)
        guard let process else {
            if case .failed = state { return }
            state = .stopped
            return
        }
        self.process = nil
        state = .stopped
        guard process.isRunning else { return }
        process.terminate()
        let pid = process.processIdentifier
        if waitForExit {
            let deadline = Date().addingTimeInterval(3)
            while process.isRunning && Date() < deadline {
                usleep(50_000)
            }
            if process.isRunning { kill(pid, SIGKILL) }
        }
        else {
            DispatchQueue.global().asyncAfter(deadline: .now() + 5) {
                if process.isRunning { kill(pid, SIGKILL) }
            }
        }
    }

    /// The first swiftlet-server found: the path set in Settings, then Homebrew's.
    nonisolated static func locateServer() -> URL? {
        locateTool("swiftlet-server")
    }

    nonisolated static func locateTool(_ name: String) -> URL? {
        var candidates: [String] = []
        if let custom = UserDefaults.standard.string(forKey: serverPathKey), !custom.isEmpty {
            let path = (custom as NSString).expandingTildeInPath
            candidates.append(name == "swiftlet-server" ? path :
                URL(fileURLWithPath: path).deletingLastPathComponent().appendingPathComponent(name).path)
        }
        candidates += [
            "/opt/homebrew/bin/\(name)",
            "/usr/local/bin/\(name)",
            ("~/.local/bin/\(name)" as NSString).expandingTildeInPath,
        ]
        return candidates
            .first { FileManager.default.isExecutableFile(atPath: $0) }
            .map { URL(fileURLWithPath: $0) }
    }

    // MARK: - Starting

    private func start(model: String) async throws -> URL {
        guard let binary = Self.locateServer() else {
            return try fail(.notInstalled)
        }
        guard !model.isEmpty else {
            return try fail(.noModel)
        }
        guard FileManager.default.fileExists(atPath: model) else {
            return try fail(.modelMissing(model))
        }

        // A stop can arrive before this task first runs; leave the state to it.
        guard !Task.isCancelled else { throw SwiftletServerError.stopped }
        state = .starting(model: model)
        let version = await versionCheck.check(binary)
        // Stopped, or switched to another model, while the version was read.
        guard !Task.isCancelled else { throw SwiftletServerError.stopped }
        let upgrade = "brew upgrade leonickson1/tap/swiftlet"
        var outdated = ""
        switch version.status {
        case .current:
            unsaidVersionNotice = nil
        case .older(let installed):
            outdated = "swiftlet-server \(installed) is older than Swiftlet Chat \(Self.appVersion). "
                + "Update it with: \(upgrade)"
            if version.isNew { unsaidVersionNotice = outdated }
        case .unknown:
            if version.isNew {
                unsaidVersionNotice =
                    "Could not read the swiftlet-server version. If it is out of date, run: \(upgrade)"
            }
        }

        let port = try Self.freePort()
        let cacheGB = Self.cacheGB
        let process = Process()
        process.executableURL = binary
        process.arguments = ["--model", model, "--port", String(port), "--cache-gb", Self.format(cacheGB)]
        process.currentDirectoryURL = FileManager.default.homeDirectoryForCurrentUser

        FileManager.default.createFile(atPath: Self.logURL.path, contents: nil)
        let log = try? FileHandle(forWritingTo: Self.logURL)
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        pipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty else {
                handle.readabilityHandler = nil
                try? log?.close()
                return
            }
            try? log?.write(contentsOf: data)
            let text = String(decoding: data, as: UTF8.self)
            Task { @MainActor in self?.appendOutput(text) }
        }
        process.terminationHandler = { [weak self] finished in
            Task { @MainActor in self?.processExited(finished) }
        }

        recentOutput = ["$ \(binary.path) \(process.arguments!.joined(separator: " "))"]
        partialLine = ""
        try process.run()
        self.process = process
        cacheGBInUse = cacheGB
        try? String(process.processIdentifier).write(to: Self.pidURL, atomically: true, encoding: .utf8)

        let base = Self.baseURL(port: port)
        let deadline = Date().addingTimeInterval(600)
        while Date() < deadline {
            guard self.process === process else { throw SwiftletServerError.stopped }
            if !process.isRunning {
                // Let the last stderr line arrive before reading it.
                try? await Task.sleep(nanoseconds: 300_000_000)
                self.process = nil
                cacheGBInUse = nil
                try? FileManager.default.removeItem(at: Self.pidURL)
                let detail = [lastMeaningfulLine(), outdated].filter { !$0.isEmpty }.joined(separator: " ")
                return try fail(.exited(code: process.terminationStatus, detail: detail))
            }
            if let modelID = await Self.servedModel(base: base) {
                guard self.process === process else { throw SwiftletServerError.stopped }
                state = .ready(model: model, port: port, modelID: modelID)
                return base
            }
            try await Task.sleep(nanoseconds: 300_000_000)
        }
        stop()
        return try fail(.timedOut)
    }

    private func fail(_ error: SwiftletServerError) throws -> URL {
        state = .failed(error.errorDescription ?? "swiftlet-server failed")
        throw error
    }

    private func processExited(_ finished: Process) {
        // While starting, the startup loop reports the exit with its reason.
        guard finished === process, case .ready = state else { return }
        process = nil
        cacheGBInUse = nil
        try? FileManager.default.removeItem(at: Self.pidURL)
        let error = SwiftletServerError.exited(code: finished.terminationStatus, detail: lastMeaningfulLine())
        state = .failed(error.errorDescription ?? "swiftlet-server stopped")
    }

    private func appendOutput(_ text: String) {
        let combined = partialLine + text
        var lines = combined.components(separatedBy: "\n")
        partialLine = lines.removeLast()
        recentOutput.append(contentsOf: lines.filter { !$0.isEmpty })
        if recentOutput.count > 200 {
            recentOutput.removeFirst(recentOutput.count - 200)
        }
    }

    private func lastMeaningfulLine() -> String {
        let lines = recentOutput + (partialLine.isEmpty ? [] : [partialLine])
        guard let line = lines.last(where: { !$0.hasPrefix("$ ") && !$0.trimmingCharacters(in: .whitespaces).isEmpty })
        else { return "" }
        var trimmed = line.trimmingCharacters(in: .whitespaces)
        for prefix in ["swiftlet-server: ", "Swift/ErrorType.swift"] where trimmed.hasPrefix(prefix) {
            trimmed = String(trimmed.dropFirst(prefix.count))
        }
        return trimmed
    }

    // MARK: - Helpers

    static func baseURL(port: Int) -> URL {
        URL(string: "http://127.0.0.1:\(port)")!
    }

    private static func format(_ gb: Double) -> String {
        String(format: "%g", gb)
    }

    /// The model name the server reports, or nil while it is still loading.
    private static func servedModel(base: URL) async -> String? {
        var request = URLRequest(url: base.appendingPathComponent("v1/models"))
        request.timeoutInterval = 2
        guard let (data, response) = try? await URLSession.shared.data(for: request),
              (response as? HTTPURLResponse)?.statusCode == 200,
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let first = (json["data"] as? [[String: Any]])?.first,
              let id = first["id"] as? String
        else { return nil }
        return id
    }

    /// A free TCP port on 127.0.0.1, found by binding port 0.
    private static func freePort() throws -> Int {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { throw SwiftletServerError.exited(code: -1, detail: "could not open a socket") }
        defer { close(fd) }
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = 0
        addr.sin_addr.s_addr = inet_addr("127.0.0.1")
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        let bound = withUnsafeMutablePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { ptr -> Bool in
                bind(fd, ptr, len) == 0 && getsockname(fd, ptr, &len) == 0
            }
        }
        guard bound else { throw SwiftletServerError.exited(code: -1, detail: "could not find a free port") }
        return Int(UInt16(bigEndian: addr.sin_port))
    }

    /// Stops a server this app started before it last quit without cleaning
    /// up (a crash or a forced quit), so it does not keep the model in memory.
    private static func stopLeftoverServer() {
        guard let text = try? String(contentsOf: pidURL, encoding: .utf8),
              let pid = pid_t(text.trimmingCharacters(in: .whitespacesAndNewlines)), pid > 0
        else { return }
        try? FileManager.default.removeItem(at: pidURL)
        var buffer = [CChar](repeating: 0, count: 4096)
        guard proc_pidpath(pid, &buffer, UInt32(buffer.count)) > 0,
              String(cString: buffer).hasSuffix("swiftlet-server")
        else { return }
        kill(pid, SIGTERM)
    }
}
