//
//  SwiftletHandler.swift
//  Swiftlet Chat
//
//  The Swiftlet service: makes sure the local swiftlet-server is running with
//  the chosen model, then speaks Chat Completions to it through macai's
//  ChatGPTHandler. Added in the Swiftlet Chat fork of macai.
//

import Foundation

final class SwiftletHandler: APIService {
    let name: String
    let baseURL: URL
    /// For the Swiftlet service, the "model" is the path of a model folder.
    private let modelPath: String
    private var inner: ChatGPTHandler?

    /// Local generation can take minutes on a long reply; the server sends
    /// heartbeats while it reads the prompt, so only a long silence fails.
    static let session: URLSession = {
        let configuration = URLSessionConfiguration.default
        configuration.timeoutIntervalForRequest = 900
        configuration.timeoutIntervalForResource = 7 * 24 * 60 * 60
        return URLSession(configuration: configuration)
    }()

    init(config: APIServiceConfiguration) {
        self.name = config.name
        self.baseURL = config.apiUrl
        self.modelPath = config.model
    }

    @MainActor
    private func connect() async throws -> ChatGPTHandler {
        let base = try await SwiftletServer.shared.ensureRunning(model: modelPath)
        let config = APIServiceConfig(
            name: "chatgpt",
            apiUrl: base.appendingPathComponent("v1/chat/completions"),
            apiKey: "",
            model: SwiftletServer.shared.servedModelID ?? SwiftletModels.displayName(modelPath)
        )
        let handler = ChatGPTHandler(config: config, session: Self.session)
        handler.extraBodyFields = ["max_tokens": SwiftletServer.maxTokens]
        inner = handler
        return handler
    }

    private static func apiError(_ error: Error) -> APIError {
        if let error = error as? APIError { return error }
        return .serverError(error.localizedDescription)
    }

    func sendMessage(
        _ requestMessages: [[String: String]],
        temperature: Float,
        completion: @escaping (Result<String, APIError>) -> Void
    ) {
        Task { @MainActor in
            do {
                let handler = try await connect()
                handler.sendMessage(requestMessages, temperature: temperature) { result in
                    guard case .success(var text) = result else { return completion(result) }
                    if handler.lastFinishReason == "length" {
                        text += Self.lengthNote
                    }
                    Task { @MainActor in completion(.success(text + Self.versionNote())) }
                }
            }
            catch {
                completion(.failure(Self.apiError(error)))
            }
        }
    }

    func sendMessageStream(_ requestMessages: [[String: String]], temperature: Float) async throws
        -> AsyncThrowingStream<String, Error>
    {
        let handler: ChatGPTHandler
        do {
            handler = try await connect()
        }
        catch {
            throw Self.apiError(error)
        }
        let upstream = try await handler.sendMessageStream(requestMessages, temperature: temperature)
        return AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    for try await part in upstream {
                        continuation.yield(part)
                    }
                    if handler.lastFinishReason == "length" {
                        continuation.yield(Self.lengthNote)
                    }
                    let note = await Self.versionNote()
                    if !note.isEmpty {
                        continuation.yield(note)
                    }
                    continuation.finish()
                }
                catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    private static var lengthNote: String {
        "\n\n_(The reply stopped at the \(SwiftletServer.maxTokens)-token limit. You can raise it in Settings > API Services > Swiftlet.)_"
    }

    @MainActor
    private static func versionNote() -> String {
        SwiftletServer.shared.takeVersionNotice().map { "\n\n_(\($0))_" } ?? ""
    }

    func fetchModels() async throws -> [AIModel] {
        SwiftletModels.discover().map { AIModel(id: $0.path) }
    }

    func cancelCurrentRequest() {
        inner?.cancelCurrentRequest()
    }
}
