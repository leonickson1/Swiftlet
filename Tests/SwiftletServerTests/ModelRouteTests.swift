import Foundation
import Testing
@testable import SwiftletServer

/// Routing is on the path alone, and `GET /v1/models/{id}` answers what the
/// OpenAI SDKs' `models.retrieve(id)` asks. The server serves the id "test".
@Suite struct ModelRouteTests {
    private struct Reply {
        let status: Int
        let json: [String: Any]
        var errorCode: String? { (json["error"] as? [String: Any])?["code"] as? String }
    }

    /// `target` goes on the wire as written, so escapes and queries survive.
    private func send(_ base: URL, _ target: String, method: String = "GET") async throws -> Reply {
        var request = URLRequest(url: try #require(URL(string: base.absoluteString + target)))
        request.httpMethod = method
        request.timeoutInterval = 5
        let (data, response) = try await URLSession.shared.data(for: request)
        return Reply(
            status: try #require(response as? HTTPURLResponse).statusCode,
            json: try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any]))
    }

    private func withServer(
        modelName: String = "test", _ body: (URL) async throws -> Void
    ) async throws {
        let harness = CacheFlushTests()
        let session = harness.makeSession(try CacheFlushTests.ProbeModel())
        try await harness.withServer(session: session, modelName: modelName, body)
    }

    @Test func queryStringDoesNotChangeTheRoute() async throws {
        try await withServer { base in
            for target in ["/v1/models?limit=1", "/v1/models?", "/v1/models?a=/x?b"] {
                let reply = try await send(base, target)
                #expect(reply.status == 200, Comment(rawValue: target))
                #expect(reply.json["object"] as? String == "list", Comment(rawValue: target))
            }
            let flush = try await send(base, "/v1/cache/flush?api-version=1", method: "POST")
            #expect(flush.status == 200)
            // An empty body reaching the chat handler is a 400, not a 404.
            let chat = try await send(base, "/v1/chat/completions?api-version=1", method: "POST")
            #expect(chat.status == 400)
            #expect(chat.errorCode == "malformed_request")
        }
    }

    @Test func servedModelIsRetrievedAsTheListReturnsIt() async throws {
        try await withServer { base in
            let list = try await send(base, "/v1/models")
            let listed = try #require((list.json["data"] as? [[String: String]])?.first)
            for target in ["/v1/models/test", "/v1/models/test?limit=1", "/v1/models/t%65st"] {
                let reply = try await send(base, target)
                #expect(reply.status == 200, Comment(rawValue: target))
                #expect(reply.json as? [String: String] == listed, Comment(rawValue: target))
            }
        }
    }

    /// `--model-name` may hold a slash or a space; SDKs differ on escaping the slash.
    @Test func idWithSlashOrSpaceMatchesEscapedOrNot() async throws {
        try await withServer(modelName: "org/my model") { base in
            for target in ["/v1/models/org/my%20model", "/v1/models/org%2Fmy%20model"] {
                let reply = try await send(base, target)
                #expect(reply.status == 200, Comment(rawValue: target))
                #expect(reply.json["id"] as? String == "org/my model", Comment(rawValue: target))
            }
        }
    }

    @Test func otherIdIsModelNotFound() async throws {
        try await withServer { base in
            for target in ["/v1/models/other", "/v1/models/Test", "/v1/models/test/", "/v1/models/%FF"] {
                let reply = try await send(base, target)
                #expect(reply.status == 404, Comment(rawValue: target))
                #expect(reply.errorCode == "model_not_found", Comment(rawValue: target))
            }
        }
    }

    @Test func emptyIdAndOtherMethodsStayUnknownRoutes() async throws {
        try await withServer { base in
            for (method, target) in [
                ("GET", "/v1/models/"), ("GET", "/v1/models/?limit=1"),
                ("POST", "/v1/models/test"), ("DELETE", "/v1/models/test"),
                ("POST", "/v1/models?limit=1"), ("GET", "/v1/cache/flush?x=1"),
            ] {
                let reply = try await send(base, target, method: method)
                #expect(reply.status == 404, Comment(rawValue: "\(method) \(target)"))
                #expect(reply.errorCode == "not_found", Comment(rawValue: "\(method) \(target)"))
            }
        }
    }
}
