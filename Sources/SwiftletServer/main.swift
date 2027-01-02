import Foundation
import NIOCore
import NIOHTTP1
import NIOPosix
import SwiftletCore

// Loopback OpenAI-compatible Chat Completions server (modeled on
// TurboFieldfare's). One warm model, requests serialized. No auth/TLS: keep it
// on 127.0.0.1.
//
//   swiftlet-server --model <dir> [--model-name <id>] [--port 8080] [--cache-gb 2] [--no-startup-fill]

/// Message content per the OpenAI Chat Completions spec: a plain string, an
/// array of parts ([{type:"text",text:"..."}]), or null on tool-call turns.
/// Text parts are joined; null decodes as "". A part of any other type
/// (`image_url`, `input_audio`, ...) is refused by name rather than dropped:
/// this server has no image or audio path, and answering the text left over
/// after a silently dropped image is a reply to a question the client did
/// not ask. The refusal is whole-request, so text beside an image does not
/// rescue it.
struct ChatContent: Decodable {
    struct Part: Decodable { let type: String?; let text: String? }

    /// A content part this server cannot consume, carrying its `type` so the
    /// 400 body can name it. Thrown from decoding; `requestRefusal(for:)`
    /// reports it with this description.
    struct UnsupportedContentPart: Swift.Error, CustomStringConvertible {
        let type: String
        var description: String {
            "unsupported content part type \"\(type)\": this server accepts text parts only"
        }
    }

    let text: String
    init() { text = "" }
    init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()
        if c.decodeNil() {
            text = ""
        } else if let s = try? c.decode(String.self) {
            text = s
        } else {
            var joined = ""
            for part in try c.decode([Part].self) {
                if let type = part.type, type != "text" {
                    throw UnsupportedContentPart(type: type)
                }
                // A part that names no type is text when it carries text; a
                // `text` part without `text` is a malformed body, not a
                // foreign part type.
                guard let text = part.text else {
                    throw DecodingError.dataCorruptedError(
                        in: c, debugDescription: "content part has no text")
                }
                joined += text
            }
            text = joined
        }
    }
}

/// OpenAI accepts `stop` as either one string or an array of strings.
struct StopSequences: Decodable {
    let values: [String]

    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let value = try? container.decode(String.self) {
            values = [value]
        } else {
            values = try container.decode([String].self)
        }
    }
}

/// OpenAI-compatible Chat Completions request body.
struct ChatRequest: Decodable {
    struct Message: Decodable {
        let role: String
        let content: ChatContent
        let tool_calls: [ChatToolCall]?
        let tool_call_id: String?
        let reasoning_content: String?

        private enum CodingKeys: CodingKey { case role, content, tool_calls, tool_call_id, reasoning_content }

        init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            role = try c.decode(String.self, forKey: .role)
            tool_calls = try c.decodeIfPresent([ChatToolCall].self, forKey: .tool_calls)
            tool_call_id = try c.decodeIfPresent(String.self, forKey: .tool_call_id)
            reasoning_content = try c.decodeIfPresent(String.self, forKey: .reasoning_content)
            // Some clients omit content on a call instead of sending null.
            if role == "assistant", tool_calls?.isEmpty == false, !c.contains(.content) {
                content = ChatContent()
            } else {
                content = try c.decode(ChatContent.self, forKey: .content)
            }
        }
    }
    let tools: [ChatTool]?
    let tool_choice: ToolChoice?
    let messages: [Message]
    let stream: Bool?
    let n: Int?
    let best_of: Int?
    let max_tokens: Int?
    let max_completion_tokens: Int?
    let temperature: Float?
    let top_p: Float?
    let stop: StopSequences?
    // Repetition controls. `presence_penalty` and `frequency_penalty` are
    // standard OpenAI request fields; `no_repeat_ngram` and `min_tokens` expose
    // the two remaining knobs that have no OpenAI equivalent.
    //
    // These exist for structured output. The defaults are tuned for prose on a
    // quantized checkpoint (issue #13), and JSON is the case they penalise: its
    // structural trigrams (`",\n  "`, `": "`) recur on every key, so
    // noRepeatNGram bans the opening quote of the second key outright, and
    // minNew can force generation past a complete short object unless the
    // model is confident it is done. Callers that want
    // machine-readable output need to turn them down; callers that want prose
    // keep today's behaviour by not sending them.
    let presence_penalty: Float?
    let frequency_penalty: Float?
    let no_repeat_ngram: Int?
    let min_tokens: Int?
    // Standard OpenAI field: seeds sampling so a request can be replayed.
    // Decoded leniently so a non-integer value can be refused by its own
    // name instead of failing the whole body as "malformed request".
    let seed: SeedField?
    // Unsupported OpenAI fields: decoded leniently like `seed` so a value this
    // server cannot honour — including one of the wrong type — is refused by
    // its own name rather than silently dropped or rejected as malformed.
    let response_format: UnsupportedFieldValue?
    let logprobs: UnsupportedFieldValue?
    let top_logprobs: UnsupportedFieldValue?
    let logit_bias: UnsupportedFieldValue?
    let chat_template_kwargs: [String: Bool]?
    var thinking: Bool { chat_template_kwargs?["enable_thinking"] == true }

    func generationOptions(qwen4: Bool, seed: UInt64?) -> SwiftletSession.GenerationOptions {
        var o = SwiftletSession.GenerationOptions.chat(
            thinking: thinking, qwen4: qwen4, greedy: (temperature ?? 1) <= 0)
        if let t = temperature, t > 0 { o.temperature = t }
        if let p = top_p { o.topP = p }
        if let p = presence_penalty { o.presencePenalty = p }
        if let p = frequency_penalty { o.frequencyPenalty = p }
        if let n = requestedNGram { o.noRepeatNGram = max(0, n) }
        if let m = min_tokens {
            // A client's own minimum is a hard floor, with no early stop.
            o.minNew = max(0, m)
            o.earlyStopProbability = nil
        }
        o.stopSequences = stop?.values ?? []
        o.seed = seed
        return o
    }
}

/// Inspect only the top level and response_format.type. Nested schemas and
/// bias values cannot affect whether these fields are supported.
enum UnsupportedFieldValue: Decodable, Sendable {
    case bool(Bool)
    case int(Int64)
    case object(keys: [String], type: String?)
    case other(String)

    private struct Key: CodingKey {
        let stringValue: String
        var intValue: Int? { nil }
        init(stringValue: String) { self.stringValue = stringValue }
        init?(intValue: Int) { nil }
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()
        if let b = try? c.decode(Bool.self) {
            self = .bool(b)
        } else if let i = try? c.decode(Int64.self) {
            self = .int(i)
        } else if let d = try? c.decode(Double.self) {
            self = .other(String(d))
        } else if let s = try? c.decode(String.self) {
            self = .other("\"\(s)\"")
        } else if let array = try? decoder.unkeyedContainer() {
            self = .other(array.isAtEnd ? "[]" : "an array")
        } else if let object = try? decoder.container(keyedBy: Key.self) {
            let type = try? object.decode(String.self, forKey: Key(stringValue: "type"))
            self = .object(keys: object.allKeys.map(\.stringValue), type: type)
        } else {
            // JSON numbers can exceed Double's range. Still refuse by field name.
            self = .other("an out-of-range number")
        }
    }

    var summary: String {
        switch self {
        case .bool(let b): return String(b)
        case .int(let i): return String(i)
        case .object(let keys, _): return keys.isEmpty ? "{}" : "an object"
        case .other(let description): return description
        }
    }
}

/// `seed` as it arrived: the value when it is a JSON integer (null reads as
/// absent), otherwise a description of what was sent, carried to the named
/// refusal in `requestedSeed`. Codable would otherwise either drop the field
/// silently or reject the body without naming the culprit.
struct SeedField: Decodable {
    let value: Int64?
    let rejected: String?

    init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()
        if c.decodeNil() {
            value = nil; rejected = nil
        } else if let v = try? c.decode(Int64.self) {
            value = v; rejected = nil
        } else if let d = try? c.decode(Double.self) {
            value = nil; rejected = "\(d)"
        } else if let s = try? c.decode(String.self) {
            value = nil; rejected = "\"\(s)\""
        } else if let b = try? c.decode(Bool.self) {
            value = nil; rejected = "\(b)"
        } else {
            value = nil; rejected = "a non-integer value"
        }
    }
}

let cliArgs = CommandLine.arguments
if cliArgs.contains("--version") {
    print("swiftlet-server \(SwiftletVersion.string)")
    exit(0)
}
func flag(_ name: String) -> String? {
    guard let i = cliArgs.firstIndex(of: name), i + 1 < cliArgs.count else { return nil }
    return cliArgs[i + 1]
}
/// Parses a numeric flag, or names the bad value on stderr and exits 2.
func numericFlag<T: LosslessStringConvertible & Comparable>(
    _ name: String, default defaultValue: T, in range: ClosedRange<T>
) -> T {
    do {
        return try parseNumericFlag(CommandLine.arguments, name, default: defaultValue, in: range)
    } catch {
        FileHandle.standardError.write(Data("\(error)\n".utf8))
        exit(2)
    }
}
let usage = """
    usage: swiftlet-server --model <dir> [--model-name <id>] [--port 8080] [--cache-gb 2] [--no-startup-fill]

    --model-name sets the id in /v1/models and chat responses.
    It defaults to the model directory name without a trailing .qpack.
    --no-startup-fill skips filling the expert cache before the first request.

    exit codes: 2 usage; a model that fails to open exits by kind, one stderr line naming it:
    \([StartupFailure.container(""), .config(""), .resource(""), .backend("")]
        .map { "  \($0.exitCode) \($0.kindName)" }.joined(separator: "\n"))
    """
if cliArgs.contains("--help") || cliArgs.contains("-h") {
    print(usage)
    exit(0)
}
do {
    try validateServerFlags(cliArgs.dropFirst())
} catch {
    FileHandle.standardError.write(Data("\(error)\n".utf8))
    exit(2)
}
guard let modelPath = flag("--model") else {
    FileHandle.standardError.write(Data("\(usage)\n".utf8))
    exit(2)
}
let port = numericFlag("--port", default: 8080, in: 1...65535)
let cacheGB = numericFlag("--cache-gb", default: 2, in: cacheGBRange)
let modelURL = URL(fileURLWithPath: modelPath)

FileHandle.standardError.write(Data("loading model + tokenizer...\n".utf8))
// The same Metal streaming engine as `swiftlet chat`: routed experts stream
// from the .qpack blobs, so a 35B/80B container serves in a few GB of RAM.
// (The CPU model reader cannot serve containers: their experts are not in
// model.safetensors.)
/// A model that cannot open is reported once, by kind, and the process exits
/// with that kind's code (see `StartupFailure`). Before this every failure --
/// a missing directory, a refused model_type, no Metal device, a cache budget
/// too small for one layer -- surfaced as the same uncaught-error trap, and a
/// supervisor could not tell which one it was restarting into.
@Sendable func exitStartup(_ failure: StartupFailure) -> Never {
    FileHandle.standardError.write(Data(
        "swiftlet-server: startup failed (\(failure.kindName)): \(failure.reason)\n".utf8
    ))
    exit(failure.exitCode)
}
let session: SwiftletSession
do {
    session = try await SwiftletSession(modelDir: modelURL, cacheBudgetGB: cacheGB)
} catch {
    exitStartup(StartupFailure.classify(error))
}
// Numeric room check beside the event-level monitor below: the measured
// available memory is logged once at startup, and a budget larger than the
// room gets one named warning. The operator's explicit --cache-gb always wins.
if let hostMemory = HostMemory.probe() {
    FileHandle.standardError.write(Data(String(
        format: "host memory: %.2f GB total, %.2f GB available\n",
        Double(hostMemory.totalBytes) / Double(1 << 30),
        Double(hostMemory.availableBytes) / Double(1 << 30)).utf8))
    if let warning = HostMemory.budgetAssessment(
        budgetBytes: Int(cacheGB * Double(1 << 30)), probe: hostMemory) {
        FileHandle.standardError.write(Data((warning + "\n").utf8))
    }
}
// OS memory pressure: warning/critical shrink the expert cache to the valve,
// normal restores --cache-gb. The monitor must outlive every request, so it
// is a top-level global like the session.
let memoryPressureMonitor = session.makeMemoryPressureMonitor()
FileHandle.standardError.write(Data(String(
    format: "memory-pressure source registered (warning/critical shrink the expert cache to %.2f GB, normal restores %.2f GB)\n",
    min(SwiftletSession.pressureShrinkGB, session.cacheBudgetGB), session.cacheBudgetGB
).utf8))
// Fill the expert cache's free slots before the first request arrives, in
// container order, yielding to any request that does: cold first turns were
// paying every expert read. Off with --no-startup-fill.
if cliArgs.contains("--no-startup-fill") {
    FileHandle.standardError.write(Data("startup cache fill: off (--no-startup-fill)\n".utf8))
} else {
    session.startStartupCacheFill()
}
let modelName = servedModelID(for: modelURL, override: flag("--model-name"))
// OpenAI SDKs now send system prompts as the `developer` role. A chat template
// whose source never names that role silently drops the message or renders a
// role the model never saw; for those checkpoints developer messages are
// folded to `system`. A template that does name `developer` gets the role
// untouched.
let foldDeveloperRole: Bool = !templateNamesDeveloperRole(
    tokenizerConfig: (try? Data(contentsOf: modelURL.appendingPathComponent("tokenizer_config.json"))) ?? Data()
)
// One request at a time: the session mutates shared conversation state.
let generationQueue = DispatchQueue(label: "swiftlet.generation")
let serverShutdown = ServerShutdown()

/// Owns every generation associated with one HTTP/1 connection. NIO invokes
/// `channelInactive` as soon as a peer disconnects, even while its request is
/// still queued behind another generation, so cancellation reaches both
/// queued and active work instead of waiting for another attempted write.
final class ConnectionGenerationOwner: @unchecked Sendable {
    private struct Job {
        let cancellation: GenerationCancellation
        var heartbeat: RepeatedTask?
    }

    private let lock = NSLock()
    private var jobs: [String: Job] = [:]
    private let shutdown: ServerShutdown

    init(shutdown: ServerShutdown = ServerShutdown()) {
        self.shutdown = shutdown
    }

    /// Returns false, and owns nothing, when the server is shutting down.
    @discardableResult
    func register(
        id: String,
        cancellation: GenerationCancellation,
        heartbeat: RepeatedTask? = nil
    ) -> Bool {
        guard shutdown.admit(cancellation) else { return false }
        lock.lock()
        jobs[id] = Job(cancellation: cancellation, heartbeat: heartbeat)
        lock.unlock()
        return true
    }

    /// Attaches a heartbeat after the initial SSE head is submitted. If that
    /// head has already failed and removed the job, cancel the newly-created
    /// task instead of orphaning it.
    func attachHeartbeat(id: String, heartbeat: RepeatedTask) {
        lock.lock()
        if var job = jobs[id] {
            job.heartbeat = heartbeat
            jobs[id] = job
            lock.unlock()
        } else {
            lock.unlock()
            heartbeat.cancel()
        }
    }

    func stopHeartbeat(id: String) {
        lock.lock()
        let heartbeat = jobs[id]?.heartbeat
        if var job = jobs[id] {
            job.heartbeat = nil
            jobs[id] = job
        }
        lock.unlock()
        heartbeat?.cancel()
    }

    func finish(id: String) {
        lock.lock()
        let job = jobs.removeValue(forKey: id)
        lock.unlock()
        job?.heartbeat?.cancel()
        if let job { shutdown.finish(job.cancellation) }
    }

    /// Cancels and removes only the request whose write failed.
    @discardableResult
    func failWrite(id: String) -> Bool {
        lock.lock()
        let job = jobs.removeValue(forKey: id)
        lock.unlock()
        job?.cancellation.cancel()
        job?.heartbeat?.cancel()
        if let job { shutdown.finish(job.cancellation) }
        return job != nil
    }

    func cancelAll() {
        lock.lock()
        let pending = Array(jobs.values)
        jobs.removeAll()
        lock.unlock()
        for job in pending {
            job.cancellation.cancel()
            job.heartbeat?.cancel()
            shutdown.finish(job.cancellation)
        }
    }
}

@Sendable func jsonData(_ obj: [String: Any]) -> Data {
    (try? JSONSerialization.data(withJSONObject: obj)) ?? Data("{}".utf8)
}

/// What this server will not read or run, decided from the request alone
/// before the model is touched. Kept in a type rather than top-level `let`s:
/// `main.swift` globals are not initialised when the module is imported by
/// a test target, a `static let` is.
enum RequestLimits {
    /// Largest request body this server reads, in bytes. A chat request is
    /// a few hundred KB at the most; the cap exists so a client cannot make
    /// the server buffer an arbitrary body before `JSONDecoder` sees it.
    /// The same figure strata chose for its serve path.
    static let maxBodyBytes = 256 << 20
    /// Generation budget when a request names neither `max_tokens` nor
    /// `max_completion_tokens`.
    static let defaultMaxNew = 512
}

/// An error response: the status to send, a message that names the field or
/// header at fault, and the OpenAI error object clients read it from.
struct RequestRefusal: Swift.Error, CustomStringConvertible, Equatable {
    let status: HTTPResponseStatus
    let description: String
    var param: String? = nil
    var code = "unsupported_value"

    var payload: [String: Any] {
        ["error": [
            "message": description,
            "type": status.code >= 500 ? "server_error" : "invalid_request_error",
            "param": param ?? NSNull(),
            "code": code,
        ] as [String: Any]]
    }
}

/// The refusal for an error thrown while reading a chat request. A body that
/// does not decode is reported by the path and problem `JSONDecoder` found,
/// for example `messages[1].role: missing`.
@Sendable func requestRefusal(for error: Swift.Error) -> RequestRefusal {
    if let refusal = error as? RequestRefusal { return refusal }
    if let part = error as? ChatContent.UnsupportedContentPart {
        return RequestRefusal(status: .badRequest, description: part.description, param: "messages")
    }
    var path: [CodingKey] = []
    var problem = "malformed request"
    switch error as? DecodingError {
    case .keyNotFound(let key, let context):
        path = context.codingPath + [key]
        problem = "missing"
    case .typeMismatch(_, let context), .valueNotFound(_, let context):
        path = context.codingPath
        problem = context.debugDescription
    case .dataCorrupted(let context):
        path = context.codingPath
        problem = context.debugDescription
        // Broken JSON has no path; the parser's own error says where it broke.
        if let detail = (context.underlyingError as NSError?)?.userInfo[NSDebugDescriptionErrorKey] {
            problem += " \(detail)"
        }
    default: break
    }
    let param = path.reduce("") { joined, key in
        if let index = key.intValue { return "\(joined)[\(index)]" }
        return joined.isEmpty ? key.stringValue : "\(joined).\(key.stringValue)"
    }
    return RequestRefusal(
        status: .badRequest, description: param.isEmpty ? problem : "\(param): \(problem)",
        param: param.isEmpty ? nil : param, code: "malformed_request")
}

/// The refusal for a generation that failed: 400 when the prompt does not fit
/// the context window, 500 otherwise.
@Sendable func generationRefusal(for error: Swift.Error) -> RequestRefusal {
    let message = (error as? LocalizedError)?.errorDescription ?? String(describing: error)
    switch error as? ContextWindowError {
    case .capacityExceeded, .noGenerationCapacity:
        return RequestRefusal(status: .badRequest, description: message, code: "context_length_exceeded")
    case .some:
        return RequestRefusal(status: .badRequest, description: message)
    case nil:
        return RequestRefusal(status: .internalServerError, description: message, code: "generation_failed")
    }
}

/// The generation budget a chat request asks for. `max_tokens` wins over
/// `max_completion_tokens` as before; zero or a negative value in either is
/// refused by the field's name. `n` and `best_of` can only be 1: the server
/// has one conversation and one sampler row, so other values are refused
/// here too. Before this, `max_tokens: 0` ran the prompt
/// through prefill and returned an empty completion with `finish_reason:
/// "length"`, and a negative value reached `ContextWindow`, whose refusal
/// named `requestedMaxNew` (an internal parameter) after the prompt had been
/// rendered and, on a streaming request, after the 200 head was on the wire.
@Sendable func requestedMaxNew(_ request: ChatRequest) throws -> Int {
    for (field, value) in [("n", request.n), ("best_of", request.best_of)] {
        if let value, value != 1 {
            throw RequestRefusal(
                status: .badRequest,
                description: "\(field) must be 1, got \(value)", param: field)
        }
    }
    for (field, value) in [("max_tokens", request.max_tokens),
                           ("max_completion_tokens", request.max_completion_tokens)] {
        if let value, value <= 0 {
            throw RequestRefusal(
                status: .badRequest,
                description: "\(field) must be a positive integer, got \(value)", param: field)
        }
    }
    return request.max_tokens ?? request.max_completion_tokens ?? RequestLimits.defaultMaxNew
}

/// Refuses OpenAI request fields this server cannot honour (`response_format`,
/// `logprobs`, `top_logprobs`, `logit_bias`) unless they ask for nothing.
/// Decided alongside `requestedMaxNew`, before the prompt is rendered or a
/// streaming 200 head goes on the wire.
@Sendable func refuseUnsupportedFields(_ request: ChatRequest, supportsThinking: Bool = true) throws {
    if let key = request.chat_template_kwargs?.keys.sorted().first(where: { $0 != "enable_thinking" }) {
        let param = "chat_template_kwargs.\(key)"
        throw RequestRefusal(status: .badRequest, description: "unsupported field \(param)", param: param)
    }
    if request.thinking && !supportsThinking {
        throw RequestRefusal(status: .badRequest, description: UnsupportedThinking().description,
                             param: "chat_template_kwargs.enable_thinking")
    }
    switch request.response_format {
    case nil:
        break
    case .object(["type"], "text"):
        break
    case .object(let keys, let type):
        let got: String
        if keys.isEmpty {
            got = "{}"
        } else if let type {
            if type == "text" {
                let extra = keys.filter { $0 != "type" }.sorted().joined(separator: ", ")
                got = "{\"type\": \"text\"} with extra keys (\(extra))"
            } else {
                got = "type \"\(type)\""
            }
        } else {
            got = "an object"
        }
        throw RequestRefusal(
            status: .badRequest,
            description: "response_format must be {\"type\": \"text\"}, got \(got)",
            param: "response_format")
    case .some(let value):
        throw RequestRefusal(
            status: .badRequest,
            description: "response_format must be {\"type\": \"text\"}, got \(value.summary)",
            param: "response_format")
    }

    switch request.logprobs {
    case nil, .bool(false):
        break
    case .some(let value):
        throw RequestRefusal(
            status: .badRequest,
            description: "logprobs must be false, got \(value.summary)",
            param: "logprobs")
    }

    switch request.top_logprobs {
    case nil, .int(0):
        break
    case .some(let value):
        throw RequestRefusal(
            status: .badRequest,
            description: "top_logprobs must be 0, got \(value.summary)",
            param: "top_logprobs")
    }

    switch request.logit_bias {
    case nil:
        break
    case .object([], _):
        break
    case .object(let keys, _):
        let entries = keys.count == 1 ? "1 entry" : "\(keys.count) entries"
        throw RequestRefusal(
            status: .badRequest,
            description: "logit_bias must be {}, got an object with \(entries)",
            param: "logit_bias")
    case .some(let value):
        throw RequestRefusal(
            status: .badRequest,
            description: "logit_bias must be {}, got \(value.summary)",
            param: "logit_bias")
    }
}

/// The sampler seed a request asks for: nil when absent or JSON null, the
/// integer reinterpreted as the session's UInt64 seed otherwise. A value that
/// is not a JSON integer is refused by the field's name — a seed the sampler
/// cannot take would otherwise be dropped in silence, and the client would
/// read an unreproducible stream as a reproducible one.
@Sendable func requestedSeed(_ request: ChatRequest) throws -> UInt64? {
    guard let field = request.seed else { return nil }
    if let rejected = field.rejected {
        throw RequestRefusal(
            status: .badRequest,
            description: "seed must be an integer, got \(rejected)", param: "seed")
    }
    guard let value = field.value else { return nil }
    return UInt64(bitPattern: value)
}

/// Decided from the request head alone, before any body byte is read: a
/// `Content-Length` over the limit is 413, one that is not a non-negative
/// integer is 400. (NIO's `HTTPServerProtocolErrorHandler`, installed by
/// `configureHTTPServerPipeline()`, already answers an unparsable
/// `Content-Length` with a bare 400 and closes before the head reaches this
/// handler; the rule is kept here so the limit and its spellings live in one
/// testable place.) No header means a chunked or empty body, which
/// `bodyLimitRefusal` bounds as it arrives.
@Sendable func requestBodyRefusal(contentLength: String?, limit: Int = RequestLimits.maxBodyBytes)
    -> RequestRefusal? {
    guard let contentLength else { return nil }
    guard let declared = Int(contentLength.trimmingCharacters(in: .whitespaces)), declared >= 0 else {
        return RequestRefusal(
            status: .badRequest,
            description: "malformed Content-Length \"\(contentLength)\"", code: "malformed_request")
    }
    guard declared <= limit else {
        return RequestRefusal(
            status: .payloadTooLarge,
            description: "Content-Length \(declared) exceeds this server's request body limit of \(limit) bytes",
            code: "payload_too_large")
    }
    return nil
}

/// The same bound applied as body chunks arrive (chunked transfer carries no
/// `Content-Length`), so a request that declared nothing cannot grow past it.
@Sendable func bodyLimitRefusal(accumulated: Int, incoming: Int, limit: Int = RequestLimits.maxBodyBytes)
    -> RequestRefusal? {
    guard accumulated + incoming > limit else { return nil }
    return RequestRefusal(
        status: .payloadTooLarge,
        description: "request body exceeds this server's limit of \(limit) bytes", code: "payload_too_large")
}

/// Cross-site guard, decided from the head alone. The loopback bind does not
/// stop a browser: a web page anywhere may POST here cross-site — a text/plain
/// body is a "simple" CORS request, so no preflight asks permission, and CORS
/// only gates reading the reply, never running the request — and DNS rebinding
/// serves an attacker's hostname from 127.0.0.1. An `Origin` naming a foreign
/// page and a `Host` naming anything but this loopback server are each refused
/// by name. The `Host` check also lets through the names a container uses to
/// reach this Mac (Open WebUI in Docker, as INSTALL.md sets it up): a rebinding
/// page cannot send them, since its `Host` is always the attacker's own name.
/// Requests carrying neither header (curl, native SDKs) are untouched.
@Sendable func crossSiteRefusal(origin: String?, host: String?) -> RequestRefusal? {
    if let origin, !origin.isEmpty {
        // A browser's Origin is scheme://host[:port]; sandboxed iframes and
        // file: pages send the literal "null", which is a foreign page too.
        guard let originHost = URL(string: origin)?.host, isLoopbackHostname(originHost) else {
            return RequestRefusal(
                status: .forbidden,
                description: "Origin \"\(origin)\" is not this server's own page; "
                    + "cross-site requests are refused",
                code: "forbidden_origin")
        }
    }
    if let host, !host.isEmpty {
        let name = hostWithoutPort(host)
        guard isLoopbackHostname(name) || isContainerHostAlias(name) else {
            return RequestRefusal(
                status: .forbidden,
                description: "Host \"\(host)\" is not a loopback name; this server "
                    + "answers only 127.0.0.1, localhost, ::1 and host.docker.internal",
                code: "forbidden_host")
        }
    }
    return nil
}

/// The names this loopback server answers to: localhost, IPv6 loopback with
/// or without brackets, and any 127.0.0.0/8 dotted quad. Case-insensitive.
@Sendable func isLoopbackHostname(_ name: String) -> Bool {
    let n = name.lowercased()
    if n == "localhost" || n == "::1" || n == "[::1]" { return true }
    let parts = n.split(separator: ".", omittingEmptySubsequences: false)
    return parts.count == 4 && parts[0] == "127" && parts.allSatisfy { UInt8($0) != nil }
}

/// The names Docker Desktop and Podman give a container for the host machine.
/// Accepted in `Host` only: no browser page is served from them.
@Sendable func isContainerHostAlias(_ name: String) -> Bool {
    let n = name.lowercased()
    return n == "host.docker.internal" || n == "host.containers.internal"
}

/// The host part of a `Host` header value: strips one trailing `:port`,
/// keeping bracketed IPv6 intact ("[::1]:8080" → "[::1]").
@Sendable func hostWithoutPort(_ host: String) -> String {
    if host.hasPrefix("[") {
        guard let close = host.firstIndex(of: "]") else { return host }
        return String(host[...close])
    }
    guard let colon = host.lastIndex(of: ":"),
          !host[host.startIndex..<colon].contains(":") else { return host }
    return String(host[host.startIndex..<colon])
}

/// `model` defaults to the served model's name. Tests pass it explicitly:
/// top-level `main.swift` globals are not initialised when the executable
/// module is imported by a test target, so reading `modelName` there yields a
/// null object that `JSONSerialization` rejects.
@Sendable func completionPayload(
    id: String, text: String?, delta: String?, finish: String?,
    usage: (prompt: Int, completion: Int)? = nil,
    calls: [ChatToolCall] = [], firstIndex: Int = 0,
    reasoning: String? = nil, model: String = modelName
) -> [String: Any] {
    var choice: [String: Any] = ["index": 0]
    if let text {
        var message: [String: Any] = ["role": "assistant", "content": text]
        if let reasoning { message["reasoning_content"] = reasoning }
        if !calls.isEmpty { message["tool_calls"] = calls.map { $0.payload() } }
        if text.isEmpty && (reasoning != nil || !calls.isEmpty) { message["content"] = NSNull() }
        choice["message"] = message
    }
    if let delta {
        if let reasoning {
            choice["delta"] = ["reasoning_content": reasoning]
        } else if calls.isEmpty {
            choice["delta"] = ["content": delta]
        } else {
            choice["delta"] = ["tool_calls": calls.enumerated().map {
                $0.element.payload(index: firstIndex + $0.offset)
            }]
        }
    }
    if delta != nil {
        // OpenAI streaming choices carry the key on every chunk; it is null
        // until the terminal chunk supplies "stop" or "length".
        if let finish {
            choice["finish_reason"] = finish
        } else {
            choice["finish_reason"] = NSNull()
        }
    } else if let finish {
        choice["finish_reason"] = finish
    }
    var payload: [String: Any] = [
        "id": id,
        "object": delta != nil ? "chat.completion.chunk" : "chat.completion",
        "created": Int(Date().timeIntervalSince1970),
        "model": model,
        "choices": [choice],
    ]
    if let usage {
        payload["usage"] = [
            "prompt_tokens": usage.prompt,
            "completion_tokens": usage.completion,
            "total_tokens": usage.prompt + usage.completion,
        ]
    }
    return payload
}

@Sendable func openAIFinishReason(_ reason: GenerationFinishReason?) -> String? {
    switch reason {
    // A cancelled answer reaches a client only when the server shuts down or
    // the cache is flushed: it was cut short, as with `max_tokens`.
    case .length, .cancelled: return "length"
    case .stop: return "stop"
    case nil: return nil
    }
}

/// Whether a chat template's source names the `developer` role. HF
/// `tokenizer_config.json` carries `chat_template` as one string or as a list
/// of named templates; a mention in any of them counts. Unreadable or absent
/// config reads as "does not name it" (the fold is the safe direction: the
/// role's content survives as system instructions).
@Sendable func templateNamesDeveloperRole(tokenizerConfig: Data) -> Bool {
    guard let cfg = try? JSONSerialization.jsonObject(with: tokenizerConfig) as? [String: Any]
    else { return false }
    if let template = cfg["chat_template"] as? String { return template.contains("developer") }
    if let list = cfg["chat_template"] as? [[String: Any]] {
        return list.contains { ($0["template"] as? String)?.contains("developer") == true }
    }
    return false
}

/// The role/content pairs handed to the session. When the checkpoint's own
/// template does not name the `developer` role, developer messages fold to
/// `system` before rendering — and therefore also before the warm-conversation
/// prefix comparison, so a folded turn still extends its own conversation.
@Sendable func chatMessages(_ request: ChatRequest, foldDeveloperRole fold: Bool) -> [[String: String]] {
    request.messages.map {
        ["role": fold && $0.role == "developer" ? "system" : $0.role,
         "content": $0.content.text]
    }
}

final class HTTPHandler: ChannelInboundHandler {
    typealias InboundIn = HTTPServerRequestPart
    typealias OutboundOut = HTTPServerResponsePart

    private let session: SwiftletSession
    private let modelName: String
    private let generationQueue: DispatchQueue
    private let generationOwner: ConnectionGenerationOwner

    init(session: SwiftletSession, modelName: String, generationQueue: DispatchQueue,
         shutdown: ServerShutdown) {
        self.session = session
        self.modelName = modelName
        self.generationQueue = generationQueue
        generationOwner = ConnectionGenerationOwner(shutdown: shutdown)
    }

    private var requestHead: HTTPRequestHead?
    private var body = ByteBuffer()
    /// Set once a request has been refused from its head or its body size:
    /// the rest of that request's parts are dropped, the refusal is on the
    /// wire and the connection closes behind it.
    private var refused = false

    func channelInactive(context: ChannelHandlerContext) {
        generationOwner.cancelAll()
        context.fireChannelInactive()
    }

    func errorCaught(context: ChannelHandlerContext, error: Swift.Error) {
        generationOwner.cancelAll()
        context.close(promise: nil)
    }

    func channelRead(context: ChannelHandlerContext, data: NIOAny) {
        switch unwrapInboundIn(data) {
        case .head(let head):
            // Once refused, the connection is closing: nothing further on
            // it is read, including a pipelined request behind the refusal.
            guard !refused else { return }
            body = ByteBuffer()
            if let refusal = requestBodyRefusal(contentLength: head.headers.first(name: "Content-Length"))
                ?? crossSiteRefusal(origin: head.headers.first(name: "Origin"),
                                    host: head.headers.first(name: "Host")) {
                requestHead = nil
                refuse(context, refusal)
                return
            }
            requestHead = head
        case .body(var chunk):
            guard !refused else { return }
            if let refusal = bodyLimitRefusal(accumulated: body.readableBytes, incoming: chunk.readableBytes) {
                requestHead = nil
                body = ByteBuffer()
                refuse(context, refusal)
                return
            }
            body.writeBuffer(&chunk)
        case .end:
            guard !refused, let head = requestHead else { return }
            route(context: context, head: head, body: body)
            requestHead = nil
        }
    }

    /// Answers a refusal decided before the body was read (or while it was
    /// arriving) and closes the connection once the answer has been flushed:
    /// the client may still be sending the body it was refused for, and
    /// reading it to the end only to discard it is what the limit prevents.
    private func refuse(_ context: ChannelHandlerContext, _ refusal: RequestRefusal) {
        refused = true
        respondError(context, refusal, closeAfterFlush: true)
    }

    private func route(context: ChannelHandlerContext, head: HTTPRequestHead, body: ByteBuffer) {
        switch (head.method, head.uri) {
        case (.GET, "/v1/models"):
            respondJSON(context, status: .ok, data: jsonData([
                "object": "list",
                "data": [["id": modelName, "object": "model", "owned_by": "swiftlet"]],
            ]))
        case (.POST, "/v1/chat/completions"):
            handleChat(context: context, body: body)
        case (.GET, "/v1/cache/stats"):
            let response = NIOLoopBound((self, context), eventLoop: context.eventLoop)
            context.eventLoop.makeFutureWithTask { [session] in
                await session.cacheStats()
            }.whenSuccess { stats in
                let (handler, context) = response.value
                handler.respondJSON(context, status: .ok, data: jsonData([
                    "budget_gb": stats.budgetGB,
                    "configured_budget_gb": stats.configuredBudgetGB,
                    "resident_experts": stats.residentExperts,
                    "total_experts": stats.totalExperts,
                    "hits": stats.hits, "misses": stats.misses,
                    "hit_rate": stats.hitRate,
                    "startup_fill": ["state": stats.fillState.rawValue, "filled": stats.startupFilled],
                ]))
            }
        case (.POST, "/v1/cache/flush"):
            // The server generation queue waits for the entire reply. Reset
            // from another worker so it can cancel that reply at a safe
            // boundary, without blocking NIO's event loop. Acknowledge only
            // after the session has discarded its conversation state.
            let reset = context.eventLoop.makePromise(of: Void.self)
            let response = NIOLoopBound((self, context), eventLoop: context.eventLoop)
            let session = self.session
            DispatchQueue.global(qos: .userInitiated).async {
                session.resetConversation()
                reset.succeed(())
            }
            reset.futureResult.whenSuccess {
                let (handler, context) = response.value
                handler.respondJSON(context, status: .ok,
                                    data: jsonData(["status": "ok", "flushed": true]))
            }
        default:
            respondError(context, RequestRefusal(
                status: .notFound, description: "not found", code: "not_found"))
        }
    }

    private func handleChat(context: ChannelHandlerContext, body: ByteBuffer) {
        let bytes: [UInt8] = body.getBytes(at: 0, length: body.readableBytes) ?? []
        let data = Data(bytes)
        let request: ChatRequest
        let prompt: SwiftletSession.ChatPrompt
        let maxNew: Int
        let seed: UInt64?
        do {
            request = try JSONDecoder().decode(ChatRequest.self, from: data)
            try refuseUnsupportedFields(request, supportsThinking: session.supportsThinking)
            prompt = try request.prompt(foldDeveloperRole: foldDeveloperRole)
            maxNew = try requestedMaxNew(request)
            seed = try requestedSeed(request)
        } catch {
            // Decided here, before the prompt is rendered or queued behind
            // another generation, so a streaming request gets a real 400
            // rather than an error event after a 200 head.
            respondError(context, requestRefusal(for: error))
            return
        }
        let streaming = request.stream ?? false
        let id = "chatcmpl-\(UUID().uuidString.prefix(8))"
        let eventLoop = context.eventLoop
        let channel = context.channel
        let cancellation = GenerationCancellation()
        let owner = generationOwner
        let session = self.session
        let modelName = self.modelName
        guard owner.register(id: id, cancellation: cancellation) else {
            respondError(context, RequestRefusal(
                status: .serviceUnavailable, description: "server is shutting down",
                code: "shutting_down"), closeAfterFlush: true)
            return
        }

        /// Every chat write is observed. A failed outbound future cancels this
        /// request's token (never a neighboring connection/request), tears down
        /// its heartbeat ownership, and closes the failed channel. The final
        /// successful write is what releases normal ownership.
        @Sendable func observeWrite(
            _ future: EventLoopFuture<Void>,
            terminal: Bool = false
        ) {
            future.whenComplete { result in
                switch result {
                case .success:
                    if terminal { owner.finish(id: id) }
                case .failure:
                    cancellation.cancel()
                    owner.failWrite(id: id)
                    if channel.isActive { channel.close(promise: nil) }
                }
            }
        }

        let options = request.generationOptions(qwen4: session.config.isQwen4, seed: seed)

        // Agent clients (OpenCode etc.) send multi-thousand-token prompts, so
        // prefill can run minutes with no output. SSE comment heartbeats keep
        // the idle connection from being dropped; parsers ignore them.
        if streaming {
            var head = HTTPResponseHead(version: .http1_1, status: .ok)
            head.headers.add(name: "Content-Type", value: "text/event-stream")
            head.headers.add(name: "Cache-Control", value: "no-cache")
            head.headers.add(name: "Transfer-Encoding", value: "chunked")
            let headPromise = eventLoop.makePromise(of: Void.self)
            observeWrite(headPromise.futureResult)
            context.writeAndFlush(wrapOutboundOut(.head(head)), promise: headPromise)
            let heartbeat = eventLoop.scheduleRepeatedTask(
                initialDelay: .seconds(15), delay: .seconds(15)
            ) { _ in
                guard channel.isActive, !cancellation.isCancelled else { return }
                var buf = channel.allocator.buffer(capacity: 16)
                buf.writeString(": ping\n\n")
                observeWrite(channel.writeAndFlush(
                    HTTPServerResponsePart.body(.byteBuffer(buf))
                ))
            }
            owner.attachHeartbeat(id: id, heartbeat: heartbeat)
        }

        @Sendable func writeSSE(_ obj: [String: Any]) {
            let payload = "data: " + (String(data: jsonData(obj), encoding: .utf8) ?? "{}") + "\n\n"
            eventLoop.execute {
                guard channel.isActive, !cancellation.isCancelled else {
                    if !channel.isActive {
                        cancellation.cancel()
                        owner.failWrite(id: id)
                    }
                    return
                }
                var buf = channel.allocator.buffer(capacity: payload.utf8.count)
                buf.writeString(payload)
                observeWrite(channel.writeAndFlush(
                    HTTPServerResponsePart.body(.byteBuffer(buf))
                ))
            }
        }

        generationQueue.async {
            // The channel may have disappeared while this request waited
            // behind another generation. Do not even construct a stream in
            // that case: prompt preparation and prefill must never start.
            // Cancelled with the channel still open is a shutdown: streamChat
            // ends at once and the client gets its (empty) final response. A
            // flush cancels only the generation that is already running.
            guard channel.isActive else {
                eventLoop.execute { owner.finish(id: id) }
                return
            }
            let done = DispatchSemaphore(value: 0)
            Task {
                defer { done.signal() }
                do {
                    var output = ToolCallStream(tools: request.activeTools)
                    func send(_ parts: [ToolCallStream.Part]) {
                        guard streaming else { return }
                        for part in parts {
                            switch part {
                            case .text(let text):
                                writeSSE(completionPayload(id: id, text: nil, delta: text, finish: nil, model: modelName))
                            case .call(let call, let index):
                                writeSSE(completionPayload(id: id, text: nil, delta: "", finish: nil,
                                                           calls: [call], firstIndex: index, model: modelName))
                            }
                        }
                    }
                    var split = session.thinkingStream(enabled: request.thinking)
                    var reasoning = ""
                    func emit(_ part: ThinkingStream.Delta) {
                        if !part.reasoning.isEmpty {
                            if streaming {
                                writeSSE(completionPayload(id: id, text: nil, delta: "", finish: nil,
                                                           reasoning: part.reasoning, model: modelName))
                            } else {
                                reasoning += part.reasoning
                            }
                        }
                        // Never parse a tool example in the reasoning as a call.
                        if !part.content.isEmpty { send(output.consume(part.content)) }
                    }
                    for try await delta in session.streamChat(
                        prompt: prompt, maxNew: maxNew, options: options,
                        cancellation: cancellation
                    ) {
                        emit(split.consume(delta))
                    }
                    emit(split.finish())
                    send(output.finish())
                    let fullReasoning = request.thinking ? reasoning : nil
                    let fullText = output.text
                    let calls = output.calls
                    let m = session.lastMetrics
                    FileHandle.standardError.write(Data(String(
                        format: "[%@] %d prompt + %d generated, ttft %.1fs, %.2f tok/s\n",
                        id as NSString, m.promptTokens, m.generatedTokens,
                        m.timeToFirstToken, m.tokensPerSecond
                    ).utf8))

                    eventLoop.execute {
                        guard channel.isActive else {
                            cancellation.cancel()
                            owner.failWrite(id: id)
                            return
                        }
                        owner.stopHeartbeat(id: id)
                        let finishReason = calls.isEmpty || m.finishReason == .cancelled
                            ? openAIFinishReason(m.finishReason) : "tool_calls"
                        if streaming {
                            // The finish chunk, [DONE], and the HTTP end must
                            // land in this order on the wire. Write them here
                            // directly: routing the finish chunk through
                            // writeSSE would re-enqueue it on the event loop
                            // and it would land after .end and be dropped
                            // (strict clients then wait for it forever).
                            let finish = jsonData(completionPayload(
                                id: id, text: nil, delta: "", finish: finishReason,
                                usage: (m.promptTokens, m.generatedTokens), model: modelName))
                            let tail = "data: " + (String(data: finish, encoding: .utf8) ?? "{}")
                                + "\n\ndata: [DONE]\n\n"
                            var buf = channel.allocator.buffer(capacity: tail.utf8.count)
                            buf.writeString(tail)
                            observeWrite(channel.write(
                                HTTPServerResponsePart.body(.byteBuffer(buf))
                            ))
                            observeWrite(
                                channel.writeAndFlush(HTTPServerResponsePart.end(nil)),
                                terminal: true
                            )
                        } else {
                            let data = jsonData(completionPayload(
                                id: id, text: fullText, delta: nil, finish: finishReason,
                                usage: (m.promptTokens, m.generatedTokens), calls: calls,
                                reasoning: fullReasoning, model: modelName))
                            var head = HTTPResponseHead(version: .http1_1, status: .ok)
                            head.headers.add(name: "Content-Type", value: "application/json")
                            head.headers.add(name: "Content-Length", value: String(data.count))
                            var buf = channel.allocator.buffer(capacity: data.count)
                            buf.writeBytes(data)
                            observeWrite(channel.write(HTTPServerResponsePart.head(head)))
                            observeWrite(channel.write(
                                HTTPServerResponsePart.body(.byteBuffer(buf))
                            ))
                            observeWrite(
                                channel.writeAndFlush(HTTPServerResponsePart.end(nil)),
                                terminal: true
                            )
                        }
                    }
                } catch {
                    let refusal = generationRefusal(for: error)
                    eventLoop.execute {
                        guard channel.isActive else {
                            cancellation.cancel()
                            owner.failWrite(id: id)
                            return
                        }
                        owner.stopHeartbeat(id: id)
                        if streaming {
                            // The 200 + SSE head is already on the wire; a
                            // second head would be a protocol error. Report
                            // the failure as an SSE event and end the stream.
                            let payload = "data: " + (String(
                                data: jsonData(refusal.payload), encoding: .utf8
                            ) ?? "{}") + "\n\ndata: [DONE]\n\n"
                            var buf = channel.allocator.buffer(capacity: payload.utf8.count)
                            buf.writeString(payload)
                            observeWrite(channel.write(
                                HTTPServerResponsePart.body(.byteBuffer(buf))
                            ))
                            observeWrite(
                                channel.writeAndFlush(HTTPServerResponsePart.end(nil)),
                                terminal: true
                            )
                        } else {
                            let data = jsonData(refusal.payload)
                            var head = HTTPResponseHead(version: .http1_1, status: refusal.status)
                            head.headers.add(name: "Content-Type", value: "application/json")
                            head.headers.add(name: "Content-Length", value: String(data.count))
                            var buf = channel.allocator.buffer(capacity: data.count)
                            buf.writeBytes(data)
                            observeWrite(channel.write(HTTPServerResponsePart.head(head)))
                            observeWrite(channel.write(
                                HTTPServerResponsePart.body(.byteBuffer(buf))
                            ))
                            observeWrite(
                                channel.writeAndFlush(HTTPServerResponsePart.end(nil)),
                                terminal: true
                            )
                        }
                    }
                }
            }
            done.wait()
        }
    }

    private func respondError(_ context: ChannelHandlerContext, _ refusal: RequestRefusal,
                              closeAfterFlush: Bool = false) {
        respondJSON(context, status: refusal.status, data: jsonData(refusal.payload),
                    closeAfterFlush: closeAfterFlush)
    }

    private func respondJSON(_ context: ChannelHandlerContext, status: HTTPResponseStatus, data: Data,
                             closeAfterFlush: Bool = false) {
        var head = HTTPResponseHead(version: .http1_1, status: status)
        head.headers.add(name: "Content-Type", value: "application/json")
        head.headers.add(name: "Content-Length", value: String(data.count))
        if closeAfterFlush { head.headers.add(name: "Connection", value: "close") }
        var buf = context.channel.allocator.buffer(capacity: data.count)
        buf.writeBytes(data)
        context.write(wrapOutboundOut(.head(head)), promise: nil)
        context.write(wrapOutboundOut(.body(.byteBuffer(buf))), promise: nil)
        if closeAfterFlush {
            let channel = context.channel
            context.writeAndFlush(wrapOutboundOut(.end(nil))).whenComplete { _ in
                channel.close(promise: nil)
            }
        } else {
            context.writeAndFlush(wrapOutboundOut(.end(nil)), promise: nil)
        }
    }
}

let group = MultiThreadedEventLoopGroup(numberOfThreads: 2)
let bootstrap = ServerBootstrap(group: group)
    .serverChannelOption(ChannelOptions.socketOption(.so_reuseaddr), value: 1)
    .childChannelInitializer { channel in
        channel.pipeline.configureHTTPServerPipeline().flatMap {
            channel.pipeline.addHandler(HTTPHandler(
                session: session, modelName: modelName, generationQueue: generationQueue,
                shutdown: serverShutdown))
        }
    }

let channel: Channel
do {
    channel = try await bootstrap.bind(host: "127.0.0.1", port: port).get()
} catch {
    // The model is loaded by now; a port that cannot be taken is the host's
    // limit, not the model's, and is named as such.
    exitStartup(.resource("cannot listen on 127.0.0.1:\(port): \(StartupFailure.describe(error))"))
}
// The first Ctrl-C or SIGTERM lets answers in flight end properly, the next
// one exits at once.
let signalQueue = DispatchQueue(label: "swiftlet.signals")
let signalSources = [SIGINT, SIGTERM].map { number in
    signal(number, SIG_IGN)
    let source = DispatchSource.makeSignalSource(signal: number, queue: signalQueue)
    source.setEventHandler { @Sendable in
        guard serverShutdown.begin() else { exit(1) }
        FileHandle.standardError.write(Data("shutting down\n".utf8))
        channel.close(promise: nil)
    }
    source.resume()
    return source
}
print("swiftlet-server listening on http://127.0.0.1:\(port)/v1 (model: \(modelName))")
try await channel.closeFuture.get()
guard await serverShutdown.drain(seconds: 5) else { exit(1) }
try await group.shutdownGracefully()
