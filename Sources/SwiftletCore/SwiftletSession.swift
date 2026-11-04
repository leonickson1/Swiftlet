import Foundation
import Tokenizers

/// High-level chat session for app integration: owns the model, tokenizer,
/// chat templating, and metrics, and streams text deltas. This is the API an
/// app embeds (Priv AI's engines expose the same AsyncStream shape).
public final class SwiftletSession: @unchecked Sendable {
    public struct Metrics: Sendable {
        public var promptTokens = 0
        public var generatedTokens = 0
        public var timeToFirstToken: TimeInterval = 0
        public var tokensPerSecond: Double = 0
        public var finishReason: GenerationFinishReason?
        /// Whether the cached conversation state served this request's
        /// prompt, and why or why not.
        public var prefixReuse = PrefixReuse()
    }

    /// The prefix-reuse decision for one request, kept in `Metrics` so a
    /// caller (or a contract test) can read it without parsing the log line.
    public struct PrefixReuse: Sendable, Equatable {
        /// Prompt tokens the cached state already covered. 0 means the whole
        /// prompt was prefilled, and `reason` says why.
        public var reusedTokens: Int
        /// Full diagnostic, including both follow counts and escaped stop
        /// text. Logs include the long form only with SWIFTLET_PREFIX_LOG=1.
        public var reason: String
        fileprivate var summaryReason: String
        /// The prompt matched the saved answer-start state rather than the
        /// live state, which may contain a differently rendered think block.
        public var restoredSnapshot: Bool
        public var reused: Bool { reusedTokens > 0 }
        public init(reusedTokens: Int = 0, reason: String = "", restoredSnapshot: Bool = false) {
            self.reusedTokens = reusedTokens
            self.reason = reason
            self.summaryReason = reason
            self.restoredSnapshot = restoredSnapshot
        }
    }

    /// Sampling settings. Defaults follow Qwen's recommendation for
    /// non-thinking chat on quantized checkpoints (temperature 0.7, top-p 0.8,
    /// top-k 20), plus a presence penalty so greedy-style verbatim repetition
    /// of earlier replies can't happen.
    public struct GenerationOptions: Sendable {
        public var temperature: Float = 0.7
        public var topK: Int = 20
        public var topP: Float = 0.8
        /// One-time logit penalty for any token already generated (Qwen's
        /// recommendation for quantized checkpoints).
        public var presencePenalty: Float = 1.5
        /// Additional penalty that grows with each repetition — this is what
        /// actually breaks degenerate loops that a one-time penalty can't.
        public var frequencyPenalty: Float = 0.5
        /// Blocks any token that would repeat an already-emitted n-gram of this
        /// length. This is the deterministic loop-breaker greedy decoding needs:
        /// pure argmax on a quantized checkpoint otherwise falls into verbatim
        /// repetition cycles (issue #13), and penalties alone are probabilistic.
        /// 0 disables it; 3 is the standard safe value (short legitimate repeats
        /// in code, like indentation or operators, stay allowed).
        public var noRepeatNGram: Int = 3
        /// EOS is banned until this many tokens exist, unless
        /// `earlyStopProbability` lets a confident stop through. Quantized
        /// models given a "be concise" system prompt put real probability on
        /// stopping after 1-2 tokens ("I can" <eos>); a minimum length makes
        /// that impossible.
        public var minNew: Int = 8
        /// Below `minNew`, EOS is still allowed once the reply has a token if
        /// the model gives stopping at least this probability. A complete
        /// short answer ("518", "Canberra", "Yes") puts 0.8 to 1.0 on stopping
        /// on Qwen3-Next-80B, Qwen4-35B and Qwen3.8-Flash-Next, while a curt
        /// non-answer ("Yes." to "Can you help me plan a trip?") puts about 0.3
        /// on it. Nil makes `minNew` a hard minimum.
        public var earlyStopProbability: Float? = 0.5
        /// Text sequences that end generation without being emitted. Potential
        /// prefixes are held across token boundaries, so split stop strings do
        /// not leak into a streamed response.
        public var stopSequences: [String] = []
        /// Seeds the sampler's randomness for this request. Nil (the default)
        /// keeps the system RNG; set, two generations with the same prompt,
        /// options and seed pick the same tokens. Only the sampler draw is
        /// seeded — everything else in the pick (penalties, the n-gram guard)
        /// is already a deterministic function of the history.
        public var seed: UInt64?
        public init() {}
        public static var greedy: GenerationOptions {
            var o = GenerationOptions()
            o.temperature = 0
            // Greedy means a deterministic pick, not "no loop protection". The
            // frequency penalty and the n-gram block are both deterministic
            // functions of the generated history, so the pick stays fully
            // reproducible while degenerate repetition loops are broken (issue
            // #13: temperature 0 code prompts collapsed into verbatim cycles).
            // Only the flat presence penalty is dropped, because it distorts the
            // legitimate repetition in code (indentation, keywords, operators).
            o.presencePenalty = 0
            o.frequencyPenalty = 0.5
            o.noRepeatNGram = 3
            return o
        }
    }

    public let modelDir: URL
    public let config: QwenConfig
    private let model: any InferenceModel
    private let generator: TextGenerator
    private let encodeText: (String) -> [Int]
    private let decodeTokens: ([Int]) -> String
    private let renderMessages: ([[String: String]]) throws -> [Int]
    private let renderTools: ([Message], [ToolSpec]?) throws -> [Int]
    private let generationCleanupHook: (() -> Void)?
    private let metricsLock = NSLock()
    private var _lastMetrics = Metrics()
    /// True when running on the Metal engine (vs the CPU reference fallback).
    public let usesGPU: Bool

    public var lastMetrics: Metrics {
        metricsLock.lock()
        defer { metricsLock.unlock() }
        return _lastMetrics
    }

    /// Loads tokenizer + model. Prefers the Metal streaming engine; falls back
    /// to the CPU reference if Metal is unavailable. `cacheBudgetGB` bounds the
    /// expert cache (keep small on iOS; jetsam is unforgiving).
    public init(modelDir: URL, retainAllLayers: Bool = false, cacheBudgetGB: Double = 2) async throws {
        self.modelDir = modelDir
        self.cacheBudgetGB = cacheBudgetGB
        self.appliedCacheBudgetGB = cacheBudgetGB
        print("[SwiftletSession] loading tokenizer...")
        let tokenizer = try await AutoTokenizer.from(modelFolder: modelDir)
        encodeText = { tokenizer.encode(text: $0) }
        decodeTokens = { tokenizer.decode(tokens: $0) }
        // Thinking-family templates (Qwen3.6) end the generation prompt with
        // "<think>\n"; instruct-family ones (Qwen3-Next-Instruct) don't.
        // Continuation turns must match, or the model sees think tags it was
        // never trained on and echoes chat markup into the reply.
        let probe = (try? tokenizer.applyChatTemplate(messages: [["role": "user", "content": "hi"]])) ?? []
        let thinkOpen = tokenizer.encode(text: "<think>\n")
        usesThinkPrompt = !thinkOpen.isEmpty && probe.count >= thinkOpen.count
            && Array(probe.suffix(thinkOpen.count)) == thinkOpen
        // Qwen4's template opens a bare "<think>" and closes it itself only
        // when rendered with enable_thinking=false (its "reasoning off").
        let thinkTag = tokenizer.encode(text: "<think>")
        let thinkSwitch = !usesThinkPrompt && !thinkTag.isEmpty && probe.count >= thinkTag.count
            && Array(probe.suffix(thinkTag.count)) == thinkTag
        generationCleanupHook = nil
        print("[SwiftletSession] tokenizer ok; building Metal model...")
        do {
            let gpu = try QwenMetalModel(modelDir: modelDir, cacheBudgetGB: cacheBudgetGB)
            model = gpu
            usesGPU = true
            print("[SwiftletSession] Metal model ready")
        } catch {
            // A .qpack container streams its experts through the Metal cache
            // and the CPU reader cannot serve it, so an impossible cache
            // budget (or any other Metal failure) must surface here instead
            // of producing a model that fails on its first step.
            let isContainer = FileManager.default.fileExists(
                atPath: modelDir.appendingPathComponent("packed_experts/layout.json").path
            )
            if isContainer { throw error }
            print("[SwiftletSession] Metal init FAILED (\(error)), falling back to CPU (heavy)")
            let cpu = try QwenCPUModel(modelDir: modelDir)
            cpu.retainAllLayers = retainAllLayers
            model = cpu
            usesGPU = false
        }
        config = model.config
        let modelType = config.modelType
        renderMessages = {
            try Self.renderChatTemplate($0, tokenizer: tokenizer, modelType: modelType, bareThinkTag: thinkSwitch)
        }
        renderTools = { messages, tools in
            try tokenizer.applyChatTemplate(
                messages: messages, tools: tools, additionalContext: ["enable_thinking": false])
        }
        assistantHeaderIds = Self.assistantHeaders.first { modelType.hasPrefix($0.key) }
            .map { tokenizer.encode(text: $0.value) } ?? []
        generator = TextGenerator(model: model)
        // When EOS is gated, greedy 80B can emit a marker such as
        // <|fim_middle|>. Keep blocking all added tokens except real
        // stops and, only for requests with tools, the two call tags.
        let tokCfgURL = modelDir.appendingPathComponent("tokenizer_config.json")
        bans = Self.tokenBans(config: try? Data(contentsOf: tokCfgURL),
                              eos: generator.eosTokens, encode: encodeText)
    }

    /// Both lists are immutable across requests. Qwen3-Next and Qwen4
    /// disagree on whether the tool delimiters are marked special.
    private static func tokenBans(
        config: Data?, eos: Set<Int>, encode: (String) -> [Int]
    ) -> (plain: Set<Int>, withTools: Set<Int>) {
        var banned = Set<Int>()
        var toolTags = Set<Int>()
        if let config,
           let cfg = try? JSONSerialization.jsonObject(with: config) as? [String: Any],
           let added = cfg["added_tokens_decoder"] as? [String: Any] {
            for (key, value) in added {
                guard let id = Int(key) else { continue }
                banned.insert(id)
                let content = (value as? [String: Any])?["content"] as? String
                if content == "<tool_call>" || content == "</tool_call>" {
                    toolTags.insert(id)
                }
            }
        }
        if banned.isEmpty {
            // No readable token config: fall back to banning the known-bad ones.
            for tag in ["<think>", "</think>", "<|im_start|>"] {
                let ids = encode(tag)
                if ids.count == 1 { banned.formUnion(ids) }
            }
        }
        banned.subtract(eos)
        return (banned, banned.subtracting(toolTags))
    }

    /// Dependency-injected construction for deterministic session-boundary
    /// tests. Production callers use the async model/tokenizer initializer.
    init(
        testingModel model: any InferenceModel,
        modelDir: URL,
        encodeText: @escaping (String) -> [Int],
        decodeTokens: @escaping ([Int]) -> String,
        renderMessages: @escaping ([[String: String]]) throws -> [Int],
        renderTools: @escaping ([Message], [ToolSpec]?) throws -> [Int] = { _, _ in
            throw TokenizerError.missingChatTemplate
        },
        suppressedIds: Set<Int> = [],
        tokenizerConfig: Data? = nil,
        usesThinkPrompt: Bool = false,
        generationCleanupHook: (() -> Void)? = nil,
        cacheBudgetGB: Double = 2
    ) {
        self.modelDir = modelDir
        self.cacheBudgetGB = cacheBudgetGB
        self.appliedCacheBudgetGB = cacheBudgetGB
        self.model = model
        self.config = model.config
        self.assistantHeaderIds = Self.assistantHeaders.first { model.config.modelType.hasPrefix($0.key) }
            .map { encodeText($0.value) } ?? []
        self.generator = TextGenerator(model: model)
        self.usesGPU = model is QwenMetalModel
        self.encodeText = encodeText
        self.decodeTokens = decodeTokens
        self.renderMessages = renderMessages
        self.renderTools = renderTools
        if let tokenizerConfig {
            bans = Self.tokenBans(config: tokenizerConfig, eos: generator.eosTokens, encode: encodeText)
        } else {
            bans = (suppressedIds, suppressedIds)
        }
        self.usesThinkPrompt = usesThinkPrompt
        self.generationCleanupHook = generationCleanupHook
    }

    private let bans: (plain: Set<Int>, withTools: Set<Int>)
    private let usesThinkPrompt: Bool
    // Architecture constants, encoded with this checkpoint's tokenizer: the
    // ids need not agree across Qwen3-Next and Qwen3.5/3.6 vocabularies.
    private static let assistantHeaders = [
        "qwen3_next": "<|im_start|>assistant\n",
        "qwen3_5": "<|im_start|>assistant\n",
        "qwen3_6": "<|im_start|>assistant\n",
    ]
    private let assistantHeaderIds: [Int]

    // Conversation cache: the decode state persists across turns, so a
    // follow-up message only needs its own turn prefilled — without this,
    // every follow-up reprocesses the entire conversation (which at ~1 s/token
    // on a phone reads as "stuck on ..."). Whether the incoming prompt extends
    // the cached conversation is decided on token ids: `fedIds` is written
    // where tokens are fed to the model and is the only description of the
    // state anyone consults (the record in colibri's kv_prefix.h). A prompt
    // that begins with exactly those ids prefills only its tail. Otherwise a
    // snapshot after the last assistant header can rewind past the think
    // block a template re-renders differently; its own fed-id record must
    // match in full. A miss against both states starts over.
    private var convState = QwenCPUModel.DecodeState()
    /// Token ids the current `convState` was built from, in position order.
    private var fedIds: [Int] = []
    /// Set when a step threw after it may have advanced the state, so the
    /// record no longer describes it; such a state is dropped, never reused.
    private var fedTainted = false
    private struct PromptSnapshot {
        let data: Data
        let ids: [Int]
    }
    private var promptSnapshot: PromptSnapshot?

    /// Off-switch for prefix reuse (`SWIFTLET_KV_PREFIX=0` in the environment
    /// sets it off at init): every turn is then a cold prefill. The B arm of
    /// the A/B that shows reuse changes nothing but the time. Safe to set from
    /// any thread; read once per request on the generation queue.
    public var prefixReuseEnabled: Bool {
        get { genLock.lock(); defer { genLock.unlock() }; return _prefixReuseEnabled }
        set { genLock.lock(); _prefixReuseEnabled = newValue; genLock.unlock() }
    }
    private var _prefixReuseEnabled =
        ProcessInfo.processInfo.environment["SWIFTLET_KV_PREFIX"] != "0"

    /// Drops the cached conversation (e.g. when the user starts a new chat).
    /// A generation in flight is cancelled first, then the reset is ordered
    /// behind it on the generation queue so it cannot replace DecodeState while
    /// the model is using it. The caller therefore waits for at most one
    /// model-safe boundary (a CPU step or Metal command buffer), not for the
    /// remainder of the interrupted reply.
    public func resetConversation() {
        genLock.lock()
        let active = activeControl
        genLock.unlock()
        active?.cancel()
        generationQueue.sync {
            resetConversationState()
        }
    }

    /// The queue-confined form used by streamChat itself.
    private func resetConversationState() {
        convState = QwenCPUModel.DecodeState()
        fedIds = []
        fedTainted = false
        promptSnapshot = nil
    }

    /// Test seam: the ids the cached state was built from. Read on the
    /// generation queue, so it is ordered behind any turn in flight.
    func cachedConversationIds() -> [Int] {
        generationQueue.sync { fedIds }
    }

    /// The one place tokens reach the model. The record is appended only
    /// after the step returns; a step that throws may have advanced the state
    /// partway (Metal observes cancellation between command buffers), so the
    /// record is marked tainted and the state is dropped at the end of the
    /// turn.
    private func feed(_ tokens: [Int], shouldCancel: () -> Bool) throws -> [Float] {
        do {
            let logits = try model.step(tokens, state: convState, shouldCancel: shouldCancel)
            fedIds += tokens
            return logits
        } catch {
            fedTainted = true
            throw error
        }
    }

    /// Only recognize a generation suffix whose complete token rendering
    /// matches: a header in user content must never become a snapshot seam.
    private func promptSnapshotBoundary(in prompt: [Int]) -> Int? {
        guard !assistantHeaderIds.isEmpty else { return nil }
        let opening = usesThinkPrompt
            ? encodeText("<think>\n") + encodeText("\n</think>\n\n") : []
        let trailer = assistantHeaderIds + opening
        guard prompt.count >= trailer.count,
              prompt.suffix(trailer.count).elementsEqual(trailer) else { return nil }
        return prompt.count - opening.count
    }

    /// Feed up through the assistant header, save that exact state and its
    /// record, then feed the thinking suffix. Instruct prompts end at the
    /// header, so their first stretch also supplies the generation logits.
    private func prefill(_ prompt: [Int], from start: Int, snapshotEnabled: Bool,
                         shouldCancel: () -> Bool) throws -> [Float] {
        guard snapshotEnabled, let persistable = model as? any PersistableInferenceModel,
              let boundary = promptSnapshotBoundary(in: prompt), boundary > start else {
            return try feed(Array(prompt[start...]), shouldCancel: shouldCancel)
        }
        var logits = try feed(Array(prompt[start..<boundary]), shouldCancel: shouldCancel)
        let data = try persistable.snapshot(of: convState)
        promptSnapshot = PromptSnapshot(data: data, ids: fedIds)
        if boundary < prompt.count {
            logits = try feed(Array(prompt[boundary...]), shouldCancel: shouldCancel)
        }
        return logits
    }

    // Memory-pressure shrink coordination: shrinkCache replaces the expert
    // cache object, so it must NEVER run while a decode step is using it
    // (the race garbles expert reads — on iOS this showed up as corrupted
    // replies whenever a memory warning landed mid-generation). The warning
    // handler only sets a flag; the decode thread applies it between tokens.
    private let genLock = NSLock()

    /// Cancellation owner of the request currently executing on
    /// `generationQueue`, so `resetConversation()` can interrupt it instead of
    /// waiting for it to run to completion. Guarded by `genLock`.
    private var activeControl: GenerationCancellation?

    private func setActiveControl(_ control: GenerationCancellation?) {
        genLock.lock()
        activeControl = control
        genLock.unlock()
    }
    private var generationActive = false
    /// The cache budget the decode thread must apply between tokens, when a
    /// pressure event landed mid-generation. Guarded by `genLock`; the
    /// latest event wins, so a normal that follows a queued warning cancels
    /// the shrink instead of tearing the cache down and rebuilding it.
    private var pendingBudgetGB: Double?
    /// Conversation state and the underlying model are both mutable. This is
    /// the session's single-flight boundary for every public streamChat call.
    private let generationQueue = DispatchQueue(
        label: "swiftlet.session.generation", qos: .userInitiated
    )

    /// The expert-cache budget this session was configured with (`--cache-gb`
    /// on the CLI and server), what a return to normal pressure restores.
    public let cacheBudgetGB: Double
    /// The budget the expert cache runs at now: `cacheBudgetGB`, or the
    /// pressure valve after a warning. Guarded by `genLock`.
    private var appliedCacheBudgetGB: Double
    /// What warning and critical pressure shrink the cache to; the cache
    /// refills lazily as generation continues.
    public static let pressureShrinkGB = 0.4

    public var currentCacheBudgetGB: Double {
        genLock.lock()
        defer { genLock.unlock() }
        return appliedCacheBudgetGB
    }

    /// The budget `level` asks for: the valve under pressure (never above
    /// the configured budget), the configured budget when pressure lifts.
    private func cacheBudget(for level: MemoryPressureLevel) -> Double {
        switch level {
        case .warning, .critical: return min(Self.pressureShrinkGB, cacheBudgetGB)
        case .normal: return cacheBudgetGB
        }
    }

    private func resizeExpertCache(toGB gb: Double) {
        (model as? ExpertCacheResizing)?.resizeExpertCache(toGB: gb)
    }

    /// Reacts to OS memory pressure: `.warning` and `.critical` free most of
    /// the expert cache (it refills lazily as generation continues), `.normal`
    /// restores the configured budget. A level whose target the cache already
    /// runs at does nothing -- rebuilding drops every resident expert. Safe
    /// to call from any thread; the zero-argument form is a warning, as the
    /// iOS host has always called it.
    public func handleMemoryPressure(_ level: MemoryPressureLevel = .warning) {
        let target = cacheBudget(for: level)
        genLock.lock()
        if generationActive {
            pendingBudgetGB = target == appliedCacheBudgetGB ? nil : target
            let queued = pendingBudgetGB != nil
            genLock.unlock()
            if queued {
                print("[SwiftletSession] memory pressure \(Self.describe(level)): cache budget "
                      + "\(Self.gb(target)) deferred to between tokens")
            } else {
                print("[SwiftletSession] memory pressure \(Self.describe(level)): nothing queued (cache already at its target)")
            }
            return
        }
        // Idle: resize under the lock, so a generation that arrives now waits
        // in beginGeneration() instead of stepping on a cache being replaced.
        defer { genLock.unlock() }
        guard target != appliedCacheBudgetGB else { return }
        appliedCacheBudgetGB = target
        resizeExpertCache(toGB: target)
        print("[SwiftletSession] memory pressure \(Self.describe(level)): cache budget "
              + "\(level == .normal ? "restored to" : "shrunk to") \(Self.gb(target)) (idle)")
    }

    private static func gb(_ value: Double) -> String {
        String(format: "%.2f GB", value)
    }

    private static func describe(_ level: MemoryPressureLevel) -> String {
        switch level {
        case .warning: return "warning"
        case .critical: return "critical"
        case .normal: return "normal"
        }
    }

    /// Applies a deferred pressure budget; called on the decode thread
    /// between model steps, when no step is in flight.
    private func applyPendingBudget() {
        genLock.lock()
        let gb = pendingBudgetGB
        pendingBudgetGB = nil
        if let gb { appliedCacheBudgetGB = gb }
        genLock.unlock()
        if let gb {
            resizeExpertCache(toGB: gb)
            print("[SwiftletSession] deferred cache budget applied: \(Self.gb(gb))")
        }
    }

    /// Wires this session to the OS memory-pressure source. The caller keeps
    /// the returned monitor alive for as long as the session serves.
    public func makeMemoryPressureMonitor(
        queue: DispatchQueue = DispatchQueue(label: "swiftlet.session.memory-pressure", qos: .utility)
    ) -> MemoryPressureMonitor {
        MemoryPressureMonitor(queue: queue) { [weak self] level in
            self?.handleMemoryPressure(level)
        }
    }

    private func beginGeneration() {
        genLock.lock()
        generationActive = true
        genLock.unlock()
    }

    /// Completes all shared lifecycle cleanup before the stream continuation
    /// is finished. Otherwise a waiting consumer can enqueue the next request
    /// while the preceding request still advertises stale active/shrink state.
    private func endGeneration() {
        // Keep advertising an active generation until every deferred shrink
        // has drained. A warning racing one shrink therefore queues another
        // pass instead of invoking shrinkCache concurrently.
        while true {
            genLock.lock()
            guard let gb = pendingBudgetGB else {
                generationActive = false
                genLock.unlock()
                break
            }
            pendingBudgetGB = nil
            appliedCacheBudgetGB = gb
            genLock.unlock()
            resizeExpertCache(toGB: gb)
            print("[SwiftletSession] deferred cache budget applied: \(Self.gb(gb))")
        }
        generationCleanupHook?()
    }

    /// Flash-Next's template also adds reasoning instructions to the system
    /// message. Closing the think block alone would leave them in the prompt.
    package static func renderChatTemplate(
        _ messages: [[String: String]], tokenizer: Tokenizer, modelType: String, bareThinkTag: Bool = false
    ) throws -> [Int] {
        if bareThinkTag || modelType.hasPrefix("qwen4_exp") {
            return try tokenizer.applyChatTemplate(
                messages: messages, tools: nil, additionalContext: ["enable_thinking": false])
        }
        return try tokenizer.applyChatTemplate(messages: messages)
    }

    /// Full prompt for a fresh conversation, with reasoning disabled: the
    /// Qwen3.6 template ends the generation prompt with "<think>\n", which
    /// makes the model reason in the open — and since the literal <think>
    /// never appears in the *output*, downstream filters can't catch it.
    /// Appending the rest of an empty think block reproduces the template's
    /// own enable_thinking=false rendering byte for byte.
    private func freshPromptIds(_ messages: [[String: String]]) throws -> [Int] {
        var ids = try renderMessages(messages)
        // Compare token ids, not decoded text — decode can normalize or skip
        // special tokens and silently defeat a string comparison.
        if usesThinkPrompt {
            let thinkOpen = encodeText("<think>\n")
            if ids.count >= thinkOpen.count, Array(ids.suffix(thinkOpen.count)) == thinkOpen {
                ids += encodeText("\n</think>\n\n")
            }
        }
        return ids
    }

    /// Prefer an exact live-record match, then an exact snapshot-record
    /// match. Each requires a nonempty suffix to supply generation logits.
    /// Partial matches cannot reconstruct the recurrent state.
    func prefixReuse(for prompt: [Int], enabled: Bool) -> PrefixReuse {
        let liveFollow = Self.followedTokens(fedIds, in: prompt)
        let snapshotFollow = Self.followedTokens(promptSnapshot?.ids ?? [], in: prompt)
        let stopped = max(liveFollow, snapshotFollow)
        let stopText = decodeTokens(Array(prompt[stopped..<min(stopped + 16, prompt.count)]))
        var decision = prefixReuseDecision(for: prompt, enabled: enabled)
        decision.reason += "; followed the live state for \(liveFollow), the snapshot for \(snapshotFollow), "
            + "stopped at \(String(reflecting: stopText))"
        return decision
    }

    private static func followedTokens(_ record: [Int], in prompt: [Int]) -> Int {
        var count = 0
        while count < min(record.count, prompt.count), record[count] == prompt[count] { count += 1 }
        return count
    }

    private func prefixReuseDecision(for prompt: [Int], enabled: Bool) -> PrefixReuse {
        guard enabled else {
            return PrefixReuse(reason: "disabled (SWIFTLET_KV_PREFIX=0 or prefixReuseEnabled = false)")
        }
        guard !fedIds.isEmpty else { return PrefixReuse(reason: "no cached state") }
        guard !fedTainted else { return PrefixReuse(reason: "cached state is tainted") }
        if fedIds.count < prompt.count, prompt.starts(with: fedIds) {
            return PrefixReuse(
                reusedTokens: fedIds.count,
                reason: "prompt extends the cached state by \(prompt.count - fedIds.count) tokens"
            )
        }
        if let snapshot = promptSnapshot, !snapshot.ids.isEmpty,
           snapshot.ids.count < prompt.count, prompt.starts(with: snapshot.ids) {
            return PrefixReuse(
                reusedTokens: snapshot.ids.count,
                reason: "prompt extends the assistant-header snapshot by \(prompt.count - snapshot.ids.count) tokens",
                restoredSnapshot: true
            )
        }
        guard fedIds.count < prompt.count else {
            return PrefixReuse(reason: "prompt (\(prompt.count) tokens) does not extend the "
                + "cached state (\(fedIds.count) tokens); no rewind")
        }
        if let i = fedIds.indices.first(where: { fedIds[$0] != prompt[$0] }) {
            return PrefixReuse(reason: "prompt diverges from the cached state at token \(i) "
                + "of \(fedIds.count) (cached \(fedIds[i]), prompt \(prompt[i]))")
        }
        return PrefixReuse(reason: "prompt does not extend either cached state")
    }

    /// Drops the replacement characters an incomplete trailing multi-byte
    /// sequence decodes to. Interior U+FFFD (a model genuinely emitting the
    /// replacement character) is preserved; only the unstable tail is held.
    /// Delegates to `StreamingText.stablePrefix` so the hold-back has one
    /// implementation instead of a second copy layered on the streaming path.
    static func trimIncompleteUTF8(_ s: String) -> String {
        StreamingText.stablePrefix(s)
    }

    /// Tokens that would complete an n-gram (length `n`) already emitted in
    /// `generated`. Banning them guarantees no verbatim n-gram — and therefore
    /// no verbatim repetition loop — can recur, which is the deterministic
    /// loop-breaker greedy decode needs (issue #13). Returns an empty set when
    /// `n` disables the guard or there is not yet a full n-gram of history.
    static func noRepeatNGramBanned(generated: [Int], n: Int) -> Set<Int> {
        guard n >= 2, generated.count >= n else { return [] }
        let prefix = Array(generated.suffix(n - 1))
        let lastStart = generated.count - (n - 1)   // exclusive: skips `prefix` itself
        var banned = Set<Int>()
        var i = 0
        while i < lastStart {
            if Array(generated[i..<i + (n - 1)]) == prefix {
                banned.insert(generated[i + (n - 1)])
            }
            i += 1
        }
        return banned
    }

    /// The sampler's randomness for one request: the system RNG by default, a
    /// SplitMix64 stream when the request supplied a seed. One instance lives
    /// for the whole generation, so each draw advances the seeded stream.
    struct SamplerRNG: RandomNumberGenerator {
        /// SplitMix64: tiny, well-distributed, and stable across releases —
        /// the same seed must pick the same tokens next month too.
        private var state: UInt64?
        init(seed: UInt64?) { state = seed }
        mutating func next() -> UInt64 {
            guard var s = state else {
                var system = SystemRandomNumberGenerator()
                return system.next()
            }
            s &+= 0x9E37_79B9_7F4A_7C15
            state = s
            var z = s
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
    }

    /// One sampled token. Presence penalty pushes down everything generated
    /// so far; top-k/top-p/temperature otherwise standard. `generated` is the
    /// ordered history, used only for the no-repeat-n-gram loop guard.
    /// `rng` is the request's randomness source (see `SamplerRNG`).
    /// The probability the model gives to stopping now, over the tokens it
    /// may actually produce (suppressed ids excluded, as in `sample`).
    func eosProbability(_ logitsIn: [Float], suppressing ids: Set<Int>? = nil) -> Float {
        var logits = logitsIn
        let vocab = min(config.vocabSize, logits.count)
        guard vocab > 0 else { return 0 }
        for t in ids ?? bans.plain where t >= 0 && t < vocab { logits[t] = -.infinity }
        var top = -Float.infinity
        for v in 0..<vocab where logits[v] > top { top = logits[v] }
        guard top.isFinite else { return 0 }
        var total: Float = 0
        for v in 0..<vocab { total += expf(logits[v] - top) }
        var eos: Float = 0
        for t in generator.eosTokens where t >= 0 && t < vocab { eos += expf(logits[t] - top) }
        return total > 0 ? eos / total : 0
    }

    private func sample(_ logitsIn: [Float], options: GenerationOptions,
                        generated: [Int], seen: [Int: Int], banEOS: Bool, suppressedIds: Set<Int>,
                        rng: inout SamplerRNG) -> Int {
        var logits = logitsIn
        let vocab = min(config.vocabSize, logits.count)
        for t in suppressedIds where t >= 0 && t < vocab { logits[t] = -.infinity }
        if banEOS {
            for t in generator.eosTokens where t >= 0 && t < vocab { logits[t] = -.infinity }
        }
        if options.presencePenalty != 0 || options.frequencyPenalty != 0 {
            for (t, n) in seen where t >= 0 && t < vocab {
                logits[t] -= options.presencePenalty + options.frequencyPenalty * Float(n)
            }
        }
        // Hard loop-breaker: forbid completing an n-gram that already occurred,
        // so no verbatim sequence can repeat (issue #13). Skipped when banning
        // would leave no finite candidate (e.g. every other token is already
        // suppressed or masked), so greedy/sampling cannot fall back to a
        // masked token or NaN probabilities.
        if options.noRepeatNGram >= 2 {
            let banned = Self.noRepeatNGramBanned(generated: generated, n: options.noRepeatNGram)
            if !banned.isEmpty,
               (0..<vocab).contains(where: { !banned.contains($0) && logits[$0].isFinite }) {
                for t in banned where t >= 0 && t < vocab { logits[t] = -.infinity }
            }
        }
        if options.temperature <= 0 {
            var best = 0
            for v in 1..<vocab where logits[v] > logits[best] { best = v }
            return best
        }
        // Partial top-k selection: fixed candidate set, replace the minimum.
        let k = max(1, min(options.topK, vocab))
        var cand: [Int] = Array(0..<k)
        var minPos = 0
        for i in 1..<k where logits[cand[i]] < logits[cand[minPos]] { minPos = i }
        for v in k..<vocab where logits[v] > logits[cand[minPos]] {
            cand[minPos] = v
            minPos = 0
            for i in 1..<k where logits[cand[i]] < logits[cand[minPos]] { minPos = i }
        }
        var top = cand.map { ($0, logits[$0]) }.sorted { $0.1 > $1.1 }
        var probs = top.map { expf(($0.1 - top[0].1) / options.temperature) }
        var sum = probs.reduce(0, +)
        if options.topP < 1 {
            var cum: Float = 0
            var cut = probs.count
            for i in 0..<probs.count {
                cum += probs[i] / sum
                if cum >= options.topP { cut = i + 1; break }
            }
            top = Array(top.prefix(cut))
            probs = Array(probs.prefix(cut))
            sum = probs.reduce(0, +)
        }
        var r = Float.random(in: 0..<1, using: &rng) * sum
        for i in 0..<probs.count {
            r -= probs[i]
            if r <= 0 { return top[i].0 }
        }
        return top[0].0
    }

    /// Applies the model's chat template to `messages` (role/content pairs,
    /// e.g. [["role": "user", "content": "hi"]]) and streams generated text
    /// deltas. Reasoning is disabled; the reply is the answer directly.
    /// Cancelling the consuming task, or the optional cancellation owner,
    /// stops generation at the next model-safe boundary.
    public func streamChat(
        messages: [[String: String]],
        maxNew: Int = 1024,
        options: GenerationOptions = GenerationOptions(),
        cancellation: GenerationCancellation? = nil
    ) -> AsyncThrowingStream<String, Swift.Error> {
        streamChat(prompt: .text(messages), maxNew: maxNew, options: options, cancellation: cancellation)
    }

    /// Keep the server's structured history inside the package. Plain callers
    /// retain the original role/content API.
    package enum ChatPrompt: Sendable {
        case text([[String: String]])
        case tools(messages: [Message], definitions: [ToolSpec]?)
    }

    package func streamChat(
        prompt: ChatPrompt, maxNew: Int, options: GenerationOptions,
        cancellation: GenerationCancellation? = nil
    ) -> AsyncThrowingStream<String, Swift.Error> {
        AsyncThrowingStream { continuation in
            let control = cancellation ?? GenerationCancellation()
            continuation.onTermination = { termination in
                if case .cancelled = termination { control.cancel() }
            }
            self.generationQueue.async {
                self.beginGeneration()
                self.setActiveControl(control)
                var terminalError: Swift.Error?
                defer {
                    self.setActiveControl(nil)
                    self.endGeneration()
                    if let terminalError {
                        continuation.finish(throwing: terminalError)
                    } else {
                        continuation.finish()
                    }
                }
                do {
                    // A server request can be cancelled while waiting behind
                    // another request on the serial generation queue. Observe
                    // that before consulting or mutating conversation state,
                    // and report a fresh result instead of stale metrics from
                    // the preceding request.
                    if control.isCancelled {
                        self.storeMetrics(Metrics(finishReason: .cancelled))
                        return
                    }

                    // The whole prompt, rendered the way a fresh conversation
                    // is, with or without tools; the cached state is compared
                    // against it on token ids, and only the tail past the
                    // match is fed.
                    let promptIds: [Int]
                    let suppressedIds: Set<Int>
                    switch prompt {
                    case .text(let messages):
                        suppressedIds = self.bans.plain
                        promptIds = try self.freshPromptIds(messages)
                    case .tools(let messages, let definitions):
                        suppressedIds = definitions?.isEmpty == false ? self.bans.withTools : self.bans.plain
                        promptIds = try self.renderTools(messages, definitions)
                    }
                    let reuseEnabled = self.prefixReuseEnabled
                    let reuse = self.prefixReuse(for: promptIds, enabled: reuseEnabled)
                    let suffixCount = promptIds.count - reuse.reusedTokens
                    let prefixReason = ProcessInfo.processInfo.environment["SWIFTLET_PREFIX_LOG"] == "1"
                        ? reuse.reason : reuse.summaryReason
                    print("[SwiftletSession] prefix: " + (reuse.reused
                        ? "reusing \(reuse.reusedTokens) of \(promptIds.count) prompt tokens (\(prefixReason))"
                        : "none, prefilling \(promptIds.count) tokens (\(prefixReason))"))
                    // Admission runs before any model call, so a rejection
                    // leaves the cached conversation exactly as the client
                    // last saw it. Keep it: a shorter retry can then continue
                    // instead of re-prefilling the whole conversation.
                    let admittedMaxNew: Int
                    do {
                        admittedMaxNew = try ContextWindow(
                            maximumTokens: self.model.contextCapacity
                        ).admittedMaxNew(
                            processedTokens: reuse.reusedTokens,
                            incomingTokens: suffixCount,
                            requestedMaxNew: maxNew
                        )
                    } catch {
                        terminalError = error
                        return
                    }

                    let start = Date()
                    // Restoring (or dropping) a state happens only once the
                    // request is admitted, so a rejected retry preserves both
                    // records and can still reuse the preceding conversation.
                    if reuse.restoredSnapshot, let snapshot = self.promptSnapshot,
                       let persistable = self.model as? any PersistableInferenceModel {
                        self.convState = try persistable.restoreState(from: snapshot.data)
                        self.fedIds = snapshot.ids
                        self.fedTainted = false
                    } else if !reuse.reused {
                        self.resetConversationState()
                    }

                    var firstTokenAt: Date?
                    var generated: [Int] = []
                    var generatedCounts: [Int: Int] = [:]
                    var samplerRNG = SamplerRNG(seed: options.seed)
                    var stopFilter = StopSequenceFilter(stopSequences: options.stopSequences)
                    var matchedTextStop = false
                    var prefillDone = start
                    var decodeSeconds = 0.0
                    var finishReason = GenerationFinishReason.length

                    do {
                        var logits = try self.prefill(promptIds, from: reuse.reusedTokens,
                                                     snapshotEnabled: reuseEnabled,
                                                     shouldCancel: { control.isCancelled })
                        prefillDone = Date()

                        for _ in 0..<admittedMaxNew {
                            try checkGenerationCancellation { control.isCancelled }
                            self.applyPendingBudget()
                            try checkGenerationCancellation { control.isCancelled }
                            // EOS is legal when the reply reads finished (ends
                            // at a sentence or line break) OR EOS is the model's
                            // top choice outright. `stopFilter.output` is only
                            // text already safe to expose; a possible stop
                            // prefix must not influence this punctuation gate.
                            let visible = stopFilter.output
                            let tail = visible.hasSuffix("\n") || {
                                guard let last = visible.trimmingCharacters(in: .whitespacesAndNewlines).last
                                else { return false }
                                return ".!?。！？".contains(last)
                            }()
                            let eosIsTop = { () -> Bool in
                                let vocab = min(self.config.vocabSize, logits.count)
                                var best = 0
                                for v in 1..<vocab where logits[v] > logits[best] { best = v }
                                return self.generator.eosTokens.contains(best)
                            }()
                            let eosAllowed: Bool
                            if generated.count >= options.minNew {
                                eosAllowed = tail || eosIsTop || generated.count >= 300
                            } else if let threshold = options.earlyStopProbability,
                                      !generated.isEmpty {
                                eosAllowed = self.eosProbability(logits, suppressing: suppressedIds) >= threshold
                            } else {
                                eosAllowed = false
                            }
                            let best = self.sample(
                                logits, options: options, generated: generated,
                                seen: generatedCounts, banEOS: !eosAllowed,
                                suppressedIds: suppressedIds, rng: &samplerRNG
                            )
                            if self.generator.eosTokens.contains(best) {
                                finishReason = .stop
                                break
                            }

                            if firstTokenAt == nil { firstTokenAt = Date() }
                            generated.append(best)
                            generatedCounts[best, default: 0] += 1

                            // Decode cumulatively so a stop can cross arbitrary
                            // token boundaries. The filter also owns the UTF-8
                            // and potential-stop-prefix hold-back.
                            let update = stopFilter.consume(
                                decoded: self.decodeTokens(generated)
                            )
                            guard update.isConsistent else {
                                throw GenerationInterruption.invalidTextStream
                            }
                            try checkGenerationCancellation { control.isCancelled }
                            if let delta = update.delta,
                               case .terminated = continuation.yield(delta) {
                                control.cancel()
                            }
                            if control.isCancelled {
                                finishReason = .cancelled
                                break
                            }
                            if update.didStop {
                                matchedTextStop = true
                                finishReason = .stop
                                break
                            }

                            let t0 = Date()
                            logits = try self.feed([best], shouldCancel: { control.isCancelled })
                            decodeSeconds += -t0.timeIntervalSinceNow
                        }
                    } catch GenerationInterruption.cancelled {
                        finishReason = .cancelled
                    }

                    if control.isCancelled { finishReason = .cancelled }
                    // On EOS/length, inspect the final raw scalar stream before
                    // releasing held text. This both flushes a non-matching
                    // prefix/U+FFFD and catches a stop that itself ends in the
                    // now-terminal U+FFFD. Cancellation and prior matches do
                    // not release anything further.
                    if finishReason != .cancelled, !matchedTextStop {
                        let finalUpdate = stopFilter.finishUpdate(
                            decoded: self.decodeTokens(generated)
                        )
                        guard finalUpdate.isConsistent else {
                            throw GenerationInterruption.invalidTextStream
                        }
                        if finalUpdate.didStop {
                            matchedTextStop = true
                            finishReason = .stop
                        }
                        if let rest = finalUpdate.delta,
                           case .terminated = continuation.yield(rest) {
                            finishReason = .cancelled
                        }
                    }
                    // Cancellation can race the final EOS/length flush. Make
                    // the reuse decision only after one last observation so a
                    // turn cancelled during delivery cannot prime mismatched
                    // conversation state. Cancellation after this check is
                    // linearized as occurring after generation completed.
                    if control.isCancelled { finishReason = .cancelled }
                    print("[SwiftletSession] stop: \(finishReason.rawValue) after \(generated.count) tokens")

                    // The record is exact for everything that was fed, so EOS,
                    // length and a text stop all leave a state the next prompt
                    // can be compared against (it either extends those ids or
                    // it does not; a stop that spans fed pieces simply never
                    // matches). Only a step that threw partway — a cancellation
                    // observed inside a Metal step — leaves a state the record
                    // cannot vouch for; that one is dropped here.
                    if self.fedTainted { self.resetConversationState() }

                    self.storeMetrics(Metrics(
                        promptTokens: suffixCount,
                        generatedTokens: generated.count,
                        timeToFirstToken: (firstTokenAt ?? prefillDone).timeIntervalSince(start),
                        tokensPerSecond: decodeSeconds > 0 ? Double(generated.count) / decodeSeconds : 0,
                        finishReason: finishReason,
                        prefixReuse: reuse
                    ))
                } catch {
                    self.resetConversationState()
                    terminalError = error
                }
            }
        }
    }

    private func storeMetrics(_ metrics: Metrics) {
        metricsLock.lock()
        _lastMetrics = metrics
        metricsLock.unlock()
    }
}
