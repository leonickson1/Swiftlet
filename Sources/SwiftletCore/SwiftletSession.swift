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

        /// General thinking-mode settings from the Qwen3.6 and Qwen4 model
        /// cards. Keep the session's loop guards and any caller overrides.
        package static func chat(thinking: Bool, qwen4: Bool, greedy: Bool) -> Self {
            if greedy { return .greedy }
            var o = Self()
            if thinking {
                o.temperature = 1
                o.topP = 0.95
                o.presencePenalty = qwen4 ? 0 : 1.5
            }
            return o
        }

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
    private let renderStructured: ([Message], [ToolSpec]?, Bool) throws -> [Int]
    private let thinkEnd: Int?
    package var supportsThinking: Bool { thinkEnd != nil }

    package func thinkingStream(enabled: Bool) -> ThinkingStream {
        ThinkingStream(enabled: enabled, bareTag: !usesThinkPrompt)
    }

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
        closedThinkBlock = thinkSwitch ? "<think></think>" : (usesThinkPrompt ? "<think>\n\n</think>\n\n" : "")
        let close = tokenizer.encode(text: "</think>")
        thinkEnd = (usesThinkPrompt || thinkSwitch) && close.count == 1 ? close[0] : nil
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
        renderStructured = { messages, tools, thinking in
            let context = thinking
                ? ["enable_thinking": true, "preserve_thinking": true]
                : ["enable_thinking": false]
            return try tokenizer.applyChatTemplate(
                messages: messages, tools: tools, additionalContext: context)
        }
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
        renderStructured: @escaping ([Message], [ToolSpec]?, Bool) throws -> [Int] = { _, _, _ in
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
        self.generator = TextGenerator(model: model)
        self.usesGPU = model is QwenMetalModel
        self.encodeText = encodeText
        self.decodeTokens = decodeTokens
        self.renderMessages = renderMessages
        self.renderStructured = renderStructured
        self.thinkEnd = usesThinkPrompt ? encodeText("</think>").first : nil
        if let tokenizerConfig {
            bans = Self.tokenBans(config: tokenizerConfig, eos: generator.eosTokens, encode: encodeText)
        } else {
            bans = (suppressedIds, suppressedIds)
        }
        self.usesThinkPrompt = usesThinkPrompt
        self.closedThinkBlock = usesThinkPrompt ? "<think>\n\n</think>\n\n" : ""
        self.generationCleanupHook = generationCleanupHook
    }

    private let bans: (plain: Set<Int>, withTools: Set<Int>)
    private let usesThinkPrompt: Bool
    /// The empty think block a continuation turn's generation prompt ends
    /// with, matching the template's reasoning-off rendering ("" for
    /// instruct-family templates).
    private let closedThinkBlock: String

    // Conversation cache: the decode state persists across turns, so a
    // follow-up message only needs its own turn prefilled — without this,
    // every follow-up reprocesses the entire conversation (which at ~1 s/token
    // on a phone reads as "stuck on ..."). Plain turns compare message
    // content because the template can drop old empty thinking blocks.
    private var convState = QwenCPUModel.DecodeState()
    private var lastMessages: [[String: String]] = []
    private var lastReplyText = ""
    private var statePrimed = false
    // Identical answers can hide different tool calls or reasoning. Reuse
    // these histories only on an exact prefix of the rendered token IDs.
    private var renderedPrefix: [Int] = []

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
        lastMessages = []
        lastReplyText = ""
        statePrimed = false
        renderedPrefix = []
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

    // MARK: - Cache statistics

    package struct CacheStats: Sendable {
        package enum FillState: String, Sendable {
            case unavailable, disabled, running, done, failed
        }

        package let configuredBudgetGB: Double
        package let budgetGB: Double
        package let residentExperts, totalExperts: Int
        package let hits, misses: Int
        package let fillState: FillState
        package let startupFilled: Int

        package var hitRate: Double {
            let lookups = Double(hits) + Double(misses)
            return lookups == 0 ? 0 : Double(hits) / lookups
        }
    }

    private var startupFillState: CacheStats.FillState = .disabled

    /// Decode mutates the cache on the generation queue without holding
    /// genLock. Queue behind it, then exclude pressure resizes just as a
    /// startup fill batch does. Only the copied counters leave the queue.
    package func cacheStats() async -> CacheStats {
        await withCheckedContinuation { continuation in
            generationQueue.async {
                let stats = self.genLock.withLock {
                    let cache = (self.model as? QwenMetalModel)?.expertCache
                    let layout = cache?.layout
                    let bytes = Double(cache?.budgetBytes ?? 0)
                    let gib = Double(1 << 30)
                    // Keep the requested decimal (e.g. 0.4) if it describes the
                    // installed cache. A failed resize leaves the old one in place.
                    let target = self.appliedCacheBudgetGB
                    let matches = bytes > 0 && bytes == (target * gib).rounded(.down)
                    return CacheStats(
                        configuredBudgetGB: self.cacheBudgetGB,
                        budgetGB: matches ? target : bytes / gib,
                        residentExperts: cache?.residentCount ?? 0,
                        totalExperts: layout.map { $0.layerCount * $0.expertCount } ?? 0,
                        hits: cache?.hits ?? 0, misses: cache?.misses ?? 0,
                        fillState: cache == nil ? .unavailable : self.startupFillState,
                        startupFilled: cache?.startupFilled ?? 0)
                }
                continuation.resume(returning: stats)
            }
        }
    }

    // MARK: - Startup cache fill

    /// Starts a background fill of the expert cache's free slots in container
    /// file order, so first turns stop paying cold expert reads. One small
    /// batch per generation-queue block: a request that arrives runs between
    /// batches, so the engine always wins, and the fill itself never evicts a
    /// resident expert (a full cache ends it). Filled blobs rank below every
    /// normally-used slot, so real traffic evicts them first. No-op on models
    /// without an expert cache. Call once, after init.
    public func startStartupCacheFill(batchExperts: Int = 8) {
        scheduleFillStep(cursor: ExpertCache.FillCursor(), batch: max(1, batchExperts))
    }

    private func scheduleFillStep(cursor: ExpertCache.FillCursor, batch: Int) {
        generationQueue.async { [weak self] in
            guard let self else { return }
            // A pressure resize replaces the cache object (idle resizes run
            // off this queue under genLock, so the lock also keeps a resize
            // out of a running batch). Re-resolving each step follows the
            // replacement; the cursor continues and residents are skipped.
            self.genLock.lock()
            guard let cache = (self.model as? QwenMetalModel)?.expertCache else {
                self.genLock.unlock()
                return
            }
            if self.startupFillState == .disabled {
                print("[SwiftletSession] startup cache fill: begins "
                      + "(batches of \(batch); engine requests take priority)")
            }
            let next: ExpertCache.FillCursor?
            do {
                next = try cache.startupFill(from: cursor, count: batch)
                self.startupFillState = next == nil ? .done : .running
            } catch {
                self.startupFillState = .failed
                self.genLock.unlock()
                print("[SwiftletSession] startup cache fill: stopped (\(error))")
                return
            }
            let filled = cache.startupFilled
            self.genLock.unlock()
            guard let next else {
                print("[SwiftletSession] startup cache fill: done (\(filled) blobs)")
                return
            }
            self.scheduleFillStep(cursor: next, batch: batch)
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

    /// If `messages` extends the conversation the model state already holds
    /// (same prior messages + our own last reply + one new user message),
    /// returns the tokens for just the new turn; nil means start clean.
    private func continuationIds(_ messages: [[String: String]]) -> [Int]? {
        guard statePrimed,
              messages.count == lastMessages.count + 2,
              let newUser = messages.last, newUser["role"] == "user",
              messages[messages.count - 2]["role"] == "assistant"
        else { return nil }
        for (a, b) in zip(lastMessages, messages)
        where a["role"] != b["role"] || a["content"] != b["content"] { return nil }
        let echoed = (messages[messages.count - 2]["content"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard echoed == lastReplyText.trimmingCharacters(in: .whitespacesAndNewlines)
        else { return nil }
        // The state ends right after our reply text (EOS is never fed to the
        // model). Close the assistant turn, open the new user turn, and match
        // the template's generation-prompt style: thinking-family templates
        // get the empty think block (reasoning off), instruct ones don't.
        let turn = "<|im_end|>\n<|im_start|>user\n" + (newUser["content"] ?? "")
            + "<|im_end|>\n<|im_start|>assistant\n" + closedThinkBlock
        return encodeText(turn)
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
    static func noRepeatNGramBanned(generated: ArraySlice<Int>, n: Int) -> Set<Int> {
        guard n >= 2, generated.count >= n else { return [] }
        let prefix = Array(generated.suffix(n - 1))
        let lastStart = generated.endIndex - (n - 1)   // exclusive: skips `prefix` itself
        var banned = Set<Int>()
        var i = generated.startIndex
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
                        generated: ArraySlice<Int>, seen: [Int: Int], banEOS: Bool, suppressedIds: Set<Int>,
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
    /// retain the original role/content API and its continuation logic.
    package enum ChatPrompt: Sendable {
        case text([[String: String]])
        case structured(messages: [Message], definitions: [ToolSpec]?, thinking: Bool = false)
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

                    let suffix: [Int]
                    let answerBans: Set<Int>
                    var closingTag: Int?
                    switch prompt {
                    case .text(let messages):
                        answerBans = self.bans.plain
                        if let delta = self.continuationIds(messages) {
                            suffix = delta
                        } else {
                            self.resetConversationState()
                            suffix = try self.freshPromptIds(messages)
                        }
                    case .structured(let messages, let definitions, let thinking):
                        answerBans = definitions?.isEmpty == false ? self.bans.withTools : self.bans.plain
                        if thinking {
                            guard let end = self.thinkEnd else { throw UnsupportedThinking() }
                            closingTag = end
                        }
                        let ids = try self.renderStructured(messages, definitions, thinking)
                        let prefix = self.renderedPrefix
                        if !prefix.isEmpty, self.convState.position == prefix.count,
                           ids.count > prefix.count, ids.starts(with: prefix) {
                            suffix = Array(ids.dropFirst(prefix.count))
                        } else {
                            self.resetConversationState()
                            suffix = ids
                        }
                    }
                    // Only the open block may emit </think>. Tool calls
                    // become available after it closes.
                    var suppressedIds = answerBans
                    if let closingTag {
                        suppressedIds = self.bans.plain
                        suppressedIds.remove(closingTag)
                    }
                    // Admission runs before any model call, so a rejection
                    // leaves the cached conversation exactly as the client
                    // last saw it. Keep it: a shorter retry can then continue
                    // instead of re-prefilling the whole conversation.
                    let admittedMaxNew: Int
                    do {
                        admittedMaxNew = try ContextWindow(
                            maximumTokens: self.model.contextCapacity
                        ).admittedMaxNew(
                            processedTokens: self.convState.position,
                            incomingTokens: suffix.count,
                            requestedMaxNew: maxNew
                        )
                    } catch {
                        terminalError = error
                        return
                    }

                    let start = Date()
                    var firstTokenAt: Date?
                    var generated: [Int] = []
                    var repetitionStart = 0
                    var generatedCounts: [Int: Int] = [:]
                    var samplerRNG = SamplerRNG(seed: options.seed)
                    var stopFilter = StopSequenceFilter(stopSequences: options.stopSequences)
                    var matchedTextStop = false
                    var prefillDone = start
                    var decodeSeconds = 0.0
                    var finishReason = GenerationFinishReason.length

                    do {
                        var logits = try self.model.step(
                            suffix, state: self.convState,
                            shouldCancel: { control.isCancelled }
                        )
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
                                logits, options: options, generated: generated[repetitionStart...],
                                seen: generatedCounts, banEOS: !eosAllowed,
                                suppressedIds: suppressedIds, rng: &samplerRNG
                            )
                            if self.generator.eosTokens.contains(best) {
                                finishReason = .stop
                                break
                            }

                            if firstTokenAt == nil { firstTokenAt = Date() }
                            generated.append(best)
                            if best == closingTag {
                                suppressedIds = answerBans
                                suppressedIds.insert(best)
                                // A result worked out in the reasoning must
                                // still be legal to repeat in the answer.
                                repetitionStart = generated.count
                                generatedCounts.removeAll(keepingCapacity: true)
                            } else {
                                generatedCounts[best, default: 0] += 1
                            }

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
                            logits = try self.model.step(
                                [best], state: self.convState,
                                shouldCancel: { control.isCancelled }
                            )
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

                    // EOS and length end with state exactly matching the text
                    // exposed to the caller. An arbitrary text stop may span
                    // already-fed token pieces, and cancellation can interrupt
                    // a prompt/token partway through, so neither is reusable
                    // without a real DecodeState snapshot/rollback facility.
                    let reusable = finishReason != .cancelled
                        && !matchedTextStop && !generated.isEmpty
                    if reusable {
                        switch prompt {
                        case .text(let messages):
                            self.lastMessages = messages
                            self.lastReplyText = stopFilter.output
                            self.statePrimed = true
                        case .structured:
                            // Re-encoding the same bytes can produce a different
                            // BPE sequence. Only reuse IDs the model actually saw.
                            self.renderedPrefix.append(contentsOf: suffix)
                            self.renderedPrefix.append(contentsOf: generated)
                        }
                    } else {
                        self.resetConversationState()
                    }

                    self.storeMetrics(Metrics(
                        promptTokens: suffix.count,
                        generatedTokens: generated.count,
                        timeToFirstToken: (firstTokenAt ?? prefillDone).timeIntervalSince(start),
                        tokensPerSecond: decodeSeconds > 0 ? Double(generated.count) / decodeSeconds : 0,
                        finishReason: finishReason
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
