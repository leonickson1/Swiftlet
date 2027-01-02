import Foundation
import SwiftletCore
import Tokenizers

func gib(_ bytes: Int) -> String { String(format: "%.2f GiB", Double(bytes) / Double(1 << 30)) }
func mib(_ bytes: Int) -> String { String(format: "%.1f MiB", Double(bytes) / Double(1 << 20)) }

/// S3a whole-run totals plus S3b phase/timeline folds. Encode-side cost is
/// exact per phase; wait/GPU cost is only available per command-buffer label
/// because one buffer can span several phases.
private struct MetalStepAggregate {
    var steps = 0
    var commandBuffersCommitted = 0
    var blockingWaits = 0
    var blockingWaitSeconds = 0.0
    var computeDispatchesEncoded = 0
    var commandBufferErrors = 0
    var gpuExecutionSeconds = 0.0
    var gpuTimedCommandBuffers = 0
    var gpuUntimedCommandBuffers = 0
    var phaseDispatches: [QwenMetalModel.StepPhase: Int] = [:]
    var phaseEncodeSeconds: [QwenMetalModel.StepPhase: Double] = [:]
    /// Per-phase GPU seconds; non-nil only when the device measured them
    /// (dispatch-boundary counters — see QwenMetalModel.PhaseGpuSplitSupport).
    var phaseGpuSeconds: [QwenMetalModel.StepPhase: Double]?
    var bufferCounts: [String: Int] = [:]
    var bufferWaitSeconds: [String: Double] = [:]
    var bufferGpuSeconds: [String: Double] = [:]
    var bufferGpuTimed: [String: Int] = [:]
    /// S3c: wall/encode/gap totals plus the gap sub-attribution.
    var stepWallSeconds = 0.0
    var encodeSeconds = 0.0
    var cpuGapSeconds = 0.0
    var gapEmbedding = 0.0
    var gapEmbeddingLookups = 0
    var gapRouter = 0.0
    var gapExpertFetch = 0.0
    var gapExpertHits = 0
    var gapExpertMisses = 0
    var gapKVMirror = 0.0
    var gapCommandBufferSetup = 0.0
    var gapCommit = 0.0
    var gapLogitsReadback = 0.0
    var gapOther = 0.0

    mutating func add(_ metrics: QwenMetalModel.StepMetrics) {
        steps += 1
        stepWallSeconds += metrics.stepWallSeconds
        encodeSeconds += metrics.encodeSeconds
        cpuGapSeconds += metrics.cpuGapSeconds
        gapEmbedding += metrics.cpuGap.embeddingSeconds
        gapEmbeddingLookups += metrics.cpuGap.embeddingLookups
        gapRouter += metrics.cpuGap.routerSeconds
        gapExpertFetch += metrics.cpuGap.expertFetchSeconds
        gapExpertHits += metrics.cpuGap.expertFetchHits
        gapExpertMisses += metrics.cpuGap.expertFetchMisses
        gapKVMirror += metrics.cpuGap.kvMirrorSeconds
        gapCommandBufferSetup += metrics.cpuGap.commandBufferSetupSeconds
        gapCommit += metrics.cpuGap.commitSeconds
        gapLogitsReadback += metrics.cpuGap.logitsReadbackSeconds
        gapOther += metrics.cpuGapOtherSeconds
        commandBuffersCommitted += metrics.commandBuffersCommitted
        blockingWaits += metrics.blockingWaits
        blockingWaitSeconds += metrics.blockingWaitSeconds
        computeDispatchesEncoded += metrics.computeDispatchesEncoded
        commandBufferErrors += metrics.commandBufferErrors
        gpuExecutionSeconds += metrics.gpuExecutionSeconds
        gpuTimedCommandBuffers += metrics.gpuTimedCommandBuffers
        gpuUntimedCommandBuffers += metrics.gpuUntimedCommandBuffers
        for (phase, n) in metrics.phaseDispatchesEncoded {
            phaseDispatches[phase, default: 0] += n
        }
        for (phase, s) in metrics.phaseEncodeSeconds {
            phaseEncodeSeconds[phase, default: 0] += s
        }
        if let measured = metrics.phaseGpuSeconds {
            var merged = phaseGpuSeconds ?? [:]
            for (phase, s) in measured { merged[phase, default: 0] += s }
            phaseGpuSeconds = merged
        }
        for sample in metrics.commandBufferTimeline {
            let label = sample.phases.map(\.rawValue).joined(separator: "+")
            bufferCounts[label, default: 0] += 1
            bufferWaitSeconds[label, default: 0] += sample.waitSeconds
            if let gpu = sample.gpuSeconds {
                bufferGpuSeconds[label, default: 0] += gpu
                bufferGpuTimed[label, default: 0] += 1
            }
        }
    }
}

/// S3b stderr lines: exact encode-side phase split, then wait/GPU folded by
/// command-buffer label (the honest granularity for those two costs).
private func phaseSummaryLines(_ prefix: String, _ agg: MetalStepAggregate) -> [String] {
    var lines: [String] = []
    let phases = QwenMetalModel.StepPhase.allCases.filter {
        agg.phaseDispatches[$0, default: 0] > 0 || agg.phaseEncodeSeconds[$0, default: 0] > 0
    }
    if !phases.isEmpty {
        let cells = phases.map { phase -> String in
            var cell = "\(phase.rawValue) enc="
                + String(format: "%.3fs", agg.phaseEncodeSeconds[phase, default: 0])
                + " disp=\(agg.phaseDispatches[phase, default: 0])"
            if let gpu = agg.phaseGpuSeconds {
                cell += String(format: " gpu=%.3fs", gpu[phase, default: 0])
            }
            return cell
        }
        lines.append("\(prefix) S3b encode phases: " + cells.joined(separator: " | "))
    }
    if !agg.bufferCounts.isEmpty {
        let cells = agg.bufferCounts.keys.sorted().map { label -> String in
            let timed = agg.bufferGpuTimed[label, default: 0]
            let gpu = timed > 0
                ? String(format: "%.3fs/%d timed", agg.bufferGpuSeconds[label, default: 0], timed)
                : "n/a"
            return "\(label) cb=\(agg.bufferCounts[label, default: 0])"
                + String(format: " wait=%.3fs", agg.bufferWaitSeconds[label, default: 0])
                + " gpu=\(gpu)"
        }
        lines.append("\(prefix) S3b buffers: " + cells.joined(separator: " | "))
    }
    if agg.steps > 0 {
        lines.append(String(format:
            "%@ S3c cpu-gap: wall=%.3fs wait=%.3fs encode=%.3fs gap=%.3fs | "
            + "embedding=%.3fs/%d | router=%.3fs | fetch=%.3fs/%d hit/%d miss | "
            + "kvMirror=%.3fs | cbSetup=%.3fs | commit=%.3fs | logits=%.3fs | other=%.3fs",
            prefix, agg.stepWallSeconds, agg.blockingWaitSeconds, agg.encodeSeconds,
            agg.cpuGapSeconds, agg.gapEmbedding, agg.gapEmbeddingLookups, agg.gapRouter,
            agg.gapExpertFetch, agg.gapExpertHits, agg.gapExpertMisses, agg.gapKVMirror,
            agg.gapCommandBufferSetup, agg.gapCommit, agg.gapLogitsReadback, agg.gapOther))
    }
    return lines
}

private func gpuTimingSummary(
    seconds: Double, timed: Int, untimed: Int
) -> String {
    timed > 0
        ? String(format: "%.3fs/%d timed/%d n/a", seconds, timed, untimed)
        : "n/a/\(untimed)cb"
}

func runInfo(_ modelKey: String, json: Bool = false) throws {
    guard let cfg = try ModelInfo.resolve(modelKey) else {
        let message = "unknown model \(modelKey); known: \(ArchConfig.known.keys.sorted().joined(separator: ", "))"
        if json {
            FileHandle.standardError.write(Data("\(message)\n".utf8))
        } else {
            print(message)
        }
        exit(1)
    }
    let info = ModelInfo(config: cfg)
    print(json ? try info.jsonReport() : info.report)
}

/// Teacher-forcing comparison of the CPU reference against an mlx-generated
/// fixture file (scripts/gen_fixtures.py or scripts/gen_real_fixture.py).
func runVerify(modelDir: String, fixturesPath: String) throws {
    let start = Date()
    let fixtures = try SafetensorsFile(url: URL(fileURLWithPath: fixturesPath))
    let model = try QwenCPUModel(modelDir: URL(fileURLWithPath: modelDir))
    let tokens = try fixtures.ints("input_ids")
    print("model: \(modelDir)")
    print("tokens (\(tokens.count)): \(tokens)")

    let caps = try model.forward(tokens: tokens)

    func report(_ name: String, _ ours: [Float]) throws {
        guard fixtures.tensors[name] != nil else { return }
        let ref = try fixtures.floats(name)
        var maxDiff: Float = 0
        for i in 0..<min(ours.count, ref.count) { maxDiff = max(maxDiff, abs(ours[i] - ref[i])) }
        print(String(format: "  %-12@ maxAbsDiff %.3e", name as NSString, maxDiff))
    }

    try report("embed", caps.embed)
    for i in 0..<model.config.numHiddenLayers {
        let name = String(format: "layer_%02d", i)
        guard fixtures.tensors[name] != nil else { continue }
        try report(name, caps.layerOutputs[i])
    }

    // Layer-LOCAL check: run each layer from the REFERENCE input so upstream
    // drift can't pile up — this is what localizes a divergence to one layer.
    print("  --- layer-local (input from fixture) ---")
    for i in 0..<model.config.numHiddenLayers {
        let inName = i == 0 ? "embed" : String(format: "layer_%02d", i - 1)
        let outName = String(format: "layer_%02d", i)
        guard fixtures.tensors[inName] != nil, fixtures.tensors[outName] != nil else { continue }
        let refIn = try fixtures.floats(inName)
        let localOut = try model.layerForward(refIn, S: tokens.count, layerIndex: i)
        let refOut = try fixtures.floats(outName)
        var maxDiff: Float = 0
        var maxPos = 0
        for j in 0..<min(localOut.count, refOut.count) {
            let d = abs(localOut[j] - refOut[j])
            if d > maxDiff { maxDiff = d; maxPos = j / model.config.hiddenSize }
        }
        let kind = model.config.isLinearLayer(i) ? "delta" : "attn "
        print(String(format: "  local layer_%02d [%@] maxAbsDiff %.3e (worst at pos %d)", i, kind as NSString, maxDiff, maxPos))
    }
    try report("final_norm", caps.finalNorm)
    if fixtures.tensors["logits"] != nil {
        try report("logits", caps.logits)
    }
    if fixtures.tensors["logits_last"] != nil {
        let V = model.config.vocabSize
        let last = Array(caps.logits[(tokens.count - 1) * V..<tokens.count * V])
        try report("logits_last", last)
    }
    print("  greedy: \(caps.greedy)")

    let manifestPath = fixturesPath.replacingOccurrences(of: ".safetensors", with: ".json")
    if let data = FileManager.default.contents(atPath: manifestPath),
       let manifest = try JSONSerialization.jsonObject(with: data) as? [String: Any],
       let expected = manifest["greedy_next_tokens"] as? [Int] {
        print("  reference: \(expected)")
        print(caps.greedy == expected ? "  GREEDY MATCH" : "  GREEDY MISMATCH")
    }
    print(String(format: "  (%.1fs)", -start.timeIntervalSinceNow))
}

/// The model `generate` runs: Metal with --gpu (experts stream through the
/// bounded cache on a .qpack container), the CPU reference otherwise.
func loadInferenceModel(_ url: URL) throws -> any InferenceModel {
    if CommandLine.arguments.contains("--gpu") {
        // Metal runtime: weights stay quantized; experts stream via the
        // bounded cache (--cache-gb) when the model is a .qpack container.
        let cacheGB = numericFlag("--cache-gb", default: 8, in: cacheGBRange)
        let metal = try QwenMetalModel(modelDir: url, cacheBudgetGB: cacheGB)
        // S1b prefill schedule knob: --prefill-chunk N sets the layer-major
        // chunk size; 0 restores the legacy token-major schedule (A/B runs).
        // Default (flag absent) is the model's layer-major default.
        if CommandLine.arguments.contains("--prefill-chunk") {
            let chunk = numericFlag("--prefill-chunk", default: 0, in: 0...Int.max)
            metal.prefillMode = chunk == 0 ? .tokenMajor : .layerMajor(chunkTokens: chunk)
        }
        // --no-page-cache: expert misses read past the kernel's file cache, so
        // every miss is a device read (experiment control, CACHE_SUITE.md).
        if CommandLine.arguments.contains("--no-page-cache") {
            guard let cache = metal.expertCache else {
                FileHandle.standardError.write(Data("--no-page-cache needs a .qpack container\n".utf8))
                exit(2)
            }
            cache.bypassPageCache = true
            FileHandle.standardError.write(Data("expert reads bypass the page cache (F_NOCACHE)\n".utf8))
        }
        // --cache-policy lfu|lru: the expert cache's eviction rule
        // (docs/CACHE_SUITE.md); lru is the default.
        if let name = flagValue(CommandLine.arguments, "--cache-policy") {
            guard let policy = ExpertCache.EvictionPolicy(rawValue: name), let cache = metal.expertCache else {
                FileHandle.standardError.write(Data("--cache-policy takes lfu or lru, on a .qpack container\n".utf8))
                exit(2)
            }
            cache.policy = policy
        }
        // Always stated, so a log says which policy produced it (the default
        // changed from lfu to lru; scripts/cache_suite_report.py reads this).
        if let cache = metal.expertCache {
            FileHandle.standardError.write(Data("expert cache policy: \(cache.policy.rawValue)\n".utf8))
        }
        // --lookahead measure|prefetch: score the next layer's router on each
        // layer's MoE input; prefetch also reads the guessed experts in the
        // background (experimental). --lookahead-width N guesses N experts.
        if let name = flagValue(CommandLine.arguments, "--lookahead") {
            guard let mode = QwenMetalModel.Lookahead(rawValue: name), metal.expertCache != nil else {
                FileHandle.standardError.write(Data("--lookahead takes off, measure or prefetch, on a .qpack container\n".utf8))
                exit(2)
            }
            metal.lookahead = mode
            metal.lookaheadWidth = numericFlag("--lookahead-width", default: metal.lookaheadWidth, in: 1...Int.max)
            FileHandle.standardError.write(Data("router lookahead: \(mode.rawValue)\n".utf8))
        }
        // S3b follow-up: what the device's counters can actually sample, and
        // whether the per-phase GPU split is measured or honestly absent.
        let split: String
        switch metal.phaseGpuSplitSupport {
        case .dispatchBoundaryCounters:
            split = "per-phase GPU split: measured (dispatch-boundary counters)"
        case .unsupported(let reason):
            split = "per-phase GPU split: unsupported (\(reason))"
        }
        FileHandle.standardError.write(Data(
            "S3b counters: \(metal.counterSamplingSupport.summary)\n\(split)\n".utf8))
        return metal
    } else {
        let cpu = try QwenCPUModel(modelDir: url)
        // --lazy: ~3 GB peak instead of ~10-14 GB, at the cost of re-dequantizing
        // dense weights per step. Kind to machines that are doing other work.
        cpu.retainAllLayers = !CommandLine.arguments.contains("--lazy")
        return cpu
    }
}

/// End-to-end text generation on the CPU reference runtime.
func runGenerate(modelDir: String, prompt: String, maxNew: Int, chat: Bool, rawIds: [Int]?) async throws {
    let url = URL(fileURLWithPath: modelDir)
    let loadStatePath = flagValue(CommandLine.arguments, "--load-state")
    let saveStatePath = flagValue(CommandLine.arguments, "--save-state")
    // A resumed sequence is continued with raw tokens; applying the chat
    // template would wrap the continuation in a new turn (docs/STATE_FORMAT.md).
    if chat, loadStatePath != nil { throw CLIError.chatWithLoadedState }
    FileHandle.standardError.write(Data("loading tokenizer + model...\n".utf8))
    let tokenizer: Tokenizer? = rawIds == nil ? try await AutoTokenizer.from(modelFolder: url) : nil
    let model = try loadInferenceModel(url)
    // Refuse before generating, not after it: this state could not be written.
    if saveStatePath != nil { try ConversationState.requireRepresentable(model.config) }

    var ids: [Int]
    if let rawIds {
        ids = rawIds
    } else if chat {
        ids = try tokenizer!.applyChatTemplate(messages: [["role": "user", "content": prompt]])
    } else {
        ids = tokenizer!.encode(text: prompt)
    }

    let eos = TextGenerator.eosTokenIds(modelDir: url)

    // --load-state resumes a saved state; --prompt/--ids are then the
    // continuation of that sequence (raw tokens, no template). The snapshot
    // holds state, not the pending logits, so at least one token is needed.
    let state: QwenCPUModel.DecodeState
    if let loadStatePath {
        guard let persistable = model as? any PersistableInferenceModel else {
            throw CLIError.statePersistenceUnavailable
        }
        let data = try Data(contentsOf: URL(fileURLWithPath: loadStatePath))
        let info = try ConversationState.info(of: data)
        state = try persistable.restoreState(from: data)
        FileHandle.standardError.write(Data((
            "loaded state: \(loadStatePath) (\(data.count) bytes, position \(state.position), "
            + "written at capacity \(info.writerContextCapacity); this engine's capacity \(model.contextCapacity))\n"
        ).utf8))
    } else {
        state = QwenCPUModel.DecodeState()
    }
    guard !ids.isEmpty else { throw CLIError.emptyPrompt }

    // Same admission as TextGenerator/SwiftletSession: the model rejects an
    // oversized prompt itself, but the output request must be clamped here or
    // the loop below runs into the context limit mid-reply and throws. A
    // loaded state has already consumed `state.position` tokens of the window.
    let admittedMaxNew = try ContextWindow(maximumTokens: model.contextCapacity)
        .admittedMaxNew(processedTokens: state.position, incomingTokens: ids.count, requestedMaxNew: maxNew)

    // --trace-steps <file>: one JSON line per step with timing, expert fetch
    // tiers and routing (docs/CACHE_AB.md). Needs --gpu on a .qpack container.
    var tracer: StepTracer?
    if let tracePath = flagValue(CommandLine.arguments, "--trace-steps") {
        if let metal = model as? QwenMetalModel {
            tracer = try StepTracer(
                path: tracePath, model: metal, modelDir: modelDir,
                promptTokens: ids.count, maxNew: admittedMaxNew)
        }
        if tracer == nil {
            FileHandle.standardError.write(Data(
                "--trace-steps needs --gpu and a .qpack container; not tracing\n".utf8))
        }
    }

    let prefillStart = Date()
    var logits = try model.step(ids, state: state)
    let prefillSecs = -prefillStart.timeIntervalSinceNow
    if let metal = model as? QwenMetalModel {
        tracer?.record(kind: "prefill", step: 0, token: nil, tokens: ids.count, metrics: metal.lastStepMetrics)
    }
    if let metal = model as? QwenMetalModel {
        let m = metal.lastStepMetrics
        let gpu = gpuTimingSummary(
            seconds: m.gpuExecutionSeconds,
            timed: m.gpuTimedCommandBuffers,
            untimed: m.gpuUntimedCommandBuffers
        )
        let line = String(format:
            "prefill S3a: %d tok wall=%.3fs wait=%.3fs/%d cb=%d err=%d dispatch=%d lm=%d skip=%d",
            ids.count, m.stepWallSeconds, m.blockingWaitSeconds, m.blockingWaits,
            m.commandBuffersCommitted, m.commandBufferErrors, m.computeDispatchesEncoded,
            m.logitProjections, m.avoidedLogitProjections
        ) + " gpu=\(gpu)\n"
        FileHandle.standardError.write(Data(line.utf8))
        var prefillAgg = MetalStepAggregate()
        prefillAgg.add(m)
        for extra in phaseSummaryLines("prefill", prefillAgg) {
            FileHandle.standardError.write(Data((extra + "\n").utf8))
        }
    } else {
        FileHandle.standardError.write(Data(String(
            format: "prefill: %d tokens in %.1fs\n", ids.count, prefillSecs
        ).utf8))
    }

    var generated: [Int] = []
    var printed = ""
    var decodeMetal = MetalStepAggregate()
    // S3c: the CLI's own per-token work sits in the bench's "wall" too;
    // report it beside the model's gap so the two are never confused.
    var cliArgmaxSeconds = 0.0
    var cliDetokenizeSeconds = 0.0
    let decodeStart = Date()
    for _ in 0..<admittedMaxNew {
        let argmaxStart = ProcessInfo.processInfo.systemUptime
        var best = 0
        for v in 1..<model.config.vocabSize where logits[v] > logits[best] { best = v }
        cliArgmaxSeconds += ProcessInfo.processInfo.systemUptime - argmaxStart
        if eos.contains(best) { break }
        generated.append(best)
        let detokStart = ProcessInfo.processInfo.systemUptime
        if let tokenizer {
            // Reprint only the stable delta so multi-byte tokens render
            // correctly; StreamingText holds back incomplete characters.
            let text = tokenizer.decode(tokens: generated)
            if let (delta, newPrinted) = StreamingText.delta(printed: printed, decoded: text) {
                print(delta, terminator: "")
                fflush(stdout)
                printed = newPrinted
            }
        } else {
            print(best, terminator: " ")
            fflush(stdout)
        }
        cliDetokenizeSeconds += ProcessInfo.processInfo.systemUptime - detokStart
        logits = try model.step([best], state: state)
        if let metal = model as? QwenMetalModel {
            decodeMetal.add(metal.lastStepMetrics)
            tracer?.record(kind: "decode", step: generated.count, token: best, tokens: 1, metrics: metal.lastStepMetrics)
        }
    }
    let decodeSecs = -decodeStart.timeIntervalSinceNow
    tracer?.finish(generated: generated.count, decodeSeconds: decodeSecs)
    if let tokenizer,
       let rest = StreamingText.finalDelta(printed: printed, decoded: tokenizer.decode(tokens: generated)) {
        print(rest, terminator: "")
    }
    print("")
    FileHandle.standardError.write(Data(String(
        format: "decode: %d tokens in %.1fs (%.2f tok/s)\n",
        generated.count, decodeSecs, Double(generated.count) / max(decodeSecs, 0.001)
    ).utf8))
    // Raw ids, so a resumed run (--load-state --ids ...) can be compared
    // token for token against an uninterrupted one.
    FileHandle.standardError.write(Data(
        "generated ids: \(generated.map(String.init).joined(separator: ","))\n".utf8))
    if model is QwenMetalModel {
        let gpu = gpuTimingSummary(
            seconds: decodeMetal.gpuExecutionSeconds,
            timed: decodeMetal.gpuTimedCommandBuffers,
            untimed: decodeMetal.gpuUntimedCommandBuffers
        )
        let line = String(format:
            "decode Metal S3a: steps=%d cb=%d err=%d wait=%.3fs/%d dispatch=%d",
            decodeMetal.steps, decodeMetal.commandBuffersCommitted,
            decodeMetal.commandBufferErrors, decodeMetal.blockingWaitSeconds,
            decodeMetal.blockingWaits, decodeMetal.computeDispatchesEncoded
        ) + " gpu=\(gpu)\n"
        FileHandle.standardError.write(Data(line.utf8))
        for extra in phaseSummaryLines("decode", decodeMetal) {
            FileHandle.standardError.write(Data((extra + "\n").utf8))
        }
        FileHandle.standardError.write(Data(String(format:
            "decode S3c cli: argmax=%.3fs detokenize+print=%.3fs\n",
            cliArgmaxSeconds, cliDetokenizeSeconds).utf8))
    }
    if let metal = model as? QwenMetalModel, let cache = metal.expertCache {
        let total = cache.hits + cache.misses
        FileHandle.standardError.write(Data(String(
            format: "expert cache: %d/%d slots (%.1f GB logical, %.1f GB allocated / %.1f GB budget), %d hits / %d misses (%.0f%% hit rate)\n",
            cache.allocatedSlots, cache.slotCount,
            Double(cache.logicalBytes) / 1_073_741_824,
            Double(cache.allocatedBytes) / 1_073_741_824,
            Double(cache.budgetBytes) / 1_073_741_824,
            cache.hits, cache.misses, total > 0 ? 100 * Double(cache.hits) / Double(total) : 0
        ).utf8))
        if let line = lookaheadSummary(metal) {
            FileHandle.standardError.write(Data((line + "\n").utf8))
        }
    }
    // --save-state writes the state as it stands after the last generated
    // token was fed (prompt + every generated token).
    if let saveStatePath {
        guard let persistable = model as? any PersistableInferenceModel else {
            throw CLIError.statePersistenceUnavailable
        }
        let data = try persistable.snapshot(of: state)
        try data.write(to: URL(fileURLWithPath: saveStatePath), options: .atomic)
        FileHandle.standardError.write(Data(
            "saved state: \(saveStatePath) (\(data.count) bytes, position \(state.position))\n".utf8))
    }
}

enum CLIError: Swift.Error, CustomStringConvertible {
    case statePersistenceUnavailable
    case emptyPrompt
    case chatWithLoadedState

    var description: String {
        switch self {
        case .statePersistenceUnavailable: return "this model cannot save or load state"
        case .emptyPrompt: return "nothing to feed: give --prompt or --ids (a loaded state needs at least one new token)"
        case .chatWithLoadedState: return "--chat cannot be combined with --load-state: a resumed sequence is continued with raw tokens, no template"
        }
    }
}

/// One line on how the router lookahead did, or nil when it is off.
func lookaheadSummary(_ metal: QwenMetalModel) -> String? {
    guard metal.lookahead != .off else { return nil }
    let s = metal.lookaheadStats
    let width = metal.lookaheadWidth > 0 ? metal.lookaheadWidth : metal.config.numExpertsPerTok
    func pct(_ a: Int, _ b: Int) -> Double { b > 0 ? 100 * Double(a) / Double(b) : 0 }
    var line = String(format: "lookahead (%@, width %d): guessed %.1f%% of picks over %d layers; %d of %d cold experts guessed (%.1f%%)",
                      metal.lookahead.rawValue, width, pct(s.guessed, s.picked), s.layers,
                      s.coldGuessed, s.cold, pct(s.coldGuessed, s.cold))
    if metal.lookahead == .prefetch, let cache = metal.expertCache {
        line += String(format: "; prefetched %d blobs, %d used (%.1f%%)",
                       cache.prefetchIssued, cache.prefetchUsed, pct(cache.prefetchUsed, cache.prefetchIssued))
    }
    return line
}

/// Multi-turn chat through SwiftletSession — the exact code path the app
/// uses (template + no-think prompt, conversation cache, sampling).
/// `interactive` reads the turns from the terminal instead of `turns`.
func runChat(modelDir: String, turns: [String], interactive: Bool, maxNew: Int, cacheGB: Double, greedy: Bool, system: String?) async throws {
    let session = try await SwiftletSession(
        modelDir: URL(fileURLWithPath: modelDir), cacheBudgetGB: cacheGB)
    var messages: [[String: String]] = []
    if let system { messages.append(["role": "system", "content": system]) }
    let options = greedy ? SwiftletSession.GenerationOptions.greedy
                         : SwiftletSession.GenerationOptions()

    /// Stream the answer to the last message and return its text.
    func answer(cancellation: GenerationCancellation? = nil) async throws -> String {
        var reply = ""
        for try await delta in session.streamChat(
            messages: messages, maxNew: maxNew, options: options, cancellation: cancellation
        ) {
            print(delta, terminator: "")
            fflush(stdout)
            reply += delta
        }
        print("")
        let m = session.lastMetrics
        FileHandle.standardError.write(Data(String(
            format: "[turn] prefill %d tok, ttft %.1fs, %d generated @ %.2f tok/s\n",
            m.promptTokens, m.timeToFirstToken, m.generatedTokens, m.tokensPerSecond
        ).utf8))
        return reply
    }

    guard interactive else {
        for turn in turns {
            messages.append(["role": "user", "content": turn])
            print("\n>>> \(turn)")
            let reply = try await answer()
            messages.append(["role": "assistant", "content": reply])
        }
        return
    }

    let editor = await LineEditor()
    while true {
        print("")
        switch handleChatLine(await editor.readTurn(), messages: &messages) {
        case .exit:
            return
        case .ignore:
            continue
        case .answer:
            break
        }
        // Ctrl-C stops the answer while it streams; at the prompt it keeps
        // its default action and ends the process.
        let cancellation = GenerationCancellation()
        signal(SIGINT, SIG_IGN)
        let interrupt = DispatchSource.makeSignalSource(signal: SIGINT, queue: .global())
        interrupt.setEventHandler { @Sendable in cancellation.cancel() }
        interrupt.resume()
        defer {
            interrupt.cancel()
            signal(SIGINT, SIG_DFL)
        }
        do {
            let reply = try await answer(cancellation: cancellation)
            if cancellation.isCancelled && reply.isEmpty {
                messages.removeLast()
            } else {
                messages.append(["role": "assistant", "content": reply])
            }
        } catch {
            // A turn that does not fit the context must not end the session.
            messages.removeLast()
            FileHandle.standardError.write(Data("chat failed: \(StartupFailure.describe(error))\n".utf8))
        }
    }
}

func readPipedStdin() throws -> String? {
    guard isatty(STDIN_FILENO) == 0 else { return nil }
    let data = try FileHandle.standardInput.readToEnd() ?? Data()
    return try decodeChatStdin(data)
}

func flagValue(_ args: [String], _ name: String) -> String? {
    guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
    return args[i + 1]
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

let args = CommandLine.arguments
let command = args.count >= 2 ? args[1] : "help"
switch command {
case "--version":
    print("swiftlet \(SwiftletVersion.string)")
case "info" where args.count >= 3:
    do {
        let options = try parseInfoArguments(args.dropFirst(2))
        try runInfo(options.modelKey, json: options.json)
    } catch let error as ReportArgumentError {
        FileHandle.standardError.write(Data("\(error)\n".utf8))
        exit(2)
    } catch {
        FileHandle.standardError.write(Data("info failed: \(error)\n".utf8))
        exit(1)
    }
case "verify" where args.count >= 4:
    do { try runVerify(modelDir: args[2], fixturesPath: args[3]) } catch {
        FileHandle.standardError.write(Data("verify failed: \(error)\n".utf8))
        exit(1)
    }
case "sysinfo":
    do {
        let options = try parseSysinfoArguments(args.dropFirst(2))
        let info = SystemInfo.current()
        print(options.json ? try info.jsonReport() : info.report)
    } catch let error as ReportArgumentError {
        FileHandle.standardError.write(Data("\(error)\n".utf8))
        exit(2)
    } catch {
        FileHandle.standardError.write(Data("sysinfo failed: \(error)\n".utf8))
        exit(1)
    }
case "dump-tensor" where args.count >= 5:
    // Debug: write the dequantized f32 weights of a module to a safetensors
    // file (swiftlet dump-tensor <model-dir> <module-path> <out.safetensors>).
    do {
        let ckpt = try Checkpoint(dir: URL(fileURLWithPath: args[2]))
        let path = args[3]
        let w = try ckpt.moduleWeight(path)
        let shape = try ckpt.shape(path + (ckpt.isQuantized(path) ? ".scales" : ".weight"))
        var logicalShape = shape
        if ckpt.isQuantized(path) {
            // scales shape = (rows..., groups); recover logical cols from count.
            let rows = shape.dropLast().reduce(1, *)
            logicalShape = Array(shape.dropLast()) + [w.count / rows]
        }
        let data = w.withUnsafeBufferPointer { Data(buffer: $0) }
        try SafetensorsFile.write(
            to: URL(fileURLWithPath: args[4]),
            tensors: [(name: path, dtype: "F32", shape: logicalShape, bytes: data)]
        )
        print("wrote \(path) shape \(logicalShape) (\(w.count) floats)")
    } catch {
        FileHandle.standardError.write(Data("dump failed: \(error)\n".utf8))
        exit(1)
    }
case "generate" where args.count >= 3 && flagValue(args, "--prompts-file") != nil:
    do {
        try await runSuite(
            modelDir: args[2],
            promptsFile: flagValue(args, "--prompts-file")!,
            defaultMaxNew: numericFlag("--max-new", default: 256, in: 1...Int.max),
            answersPath: flagValue(args, "--answers"),
            tracePath: flagValue(args, "--trace-steps"))
    } catch {
        FileHandle.standardError.write(Data("generate failed: \(error)\n".utf8))
        exit(1)
    }
case "generate" where args.count >= 3:
    do {
        try await runGenerate(
            modelDir: args[2],
            prompt: flagValue(args, "--prompt") ?? "The fieldfare is a bird that",
            maxNew: numericFlag("--max-new", default: 32, in: 1...Int.max),
            chat: args.contains("--chat"),
            rawIds: flagValue(args, "--ids").map { $0.split(separator: ",").compactMap { Int($0) } }
        )
    } catch {
        FileHandle.standardError.write(Data("generate failed: \(error)\n".utf8))
        exit(1)
    }
case "chat" where args.count >= 3:
    do {
        let parsedTurns = try parseChatTurns(args.dropFirst(3))
        let maxNew = numericFlag("--max-new", default: 256, in: 1...Int.max)
        let cacheGB = numericFlag("--cache-gb", default: 8, in: cacheGBRange)
        let interactive = parsedTurns.isEmpty && isatty(STDIN_FILENO) != 0
        let pipedStdin = try readPipedStdin()
        let turns = buildChatTurns(parsedTurns, stdin: pipedStdin)
        try await runChat(
            modelDir: args[2],
            turns: turns,
            interactive: interactive,
            maxNew: maxNew,
            cacheGB: cacheGB,
            greedy: args.contains("--greedy"),
            system: flagValue(args, "--system")
        )
    } catch let error as UnknownChatFlag {
        FileHandle.standardError.write(Data("\(error)\n".utf8))
        exit(2)
    } catch {
        FileHandle.standardError.write(Data("chat failed: \(StartupFailure.describe(error))\n".utf8))
        exit(1)
    }
default:
    let usage = [
        "usage:",
        "  swiftlet info <model|model-dir> [--json]  model budget summary (\(ArchConfig.known.keys.sorted().joined(separator: " | ")))",
        "  swiftlet verify <model-dir> <fixtures.safetensors>   compare CPU forward vs mlx fixture",
        "  swiftlet sysinfo [--json]        machine details for benchmark reports",
        "  swiftlet dump-tensor <model-dir> <module-path> <out.safetensors>   dequantized f32 weights of one module",
        "  swiftlet generate <model-dir> --prompt \"...\" [--max-new 32] [--chat] [--gpu] [--cache-gb 8] [--prefill-chunk 512] [--lazy] [--trace-steps out.jsonl]",
        "                                [--save-state <file>] [--load-state <file>]",
        "  swiftlet generate <model-dir> --gpu --prompts-file suite.jsonl [--answers out.jsonl] [--trace-steps out.jsonl] [--max-new 256] [--cache-gb 8]",
        "  swiftlet chat <model-dir> [\"turn\" ...] [--max-new 256] [--cache-gb 8] [--greedy] [--system \"...\"]",
        "                piped stdin becomes the prompt, or is appended to the last turn",
        "                no turns in a terminal: interactive chat (/reset, /exit or Ctrl-D; Ctrl-C stops an answer;",
        "                \"\"\" on its own line starts and ends a multi-line turn)",
        "",
        "  --json      for info and sysinfo: print one JSON object (snake_case keys, sizes in bytes)",
        "  --gpu       Metal runtime; on a .qpack container experts stream through a bounded cache",
        "  --cache-gb  expert cache budget, default 8 (note: swiftlet-server defaults to 2)",
        "  --lazy      CPU path only: ~3 GB peak instead of ~10-14 GB, slower per step",
        "  --cache-policy  with --gpu on a .qpack: expert cache eviction, lru (default) or lfu",
        "  --no-page-cache  with --gpu on a .qpack: expert misses bypass the OS file cache, so each is a device read (experiment control)",
        "  --lookahead      with --gpu on a .qpack: measure or prefetch, guess each next layer's experts from its router (experimental)",
        "  --lookahead-width  experts guessed per layer with --lookahead (default: the model's top-k)",
        "  --prompts-file  run every prompt in a JSONL suite back to back in one process (one model, one expert cache); see docs/CACHE_SUITE.md",
        "  --trace-steps  with --gpu on a .qpack: one JSON line per step (timing, expert fetch tiers, routing); see docs/CACHE_AB.md",
        "  --save-state  after generating, write the state (KV, DeltaNet recurrence, position) to <file>",
        "  --load-state  resume from <file>; --prompt/--ids are then fed as the continuation, raw tokens, no --chat (docs/STATE_FORMAT.md)",
    ].joined(separator: "\n")
    if ["help", "--help", "-h"].contains(command) {
        print(usage)
    } else {
        FileHandle.standardError.write(Data("\(usage)\n".utf8))
        exit(2)
    }
}
