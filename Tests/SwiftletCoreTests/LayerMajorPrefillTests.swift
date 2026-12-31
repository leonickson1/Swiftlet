import Foundation
import Testing
@testable import SwiftletCore

/// S1b: layer-major, chunked prefill with expert-union routing. The bar:
/// final logits, greedy continuation, and KV/recurrent state must match the
/// legacy token-major path under the S1a tolerance discipline; the experts
/// touched per layer must be exactly the S1b-a oracle's planned unions; and
/// the new schedule's buffer/dispatch shape is pinned as exactly as the S3a
/// baselines pin the old one. Decode steps never take this path.
@Suite struct LayerMajorPrefillTests {
    static let fixturesDir = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .appendingPathComponent("fixtures")

    /// Layer-major token-batched baseline: one decode-token-shaped buffer
    /// sequence per chunk (the S2 9-buffer shape), with the dispatch cost
    /// decomposed into per-chunk batched dispatches (each dense/shared/
    /// router GEMV plus each batch twin or cross-token scan — norm copies,
    /// deinterleave, silu, residual adds, weighted accumulation, attention
    /// q prep / KV append / causal attend, conv scan, decay/beta prep, q/k
    /// norms, gated scan, gated norm — encodes once per chunk regardless of
    /// chunk size) and per-union-expert batched GEMVs (gate/up/down encode
    /// once per (expert, projection) per chunk). No dispatch scales with
    /// chunk size any more; the perTokenDispatches term is kept at zero as
    /// the regression tripwire for that property. A single-token chunk
    /// delegates every batch encode to the legacy per-token path and lands
    /// exactly on the pre-batching decomposition. Exact assertions, S3a
    /// style.
    struct LayerMajorBaseline {
        let commandBuffersPerChunk: Int
        /// Dispatches that stay per token inside a multi-token chunk.
        let perTokenDispatches: Int
        /// Batched dispatches paid once per multi-token chunk.
        let perChunkDispatches: Int
        let perUnionExpertDispatches: Int
        let lmHeadDispatches: Int
        /// The pre-batching decomposition (what a single-token chunk pays).
        let legacyPerTokenDispatches: Int
        let legacyPerChunkDispatches: Int
        /// The flat per-token cost of the unbatched schedule; chunk=1 must
        /// land exactly on it, larger chunks strictly below it.
        let unbatchedDispatchesPerToken: Int

        func chunkSizes(tokens: Int, chunkTokens: Int) -> [Int] {
            stride(from: 0, to: tokens, by: chunkTokens).map { min(chunkTokens, tokens - $0) }
        }

        func chunkCount(tokens: Int, chunkTokens: Int) -> Int {
            (tokens + chunkTokens - 1) / chunkTokens
        }

        func commandBuffers(tokens: Int, chunkTokens: Int) -> Int {
            commandBuffersPerChunk * chunkCount(tokens: tokens, chunkTokens: chunkTokens)
        }

        func dispatches(tokens: Int, chunkTokens: Int, unionSizes: [Int]) -> Int {
            chunkSizes(tokens: tokens, chunkTokens: chunkTokens).reduce(lmHeadDispatches) {
                $0 + ($1 == 1
                    ? legacyPerTokenDispatches + legacyPerChunkDispatches
                    : perTokenDispatches * $1 + perChunkDispatches)
            } + perUnionExpertDispatches * unionSizes.reduce(0, +)
        }
    }

    /// Scanning the conv steps across the chunk erases the last per-token
    /// dispatches from the layer-major decomposition.
    /// Old (glue twins + chunked scan + batched attend + batched prep
    /// chain): per token only the depthwise conv step advancing the layer's
    /// shared history — q4/q35 6 = 6x1 — with per chunk q4 170 = 66 GEMVs
    /// + 6x10 + 2x6 + 8x4 (q35: 176 = 78 + 6x9 + 2x6 + 8x4).
    /// New: the conv history rides across the chunk inside one conv_scan
    /// per delta layer (the kernel's step loop is the chained per-token
    /// steps' arithmetic verbatim, so the chunk-size bitwise pins hold
    /// unchanged) — per token 0; no dispatch scales with chunk size. Per
    /// chunk the GEMVs plus every batched stage: q4 176 = 66 + 6x11 (conv
    /// scan, input norm, deinterleave, decay/beta prep, q norm, k norm,
    /// gather, T-step scan, gated norm, residual, post norm) + 2x6 (input
    /// norm, q prep, KV append, attend, residual, post norm) + 8x4 (top-2
    /// silus, shared silu, weighted accum); q35 182 = 78 + 6x10 (no
    /// deinterleave) + 2x6 + 8x4.
    /// Per union expert 3 (gate/up/down). A single-token chunk delegates to
    /// the legacy path and lands exactly on the old pin: 104 + 66 + 3x16
    /// = 218 and 98 + 78 + 3x16 = 224 (16 = 8 layers x top-2 picks).
    static let q4Baseline = LayerMajorBaseline(
        commandBuffersPerChunk: MetalModelTests.commandBuffersPerToken,
        perTokenDispatches: 0,
        perChunkDispatches: 176,
        perUnionExpertDispatches: 3,
        lmHeadDispatches: 2,
        legacyPerTokenDispatches: 104,
        legacyPerChunkDispatches: 66,
        unbatchedDispatchesPerToken: 218
    )
    static let q35Baseline = LayerMajorBaseline(
        commandBuffersPerChunk: MetalModelTests.commandBuffersPerToken,
        perTokenDispatches: 0,
        perChunkDispatches: 182,
        perUnionExpertDispatches: 3,
        lmHeadDispatches: 2,
        legacyPerTokenDispatches: 98,
        legacyPerChunkDispatches: 78,
        unbatchedDispatchesPerToken: 224
    )

    static func argmax(_ v: [Float]) -> Int {
        var b = 0
        for i in 1..<v.count where v[i] > v[b] { b = i }
        return b
    }

    /// The shipped default is the S1b schedule with a bounded chunk.
    @Test(
        .enabled(if: MetalSupport.isAvailable, "no usable Metal GPU")
    )
    func defaultPrefillModeIsLayerMajor() throws {
        let dir = Self.fixturesDir.appendingPathComponent("tiny-model-q4")
        let model = try QwenMetalModel(modelDir: dir)
        #expect(model.prefillMode == .layerMajor(chunkTokens: 512))
    }

    /// The chunk cap: scratch always bounds it; the expert cache bounds it
    /// only when it holds fewer slots than a layer has experts, and then at
    /// slots / top-k, so a chunk's union always fits.
    @Test func prefillChunkCapFitsCacheAndScratch() {
        func cap(_ slots: Int?, _ perToken: Int = 1000) -> Int {
            QwenMetalModel.prefillChunkCap(
                cacheSlots: slots, expertsPerLayer: 256, topK: 8,
                scratchBytesPerToken: perToken, scratchBudgetBytes: 512_000)
        }
        #expect(cap(nil) == 512)
        #expect(cap(4854) == 512)
        #expect(cap(256) == 512)
        #expect(cap(255) == 31)
        #expect(cap(16) == 2)
        #expect(cap(4) == 1)
        #expect(cap(nil, 4000) == 128)
        #expect(cap(100, 4000) == 12)
        #expect(cap(nil, 10_000_000) == 1)
    }

    static func compare(
        _ modelName: String,
        chunkTokens: Int,
        baseline: LayerMajorBaseline,
        decodeBaseline: MetalModelTests.FastPathBaseline
    ) throws {
        let dir = fixturesDir.appendingPathComponent(modelName)
        let label = "\(modelName) chunk=\(chunkTokens)"
        let tokens = [1, 5, 9, 42, 7]

        let cpu = try QwenCPUModel(modelDir: dir)
        cpu.retainAllLayers = true
        let cpuState = QwenCPUModel.DecodeState()
        var cpuLogits: [Float] = []
        for t in tokens { cpuLogits = try cpu.step([t], state: cpuState) }

        // Reference: the decode loop, token at a time (never layer-major).
        let sequentialGPU = try QwenMetalModel(modelDir: dir)
        let sequentialState = QwenCPUModel.DecodeState()
        var sequentialLogits: [Float] = []
        for t in tokens { sequentialLogits = try sequentialGPU.step([t], state: sequentialState) }

        let layerMajorGPU = try QwenMetalModel(modelDir: dir)
        layerMajorGPU.prefillMode = .layerMajor(chunkTokens: chunkTokens)
        let layerMajorState = QwenCPUModel.DecodeState()
        var unionSizes: [Int] = []
        layerMajorGPU.prefillExpertUnionObserver = { unionSizes.append($1.count) }
        let layerMajorLogits = try layerMajorGPU.step(tokens, state: layerMajorState)
        layerMajorGPU.prefillExpertUnionObserver = nil
        let metrics = layerMajorGPU.lastStepMetrics

        // Correctness bar: same logits, same greedy pick, same KV state.
        let cpuDiff = MetalModelTests.maxAbsDiff(cpuLogits, layerMajorLogits)
        #expect(cpuDiff < 2e-3, "\(label): CPU vs layer-major maxAbsDiff \(cpuDiff)")
        let seqDiff = MetalModelTests.maxAbsDiff(sequentialLogits, layerMajorLogits)
        #expect(seqDiff < 2e-3, "\(label): sequential vs layer-major maxAbsDiff \(seqDiff)")
        MetalModelTests.expectMatchingKV(
            sequentialState, layerMajorState, label: "\(label) prompt")
        #expect(argmax(cpuLogits) == argmax(layerMajorLogits), "\(label): greedy diverged")

        // S1a property preserved: one LM head, intermediates elided.
        #expect(metrics.tokensProcessed == tokens.count, "\(label): token count")
        #expect(metrics.logitProjections == 1, "\(label): LM-head count")
        #expect(metrics.avoidedLogitProjections == tokens.count - 1, "\(label): elision count")
        MetalModelTests.expectInstrumentation(metrics, tokens: tokens.count, label: label)

        // S1b token-batched baselines, pinned exactly: buffers per chunk,
        // the dispatch decomposition, and the chunk-shaped phase timeline.
        let chunks = baseline.chunkCount(tokens: tokens.count, chunkTokens: chunkTokens)
        #expect(metrics.commandBuffersCommitted
                == baseline.commandBuffers(tokens: tokens.count, chunkTokens: chunkTokens),
                "\(label): layer-major command-buffer baseline changed")
        #expect(metrics.computeDispatchesEncoded == baseline.dispatches(
                    tokens: tokens.count, chunkTokens: chunkTokens, unionSizes: unionSizes),
                "\(label): layer-major dispatch baseline changed")
        // The point of token batching: never above the unbatched schedule,
        // strictly below it whenever a chunk holds more than one token.
        let unbatched = baseline.unbatchedDispatchesPerToken * tokens.count
            + baseline.lmHeadDispatches
        if chunkTokens > 1 {
            #expect(metrics.computeDispatchesEncoded < unbatched,
                    "\(label): token batching did not reduce dispatches")
        } else {
            #expect(metrics.computeDispatchesEncoded == unbatched,
                    "\(label): single-token chunks moved off the decode-shaped cost")
        }
        MetalModelTests.expectPhaseTimeline(
            metrics,
            expectedPhases: MetalModelTests.expectedTimelinePhases(
                config: layerMajorGPU.config, tokens: chunks),
            label: label
        )

        // Continuation decode after the layer-major prompt: same next logits
        // as the sequential state, and the decode baselines untouched.
        let continuation = 11
        let seqCont = try sequentialGPU.step([continuation], state: sequentialState)
        let lmCont = try layerMajorGPU.step([continuation], state: layerMajorState)
        let contDiff = MetalModelTests.maxAbsDiff(seqCont, lmCont)
        #expect(contDiff < 2e-3, "\(label): continuation maxAbsDiff \(contDiff)")
        #expect(argmax(seqCont) == argmax(lmCont), "\(label): continuation greedy diverged")
        MetalModelTests.expectMatchingKV(
            sequentialState, layerMajorState, label: "\(label) continuation")
        MetalModelTests.expectFastPathBaseline(
            layerMajorGPU.lastStepMetrics, tokens: 1,
            baseline: decodeBaseline, label: "\(label) continuation"
        )
    }

    @Test(
        .enabled(if: MetalSupport.isAvailable, "no usable Metal GPU")
    )
    func layerMajorMatchesSequentialOnQuantizedTiny() throws {
        try Self.compare("tiny-model-q4", chunkTokens: 32,
                         baseline: Self.q4Baseline, decodeBaseline: MetalModelTests.q4Baseline)
    }

    @Test(
        .enabled(if: MetalSupport.isAvailable, "no usable Metal GPU")
    )
    func layerMajorMatchesSequentialOnQwen35Tiny() throws {
        try Self.compare("tiny-model-q35", chunkTokens: 32,
                         baseline: Self.q35Baseline, decodeBaseline: MetalModelTests.q35Baseline)
    }

    /// A prompt longer than the chunk crosses chunk boundaries with the same
    /// math: chunks of 2/2/1 must reproduce the sequential state exactly.
    @Test(
        .enabled(if: MetalSupport.isAvailable, "no usable Metal GPU")
    )
    func chunkedPrefillSpansThePrompt() throws {
        try Self.compare("tiny-model-q4", chunkTokens: 2,
                         baseline: Self.q4Baseline, decodeBaseline: MetalModelTests.q4Baseline)
    }

    /// chunkTokens=1 degenerates to token order — the boundary case where
    /// layer-major and token-major visit (token, layer) identically.
    @Test(
        .enabled(if: MetalSupport.isAvailable, "no usable Metal GPU")
    )
    func singleTokenChunksDegenerateToTokenOrder() throws {
        try Self.compare("tiny-model-q4", chunkTokens: 1,
                         baseline: Self.q4Baseline, decodeBaseline: MetalModelTests.q4Baseline)
    }

    /// The split DeltaNet layout (q35) must batch across chunk boundaries
    /// too: 4 in_proj dispatches per chunk instead of per token.
    @Test(
        .enabled(if: MetalSupport.isAvailable, "no usable Metal GPU")
    )
    func chunkedPrefillSpansThePromptOnQwen35() throws {
        try Self.compare("tiny-model-q35", chunkTokens: 2,
                         baseline: Self.q35Baseline, decodeBaseline: MetalModelTests.q35Baseline)
    }

    /// Token batching is pure reordering: chunk sizes 1, 2, and 5 must
    /// produce bitwise-identical final logits, because each batched GEMV row
    /// computes exactly the unbatched kernel's arithmetic and the recurrent
    /// stages keep ascending token order.
    @Test(
        .enabled(if: MetalSupport.isAvailable, "no usable Metal GPU"),
        arguments: ["tiny-model-q4", "tiny-model-q35"]
    )
    func chunkSizeIsBitwiseIrrelevant(modelName: String) throws {
        let dir = Self.fixturesDir.appendingPathComponent(modelName)
        let tokens = [1, 5, 9, 42, 7]
        var reference: [Float] = []
        for chunk in [1, 2, 5] {
            let model = try QwenMetalModel(modelDir: dir)
            model.prefillMode = .layerMajor(chunkTokens: chunk)
            let state = QwenCPUModel.DecodeState()
            let logits = try model.step(tokens, state: state)
            if reference.isEmpty {
                reference = logits
            } else {
                #expect(logits.map(\.bitPattern) == reference.map(\.bitPattern),
                        "\(modelName): chunk=\(chunk) logits diverge bitwise from chunk=1")
            }
        }
    }

    /// Qwen4 queries past the indexer's budget run in chunks like the rest of
    /// the prompt. The fixture prompt is dense up to position 18, so chunks of
    /// 7 are dense, mixed, then sparse, and end on a single-token chunk. The
    /// token-major schedule is the reference, bit for bit: logits, KV rows,
    /// indexer keys, and the next token. A chunk holding a sparse query costs
    /// one more buffer per attention layer, for the picks scored in between.
    @Test(
        .enabled(if: MetalSupport.isAvailable, "no usable Metal GPU")
    )
    func sparseQueriesPrefillInChunks() throws {
        let dir = Self.fixturesDir.appendingPathComponent("tiny-model-qwen4")
        let fixtures = try SafetensorsFile(
            url: Self.fixturesDir.appendingPathComponent("tiny_forward_qwen4.safetensors"))
        let tokens = try fixtures.ints("input_ids")

        let tokenMajor = try QwenMetalModel(modelDir: dir)
        tokenMajor.prefillMode = .tokenMajor
        let reference = QwenCPUModel.DecodeState()
        let referenceLogits = try tokenMajor.step(tokens, state: reference)
        let mlx = Array(try fixtures.floats("logits").suffix(tokenMajor.config.vocabSize))
        let attentionLayers = (0..<tokenMajor.config.numHiddenLayers)
            .filter { !tokenMajor.config.isLinearLayer($0) }.count

        let model = try QwenMetalModel(modelDir: dir)
        var continued: [(chunk: Int, logits: [Float])] = []
        for chunkTokens in [7, 16, 64] {
            let label = "qwen4 chunk=\(chunkTokens)"
            model.prefillMode = .layerMajor(chunkTokens: chunkTokens)
            let state = QwenCPUModel.DecodeState()
            let logits = try model.step(tokens, state: state)
            let metrics = model.lastStepMetrics

            #expect(logits.map(\.bitPattern) == referenceLogits.map(\.bitPattern),
                    "\(label): logits diverge bitwise from token-major")
            let mlxDiff = MetalModelTests.maxAbsDiff(logits, mlx)
            #expect(mlxDiff < 2e-3, "\(label): MLX logits maxAbsDiff \(mlxDiff)")

            MetalModelTests.expectInstrumentation(metrics, tokens: tokens.count, label: label)
            let ends = stride(from: 0, to: tokens.count, by: chunkTokens).map {
                min($0 + chunkTokens, tokens.count)
            }
            let sparseChunks = ends.filter { model.sparseAttention(position: $0 - 1) }.count
            #expect(metrics.commandBuffersCommitted
                    == MetalModelTests.commandBuffersPerToken * ends.count + attentionLayers * sparseChunks,
                    "\(label): command buffers do not follow the chunks")

            MetalModelTests.expectMatchingKV(reference, state, label: label)
            #expect(state.indexerKeys == reference.indexerKeys, "\(label): indexer keys diverged")
            #expect(state.indexerBlockKeys == reference.indexerBlockKeys, "\(label): block keys diverged")
            #expect(state.ngramPrevious == reference.ngramPrevious, "\(label): n-gram history diverged")
            continued.append((chunkTokens, try model.step([11], state: state)))
        }
        let next = try tokenMajor.step([11], state: reference)
        for (chunk, logits) in continued {
            #expect(logits.map(\.bitPattern) == next.map(\.bitPattern),
                    "qwen4 chunk=\(chunk): continuation diverges bitwise")
        }
    }

    // MARK: - Expert unions vs the S1b-a oracle

    /// The layer-major path must route every (token, layer) exactly as the
    /// token loop does, and fetch per layer exactly the union the
    /// PrefillExpertUnionPlan oracle computes from those routes — per chunk.
    static func expectUnionsMatchPlan(_ modelName: String, chunkTokens: Int) throws {
        let dir = fixturesDir.appendingPathComponent(modelName)
        let label = "\(modelName) chunk=\(chunkTokens)"
        let tokens = [1, 5, 9, 42, 7]

        // Oracle input: token-major routes recorded from the decode loop.
        let loopModel = try QwenMetalModel(modelDir: dir)
        let layerCount = loopModel.config.numHiddenLayers
        var loopFlat: [(layer: Int, experts: [Int])] = []
        loopModel.routedExpertObserver = { loopFlat.append(($0, $1)) }
        let loopState = QwenCPUModel.DecodeState()
        for t in tokens { _ = try loopModel.step([t], state: loopState) }
        loopModel.routedExpertObserver = nil
        #expect(loopFlat.count == tokens.count * layerCount, "\(label): observation shape")
        var loopRoutes: [[[Int]]] = []
        for t in 0..<tokens.count {
            var perLayer: [[Int]] = []
            for l in 0..<layerCount {
                let entry = loopFlat[t * layerCount + l]
                #expect(entry.layer == l, "\(label): loop layer order")
                perLayer.append(entry.experts)
            }
            loopRoutes.append(perLayer)
        }

        // The layer-major prefill records what it routed and what it fetched.
        let model = try QwenMetalModel(modelDir: dir)
        model.prefillMode = .layerMajor(chunkTokens: chunkTokens)
        var routed: [(layer: Int, experts: [Int])] = []
        var unions: [(layer: Int, experts: [Int])] = []
        model.routedExpertObserver = { routed.append(($0, $1)) }
        model.prefillExpertUnionObserver = { unions.append(($0, $1)) }
        let state = QwenCPUModel.DecodeState()
        _ = try model.step(tokens, state: state)
        model.routedExpertObserver = nil
        model.prefillExpertUnionObserver = nil

        // Expected order: per chunk, per layer — every token's route (in
        // token order), then that layer's planned union.
        var expectedRouted: [(Int, [Int])] = []
        var expectedUnions: [(Int, [Int])] = []
        var start = 0
        while start < tokens.count {
            let end = min(start + chunkTokens, tokens.count)
            let chunkPlan = try PrefillExpertUnionPlan(
                tokenRoutes: Array(loopRoutes[start..<end]),
                expertCount: model.config.numExperts
            )
            for l in 0..<layerCount {
                for t in start..<end { expectedRouted.append((l, loopRoutes[t][l])) }
                expectedUnions.append((l, chunkPlan.layers[l].experts))
            }
            start = end
        }
        #expect(routed.map(\.layer) == expectedRouted.map(\.0),
                "\(label): layer-major routing order diverged")
        #expect(routed.map(\.experts) == expectedRouted.map(\.1),
                "\(label): layer-major routing diverged from the token loop")
        #expect(unions.map(\.layer) == expectedUnions.map(\.0),
                "\(label): union layer order diverged")
        #expect(unions.map(\.experts) == expectedUnions.map(\.1),
                "\(label): fetched unions diverge from the oracle plan")

        // Single chunk: the fetched unions are exactly the whole-prompt plan
        // replayed layer-major (the S1b-a equivalence pattern, now consumed
        // by the real schedule).
        if chunkTokens >= tokens.count {
            let plan = try PrefillExpertUnionPlan(
                tokenRoutes: loopRoutes, expertCount: model.config.numExperts)
            var replayed: [(Int, [Int])] = []
            plan.replayLayerMajor { replayed.append(($0, $1)) }
            #expect(unions.map(\.layer) == replayed.map(\.0)
                    && unions.map(\.experts) == replayed.map(\.1),
                    "\(label): schedule does not consume the plan verbatim")
        }
    }

    @Test(
        .enabled(if: MetalSupport.isAvailable, "no usable Metal GPU")
    )
    func unionsMatchThePlanOnQuantizedTiny() throws {
        try Self.expectUnionsMatchPlan("tiny-model-q4", chunkTokens: 32)
    }

    @Test(
        .enabled(if: MetalSupport.isAvailable, "no usable Metal GPU")
    )
    func unionsMatchThePlanOnQwen35Tiny() throws {
        try Self.expectUnionsMatchPlan("tiny-model-q35", chunkTokens: 32)
    }

    @Test(
        .enabled(if: MetalSupport.isAvailable, "no usable Metal GPU")
    )
    func chunkedUnionsMatchPerChunkPlans() throws {
        try Self.expectUnionsMatchPlan("tiny-model-q4", chunkTokens: 2)
    }

    // MARK: - Streaming (qpack) path

    /// On the streaming container the layer-major prefill must stay exact and
    /// its expert-cache traffic must be exactly one union fetch per layer:
    /// the cache sees sum(union sizes) requests for the whole prompt, not
    /// tokens x top-k.
    @Test(
        .enabled(if: MetalSupport.isAvailable, "no usable Metal GPU")
    )
    func layerMajorQpackStreamingMatchesSequential() throws {
        let src = Self.fixturesDir.appendingPathComponent("tiny-model-q4")
        let out = FileManager.default.temporaryDirectory
            .appendingPathComponent("tiny-q4-s1b-\(UUID().uuidString).qpack")
        defer { try? FileManager.default.removeItem(at: out) }
        var repacker = QpackRepacker(checkpointDir: src, outputDir: out)
        repacker.log = { _ in }
        try repacker.repack()

        let tokens = [1, 5, 9, 42, 7, 99]
        let sequentialGPU = try QwenMetalModel(modelDir: out, cacheBudgetGB: 0.05)
        let layerMajorGPU = try QwenMetalModel(modelDir: out, cacheBudgetGB: 0.05)
        // The subject is the exact path's equivalence, so the block switch
        // is pinned off and the test holds under SWIFTLET_GEMV_BLOCKS=1 too
        // (concurrent dispatch stays as the environment set it: overlap
        // alone must not move a bit).
        sequentialGPU.engine.gemvBlocks = false
        layerMajorGPU.engine.gemvBlocks = false
        #expect(sequentialGPU.expertCache != nil, "qpack mode not engaged")
        #expect(layerMajorGPU.expertCache != nil, "qpack mode not engaged")

        let sequentialState = QwenCPUModel.DecodeState()
        var sequentialLogits: [Float] = []
        for t in tokens { sequentialLogits = try sequentialGPU.step([t], state: sequentialState) }

        var unionSizes: [Int] = []
        layerMajorGPU.prefillExpertUnionObserver = { unionSizes.append($1.count) }
        let cache = layerMajorGPU.expertCache!
        let requestsBefore = cache.hits + cache.misses
        let layerMajorState = QwenCPUModel.DecodeState()
        let layerMajorLogits = try layerMajorGPU.step(tokens, state: layerMajorState)
        layerMajorGPU.prefillExpertUnionObserver = nil
        let requests = cache.hits + cache.misses - requestsBefore

        let diff = MetalModelTests.maxAbsDiff(sequentialLogits, layerMajorLogits)
        #expect(diff < 2e-3, "qpack layer-major maxAbsDiff \(diff)")
        MetalModelTests.expectMatchingKV(
            sequentialState, layerMajorState, label: "qpack layer-major prompt")
        #expect(layerMajorGPU.lastStepMetrics.logitProjections == 1)
        #expect(layerMajorGPU.lastStepMetrics.commandBuffersCommitted
                == Self.q4Baseline.commandBuffers(tokens: tokens.count, chunkTokens: 32),
                "qpack layer-major command-buffer baseline changed")
        #expect(layerMajorGPU.lastStepMetrics.computeDispatchesEncoded
                == Self.q4Baseline.dispatches(
                    tokens: tokens.count, chunkTokens: 32, unionSizes: unionSizes),
                "qpack layer-major dispatch baseline changed")

        #expect(unionSizes.count == layerMajorGPU.config.numHiddenLayers,
                "one union fetch per layer expected")
        #expect(requests == unionSizes.reduce(0, +),
                "expert-cache traffic is not one union fetch per layer")
        let tokenMajorRequests = tokens.count
            * layerMajorGPU.config.numHiddenLayers
            * layerMajorGPU.config.numExpertsPerTok
        #expect(requests <= tokenMajorRequests,
                "union fetches exceed token-major traffic")

        let continuation = 11
        let seqCont = try sequentialGPU.step([continuation], state: sequentialState)
        let lmCont = try layerMajorGPU.step([continuation], state: layerMajorState)
        let contDiff = MetalModelTests.maxAbsDiff(seqCont, lmCont)
        #expect(contDiff < 2e-3, "qpack layer-major continuation maxAbsDiff \(contDiff)")
        MetalModelTests.expectMatchingKV(
            sequentialState, layerMajorState, label: "qpack layer-major continuation")
    }

    // MARK: - Layer sweeps over several chunks

    /// How many tokens one sweep covers: whole chunks, as many as their
    /// hidden rows fit the budget, never less than one.
    @Test func sweepTokensAreWholeChunksWithinTheBudget() {
        func sweep(_ chunk: Int, _ rowBytes: Int, _ budget: Int) -> Int {
            QwenMetalModel.prefillSweepTokens(chunk: chunk, rowBytes: rowBytes, budgetBytes: budget)
        }
        #expect(sweep(512, 32 << 10, 128 << 20) == 4096)
        #expect(sweep(512, 8 << 10, 128 << 20) == 16384)
        #expect(sweep(500, 32 << 10, 128 << 20) == 4000)
        #expect(sweep(512, 32 << 10, 1 << 20) == 512)
        #expect(sweep(1, 32 << 10, 0) == 1)
    }

    /// Running each layer over several chunks before the next layer is pure
    /// reordering: chunk by chunk is the reference, bit for bit, for logits,
    /// KV rows, the indexer's and n-gram block's state, and the next token.
    /// Every chunk still costs one buffer per layer; only the tails merge,
    /// one per sweep.
    @Test(
        .enabled(if: MetalSupport.isAvailable, "no usable Metal GPU"),
        arguments: ["tiny-model-q4", "tiny-model-q35", "tiny-model-qwen4"]
    )
    func sweepsMatchChunkByChunk(modelName: String) throws {
        let dir = Self.fixturesDir.appendingPathComponent(modelName)
        let fixtures = try SafetensorsFile(
            url: Self.fixturesDir.appendingPathComponent("tiny_forward_qwen4.safetensors"))
        let tokens = try fixtures.ints("input_ids")
        let chunk = 7
        let model = try QwenMetalModel(modelDir: dir)
        model.prefillMode = .layerMajor(chunkTokens: chunk)

        func run(sweep: Int) throws -> (logits: [Float], state: QwenCPUModel.DecodeState, buffers: Int, next: [Float]) {
            model.prefillSweepOverride = sweep
            let state = QwenCPUModel.DecodeState()
            let logits = try model.step(tokens, state: state)
            MetalModelTests.expectInstrumentation(
                model.lastStepMetrics, tokens: tokens.count, label: "\(modelName) sweep=\(sweep)")
            let buffers = model.lastStepMetrics.commandBuffersCommitted
            return (logits, state, buffers, try model.step([11], state: state))
        }
        let reference = try run(sweep: chunk)
        let chunks = (tokens.count + chunk - 1) / chunk
        for sweep in [3 * chunk, tokens.count + chunk] {
            let label = "\(modelName) sweep=\(sweep)"
            let swept = try run(sweep: sweep)
            #expect(swept.logits.map(\.bitPattern) == reference.logits.map(\.bitPattern),
                    "\(label): logits diverge bitwise")
            #expect(swept.next.map(\.bitPattern) == reference.next.map(\.bitPattern),
                    "\(label): continuation diverges bitwise")
            MetalModelTests.expectMatchingKV(reference.state, swept.state, label: label)
            #expect(swept.state.indexerKeys == reference.state.indexerKeys, "\(label): indexer keys diverged")
            #expect(swept.state.indexerBlockKeys == reference.state.indexerBlockKeys, "\(label): block keys diverged")
            #expect(swept.state.ngramPrevious == reference.state.ngramPrevious, "\(label): n-gram history diverged")
            let sweeps = (tokens.count + sweep - 1) / sweep
            #expect(swept.buffers == reference.buffers - chunks + sweeps, "\(label): only the tails should merge")
        }
    }

    /// On a cache smaller than one pass over the layers, a prompt of several
    /// chunks reads each expert it routes to once, not once per chunk. The
    /// experts the last tokens chose are what decode finds resident.
    @Test(
        .enabled(if: MetalSupport.isAvailable, "no usable Metal GPU")
    )
    func sweepReadsEachExpertOnce() throws {
        let src = Self.fixturesDir.appendingPathComponent("tiny-model-q4")
        let out = FileManager.default.temporaryDirectory
            .appendingPathComponent("tiny-q4-sweep-\(UUID().uuidString).qpack")
        defer { try? FileManager.default.removeItem(at: out) }
        var repacker = QpackRepacker(checkpointDir: src, outputDir: out)
        repacker.log = { _ in }
        try repacker.repack()
        let whole = try QwenMetalModel(modelDir: out, cacheBudgetGB: 0.05)
        let pass = whole.config.numHiddenLayers * whole.config.numExperts
        #expect(whole.expertCache!.slotCount >= pass)
        #expect(whole.prefillSweepTokens(chunk: 4) == 4, "a cache holding every expert gains nothing from a sweep")

        // 24 of the model's 64 experts, counting each slot as Metal allocates
        // it: room for the last layer's 8 beside the 14 kept for the others.
        let slotBytes = whole.engine.device.makeBuffer(
            length: whole.expertCache!.stride, options: .storageModeShared)!.allocatedSize
        let budgetGB = Double(24 * slotBytes) / 1_073_741_824
        let tokens = (0..<24).map { ($0 * 37 + 5) % 100 }
        func run(sweep: Int?) throws -> (misses: Int, routed: Int, logits: [Float], resident: Bool) {
            let model = try QwenMetalModel(modelDir: out, cacheBudgetGB: budgetGB)
            let cache = model.expertCache!
            #expect(cache.slotCount < pass)
            model.prefillMode = .layerMajor(chunkTokens: 4)
            model.prefillSweepOverride = sweep
            var routed = Set<[Int]>()
            var last: [Int: [Int]] = [:]
            model.routedExpertObserver = { layer, experts in
                for e in experts { routed.insert([layer, e]) }
                last[layer] = experts
            }
            let logits = try model.step(tokens, state: QwenCPUModel.DecodeState())
            let resident = last.allSatisfy { layer, experts in
                experts.allSatisfy { cache.residentSlot(layer: layer, expert: $0) != nil }
            }
            return (cache.misses, routed.count, logits, resident)
        }
        let chunked = try run(sweep: 4)
        let swept = try run(sweep: nil)
        #expect(chunked.misses > chunked.routed, "the cache is too large to show re-reads")
        #expect(swept.misses == swept.routed, "read \(swept.misses) experts for \(swept.routed) distinct ones")
        #expect(swept.logits.map(\.bitPattern) == chunked.logits.map(\.bitPattern))
        #expect(swept.resident, "the last token's experts were evicted before decode")
    }

    /// A sweep can be cancelled between any two of its buffers, and what it
    /// leaves behind does not reach a conversation started afterwards.
    @Test(
        .enabled(if: MetalSupport.isAvailable, "no usable Metal GPU")
    )
    func cancelledSweepLeavesTheModelUsable() throws {
        let model = try QwenMetalModel(modelDir: Self.fixturesDir.appendingPathComponent("tiny-model-q4"))
        model.prefillMode = .layerMajor(chunkTokens: 4)
        model.prefillSweepOverride = 16
        let tokens = (0..<16).map { ($0 * 37 + 5) % 100 }
        let expected = try model.step(tokens, state: QwenCPUModel.DecodeState())
        var polls = 0
        _ = try model.step(tokens, state: QwenCPUModel.DecodeState(), shouldCancel: { polls += 1; return false })
        #expect(polls >= 4 * model.config.numHiddenLayers, "polled \(polls) times over 4 chunks")

        var left = polls / 2
        #expect(throws: GenerationInterruption.self) {
            _ = try model.step(tokens, state: QwenCPUModel.DecodeState(), shouldCancel: { left -= 1; return left < 0 })
        }
        let after = try model.step(tokens, state: QwenCPUModel.DecodeState())
        #expect(after.map(\.bitPattern) == expected.map(\.bitPattern), "a cancelled sweep changed the next prompt")
    }

    // MARK: - Block kernels

    /// With the block kernels and overlapping dispatches on, prefill matches
    /// the token-major schedule to float rounding on every tiny model: the
    /// same greedy token, logits within the CPU comparison's tolerance, over
    /// chunks, sweeps and Qwen4's sparse queries. From .qpack containers, as
    /// the raw fixtures' weights sit at odd file offsets.
    @Test(
        .enabled(if: MetalSupport.isAvailable, "no usable Metal GPU"),
        .enabled(if: MetalSupport.hasSimdgroupMatrices, "GPU without SIMD-group matrices"),
        arguments: ["tiny-model-q4", "tiny-model-q35", "tiny-model-qwen4"]
    )
    func blockKernelsMatchTokenMajorToRounding(modelName: String) throws {
        let dir = try BatchedGemvTests.repacked(modelName)
        defer { try? FileManager.default.removeItem(at: dir) }
        let tokens = try SafetensorsFile(
            url: Self.fixturesDir.appendingPathComponent("tiny_forward_qwen4.safetensors")).ints("input_ids")
        let reference = try QwenMetalModel(modelDir: dir, cacheBudgetGB: 0.05)
        reference.prefillMode = .tokenMajor
        let expected = try reference.step(tokens, state: QwenCPUModel.DecodeState())

        let model = try QwenMetalModel(modelDir: dir, cacheBudgetGB: 0.05)
        model.engine.gemvBlocks = true
        model.engine.gemvBlockMinSlots = 2
        model.engine.concurrentDispatch = true
        var kernels = Set<String>()
        model.engine.gemvBatchKernelObserver = { kernels.insert($0) }
        for (chunk, sweep) in [(64, 64), (16, 16), (16, 64)] {
            model.prefillMode = .layerMajor(chunkTokens: chunk)
            model.prefillSweepOverride = sweep
            let logits = try model.step(tokens, state: QwenCPUModel.DecodeState())
            let finite = logits.allSatisfy { $0.isFinite }
            #expect(finite, "\(modelName) chunk=\(chunk) sweep=\(sweep): not finite")
            let diff = MetalModelTests.maxAbsDiff(logits, expected)
            #expect(diff < 2e-3, "\(modelName) chunk=\(chunk) sweep=\(sweep): maxAbsDiff \(diff)")
            #expect(Self.argmax(logits) == Self.argmax(expected))
        }
        #expect(kernels.contains { $0.hasPrefix("gemm_block") }, "ran \(kernels)")
    }

    /// With the block kernels on, splits of the same prompt agree with each
    /// other the way each split agrees with the reference: the same greedy
    /// token, logits within the comparison tolerance. Bitwise equality
    /// across splits is not promised at the model level — the block kernels
    /// take a dispatch only from gemvBlockMinSlots tokens, so a split can
    /// run an expert's few tokens on the exact kernels instead — but each
    /// token's own sums do not depend on its company or position
    /// (MetalKernelTests.gemvBlockRowIndependentOfCompanionsAndPosition).
    @Test(
        .enabled(if: MetalSupport.isAvailable, "no usable Metal GPU"),
        arguments: ["tiny-model-q4", "tiny-model-q35", "tiny-model-qwen4"]
    )
    func blockKernelSplitsAgree(modelName: String) throws {
        let dir = try BatchedGemvTests.repacked(modelName)
        defer { try? FileManager.default.removeItem(at: dir) }
        let tokens = try SafetensorsFile(
            url: Self.fixturesDir.appendingPathComponent("tiny_forward_qwen4.safetensors")).ints("input_ids")
        var logits: [[Float]] = []
        for chunk in [8, 24, 64] {
            let model = try QwenMetalModel(modelDir: dir, cacheBudgetGB: 0.05)
            model.engine.gemvBlocks = true
            model.engine.gemvBlockMinSlots = 2
            model.engine.concurrentDispatch = true
            model.prefillMode = .layerMajor(chunkTokens: chunk)
            logits.append(try model.step(tokens, state: QwenCPUModel.DecodeState()))
        }
        for (i, other) in logits.enumerated().dropFirst() {
            #expect(Self.argmax(other) == Self.argmax(logits[0]), "\(modelName): splits disagree greedily")
            let diff = MetalModelTests.maxAbsDiff(other, logits[0])
            #expect(diff < 4e-3, "\(modelName) split \(i): maxAbsDiff \(diff) across splits")
        }
    }
}
