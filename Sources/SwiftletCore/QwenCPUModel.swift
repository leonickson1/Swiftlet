import Accelerate
import Foundation

/// Float32 CPU reference implementation of the Qwen3-Next / Qwen3.5-MoE hybrid
/// forward pass. Mirrors mlx-lm's `qwen3_next.py` + `gated_delta.py` (vendored
/// in `references/`) op for op. This is the correctness oracle for the Metal
/// runtime; it favors clarity over speed.
///
/// Weights load lazily through `Checkpoint` (plain or MLX-quantized, single or
/// sharded), one layer at a time, with routed experts dequantized on demand as
/// a batch union. That keeps the real 80B validatable on a 24 GB machine.
///
/// Layout note: expects mlx-lm runtime-format weights (as produced by
/// `mlx_lm convert` or `scripts/gen_fixtures.py`): norm weights already
/// non-centered, experts stacked into `switch_mlp.*`, conv1d as (C, K, 1).
public final class QwenCPUModel {

    // MARK: - Ops

    static func linear(_ x: [Float], rows: Int, inDim: Int, weight: [Float], outDim: Int) -> [Float] {
        var out = [Float](repeating: 0, count: rows * outDim)
        // y = x @ W^T with W stored row-major (outDim, inDim).
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasTrans,
            Int32(rows), Int32(outDim), Int32(inDim),
            1, x, Int32(inDim), weight, Int32(inDim),
            0, &out, Int32(outDim)
        )
        return out
    }

    static func matvec(_ weight: [Float], _ weightOffset: Int, outDim: Int, inDim: Int, _ x: [Float], _ xOffset: Int, into out: inout [Float], _ outOffset: Int) {
        weight.withUnsafeBufferPointer { w in
            x.withUnsafeBufferPointer { xp in
                out.withUnsafeMutableBufferPointer { o in
                    cblas_sgemv(
                        CblasRowMajor, CblasNoTrans, Int32(outDim), Int32(inDim),
                        1, w.baseAddress! + weightOffset, Int32(inDim),
                        xp.baseAddress! + xOffset, 1,
                        0, o.baseAddress! + outOffset, 1
                    )
                }
            }
        }
    }

    static func rmsNorm(_ x: inout [Float], rows: Int, dim: Int, weight: [Float]?, eps: Float) {
        for r in 0..<rows {
            let base = r * dim
            var ss: Float = 0
            for i in 0..<dim { ss += x[base + i] * x[base + i] }
            let scale = 1 / (ss / Float(dim) + eps).squareRoot()
            if let w = weight {
                for i in 0..<dim { x[base + i] *= scale * w[i] }
            } else {
                for i in 0..<dim { x[base + i] *= scale }
            }
        }
    }

    @inline(__always) static func sigmoid(_ v: Float) -> Float { 1 / (1 + expf(-v)) }
    @inline(__always) static func silu(_ v: Float) -> Float { v * sigmoid(v) }
    @inline(__always) static func softplus(_ v: Float) -> Float { v > 20 ? v : log1pf(expf(v)) }

    static func softmaxRow(_ x: inout [Float], base: Int, count: Int) {
        var m = -Float.infinity
        for i in 0..<count { m = max(m, x[base + i]) }
        var sum: Float = 0
        for i in 0..<count { x[base + i] = expf(x[base + i] - m); sum += x[base + i] }
        for i in 0..<count { x[base + i] /= sum }
    }

    // MARK: - Lazily loaded per-layer weights

    struct AttnWeights {
        var qProj, kProj, vProj, oProj: [Float]
        var qNorm, kNorm: [Float]
        /// Qwen4 sparse attention: the indexer that picks key blocks.
        var indexer: IndexerWeights?
    }

    /// Qwen4 QSA indexer: one projection for its query heads and its single
    /// shared key head, and the norms of each.
    struct IndexerWeights {
        var qkProj: [Float]
        var qNorm, kNorm: [Float]
    }

    /// Qwen4 gated residual: normalizes the streams, mixes them into one
    /// sublayer input through a low-rank gate, and (when `down` has more
    /// than `hcLowRank` rows) weighs how the sublayer output joins each stream.
    struct HyperMix {
        var norm: [Float]
        var down: [Float]
        var downRows: Int
        var up: [Float]
    }

    /// Qwen4 n-gram embedding (PLE) block.
    struct PLEWeights {
        var hash: NGramHash
        /// Head h's table is `tablePrefix + "\(h)"`, read a row at a time.
        var tablePrefix: String
        var keyProj, valueProj: [Float]
        var normKey, normQuery, normConv: [Float]
        var conv: [Float]           // (residualWidth, K, 1) flattened
    }

    struct DeltaWeights {
        // fusedInterleaved layout (qwen3_next): in_proj_qkvz + in_proj_ba.
        var qkvz: [Float]?
        var ba: [Float]?
        // split layout (qwen3_5): in_proj_qkv (flat [q|k|v]) + z/b/a projections.
        var qkv: [Float]?
        var zProj: [Float]?
        var bProj: [Float]?
        var aProj: [Float]?
        var conv: [Float]           // (convDim, K, 1) flattened
        var dtBias, aLog: [Float]
        var norm: [Float]           // gated RMSNorm weight, per v-head-dim
        var outProj: [Float]
    }

    struct MoEWeights {
        var gate: [Float]                       // (E, hidden), dequantized
        var expertPrefix: String                // "...mlp.switch_mlp."
        var sharedGateProj, sharedUpProj: [Float]
        var sharedDownProj: [Float]
        var sharedExpertGate: [Float]           // (1, hidden)
    }

    struct LayerWeights {
        /// Empty for Qwen4, whose gated residuals normalize instead.
        var inputNorm, postAttnNorm: [Float]
        var attn: AttnWeights?
        var delta: DeltaWeights?
        var moe: MoEWeights
        var attnMix, mlpMix: HyperMix?
        var ple: PLEWeights?
    }

    public let config: QwenConfig
    let ckpt: Checkpoint
    var embed: [Float]
    /// Empty for Qwen4: its final mixer normalizes the streams instead.
    var finalNorm: [Float]
    var finalMixer: HyperMix?
    var lmHead: [Float]
    private var layerCache: (index: Int, weights: LayerWeights)?
    private var allLayers: [Int: LayerWeights] = [:]
    /// Keep every layer's dense weights resident (f32). Costs ~4 bytes/dense
    /// param but avoids re-dequantizing per decode step. ~10 GB for the 80B.
    public var retainAllLayers = false

    public init(modelDir: URL) throws {
        config = try QwenConfig(url: modelDir.appendingPathComponent("config.json"))
        ckpt = try Checkpoint(dir: modelDir)
        embed = try ckpt.moduleWeight("model.embed_tokens")
        if config.isQwen4 {
            finalNorm = []
            finalMixer = try Self.hyperMix(ckpt, "model.hyper_connection_mixer.", config: config)
        } else {
            finalNorm = try ckpt.tensor("model.norm.weight")
        }
        lmHead = config.tieWordEmbeddings ? embed : try ckpt.moduleWeight("lm_head")
    }

    static func hyperMix(_ ckpt: Checkpoint, _ p: String, config: QwenConfig) throws -> HyperMix {
        let down = try ckpt.moduleWeight(p + "input_mix_weight_down")
        let mix = HyperMix(
            norm: try ckpt.tensor(p + "hc_norm.weight"),
            down: down,
            downRows: down.count / config.residualWidth,
            up: try ckpt.moduleWeight(p + "input_mix_weight_up")
        )
        // mlx-lm folds the block inject into the down projection: hcLowRank
        // rows, then one per stream (the final mixer has none).
        guard mix.norm.count == config.residualWidth,
              mix.downRows == config.hcLowRank || mix.downRows == config.hcLowRank + config.hcCount,
              mix.up.count == config.residualWidth * config.hcLowRank
        else { throw Checkpoint.Error.badShape(p + "input_mix_weight_down") }
        return mix
    }

    func layerWeights(_ i: Int) throws -> LayerWeights {
        if let retained = allLayers[i] { return retained }
        if let cached = layerCache, cached.index == i { return cached.weights }
        let p = "model.layers.\(i)."
        let qwen4 = config.isQwen4
        let moe = MoEWeights(
            gate: try ckpt.moduleWeight(p + "mlp.gate"),
            expertPrefix: p + "mlp.switch_mlp.",
            sharedGateProj: try ckpt.moduleWeight(p + "mlp.shared_expert.gate_proj"),
            sharedUpProj: try ckpt.moduleWeight(p + "mlp.shared_expert.up_proj"),
            sharedDownProj: try ckpt.moduleWeight(p + "mlp.shared_expert.down_proj"),
            sharedExpertGate: try ckpt.moduleWeight(p + "mlp.shared_expert_gate")
        )
        var layer = LayerWeights(
            inputNorm: try qwen4 ? [] : ckpt.tensor(p + "input_layernorm.weight"),
            postAttnNorm: try qwen4 ? [] : ckpt.tensor(p + "post_attention_layernorm.weight"),
            moe: moe
        )
        if config.isLinearLayer(i) {
            var delta = DeltaWeights(
                conv: try ckpt.tensor(p + "linear_attn.conv1d.weight"),
                dtBias: try ckpt.tensor(p + "linear_attn.dt_bias"),
                aLog: try ckpt.tensor(p + "linear_attn.A_log"),
                norm: try ckpt.tensor(p + "linear_attn.norm.weight"),
                outProj: try ckpt.moduleWeight(p + "linear_attn.out_proj")
            )
            switch config.deltaLayout {
            case .fusedInterleaved:
                delta.qkvz = try ckpt.moduleWeight(p + "linear_attn.in_proj_qkvz")
                delta.ba = try ckpt.moduleWeight(p + "linear_attn.in_proj_ba")
            case .split:
                delta.qkv = try ckpt.moduleWeight(p + "linear_attn.in_proj_qkv")
                delta.zProj = try ckpt.moduleWeight(p + "linear_attn.in_proj_z")
                delta.bProj = try ckpt.moduleWeight(p + "linear_attn.in_proj_b")
                delta.aProj = try ckpt.moduleWeight(p + "linear_attn.in_proj_a")
            }
            layer.delta = delta
        } else {
            layer.attn = AttnWeights(
                qProj: try ckpt.moduleWeight(p + "self_attn.q_proj"),
                kProj: try ckpt.moduleWeight(p + "self_attn.k_proj"),
                vProj: try ckpt.moduleWeight(p + "self_attn.v_proj"),
                oProj: try ckpt.moduleWeight(p + "self_attn.o_proj"),
                qNorm: try ckpt.tensor(p + "self_attn.q_norm.weight"),
                kNorm: try ckpt.tensor(p + "self_attn.k_norm.weight")
            )
            if config.indexer != nil {
                layer.attn?.indexer = IndexerWeights(
                    qkProj: try ckpt.moduleWeight(p + "self_attn.indexer.index_qk_proj"),
                    qNorm: try ckpt.tensor(p + "self_attn.indexer.q_layernorm.weight"),
                    kNorm: try ckpt.tensor(p + "self_attn.indexer.k_layernorm.weight")
                )
            }
        }
        if qwen4 {
            layer.attnMix = try Self.hyperMix(ckpt, p + "attn_hyper_connection.", config: config)
            layer.mlpMix = try Self.hyperMix(ckpt, p + "mlp_hyper_connection.", config: config)
            if let n = config.ngram, let pleIndex = n.layers.firstIndex(of: i) {
                layer.ple = PLEWeights(
                    hash: NGramHash(config: n, vocabSize: config.vocabSize, pleIndex: pleIndex),
                    tablePrefix: p + "ple.ple_embedding.ngram_embedding.",
                    keyProj: try ckpt.moduleWeight(p + "ple.key_proj"),
                    valueProj: try ckpt.moduleWeight(p + "ple.value_proj"),
                    normKey: try ckpt.tensor(p + "ple.norm_key.weight"),
                    normQuery: try ckpt.tensor(p + "ple.norm_query.weight"),
                    normConv: try ckpt.tensor(p + "ple.norm_conv.weight"),
                    conv: try ckpt.tensor(p + "ple.conv1d.weight")
                )
            }
        }
        if retainAllLayers { allLayers[i] = layer } else { layerCache = (i, layer) }
        return layer
    }

    // MARK: - Decode state (carried across incremental steps)

    /// Per-session recurrent state: grows KV for the GQA layers, fixed-size
    /// conv tail + delta state for the DeltaNet layers.
    public final class DecodeState {
        /// Tokens already processed (RoPE offset for the next step).
        public internal(set) var position = 0
        /// layerIndex -> appended K/V rows, laid out [pos][kvHead][headDim].
        var kv: [Int: (k: [Float], v: [Float])] = [:]
        /// layerIndex -> last (convKernel-1) rows of mixed qkv, [row][convDim].
        var convTail: [Int: [Float]] = [:]
        /// layerIndex -> delta recurrence state, [vHead][vDim][kDim].
        var deltaState: [Int: [Float]] = [:]
        /// Qwen4 indexer, per attention layer: its raw key per position
        /// [pos][indexerHeadDim], and each complete block's pooled, normed,
        /// rotated key [block][indexerHeadDim].
        var indexerKeys: [Int: [Float]] = [:]
        var indexerBlockKeys: [Int: [Float]] = [:]
        /// Qwen4 PLE, per PLE layer: the tokens before the next one, oldest
        /// first, and the last conv rows [row][residualWidth].
        var ngramPrevious: [Int: [Int]] = [:]
        var pleConvTail: [Int: [Float]] = [:]
        /// The Metal instance whose GPU buffers hold this state's live conv
        /// history and delta recurrence while it is bound there (see
        /// QwenMetalModel.bindState); nil once that instance captured them
        /// back (a switch to another state, or its deinit), or if the state
        /// has only ever been stepped on the CPU engine. While set, the
        /// `convTail` / `deltaState` fields here are the last captured copy.
        weak var boundOn: AnyObject?
        /// Set when a step threw after it had begun mutating this state and
        /// before `position` advanced: some layers' KV rows or recurrence
        /// moved on, the rest did not, so the fields no longer describe one
        /// point in the sequence. Stepping it on the same instance continues
        /// as before (the caller is told to discard it); snapshotting it, or
        /// loading it into a Metal instance's buffers, is refused. Never cleared.
        var tainted = false
        public init() {}
    }

    // MARK: - Forward

    public struct Captures {
        public var embed: [Float] = []
        public var layerOutputs: [[Float]] = []
        public var finalNorm: [Float] = []
        public var logits: [Float] = []
        public var greedy: [Int] = []
    }

    /// Embedding rows, one per residual stream (Qwen4 starts every stream
    /// from the same embedding).
    func embedRows(_ tokens: [Int]) -> [Float] {
        let D = config.hiddenSize, W = config.residualWidth
        var h = [Float](repeating: 0, count: tokens.count * W)
        for (s, t) in tokens.enumerated() {
            for k in 0..<config.hcCount {
                for i in 0..<D { h[s * W + k * D + i] = embed[t * D + i] }
            }
        }
        return h
    }

    /// The final norm, or for Qwen4 the final mixer that merges the streams.
    func finalHidden(_ h: [Float], rows S: Int) -> [Float] {
        if let mixer = finalMixer {
            return hyperMixForward(h, S: S, w: mixer).mixed
        }
        var x = h
        Self.rmsNorm(&x, rows: S, dim: config.hiddenSize, weight: finalNorm, eps: Float(config.rmsNormEps))
        return x
    }

    public func forward(tokens: [Int], captureLayers: Bool = true) throws -> Captures {
        let cfg = config
        let S = tokens.count
        let D = cfg.hiddenSize
        var caps = Captures()
        let state = DecodeState()

        var h = embedRows(tokens)
        caps.embed = h

        for li in 0..<cfg.numHiddenLayers {
            h = try layerForward(h, S: S, layerIndex: li, state: state, tokens: tokens)
            if captureLayers { caps.layerOutputs.append(h) }
        }

        let x = finalHidden(h, rows: S)
        caps.finalNorm = x
        let logits = Self.linear(x, rows: S, inDim: D, weight: lmHead, outDim: cfg.vocabSize)
        caps.logits = logits
        for s in 0..<S {
            var best = 0
            for v in 1..<cfg.vocabSize where logits[s * cfg.vocabSize + v] > logits[s * cfg.vocabSize + best] { best = v }
            caps.greedy.append(best)
        }
        return caps
    }

    /// Incremental step: process `tokens` continuing from `state`, returning
    /// the last position's logits. Used for prefill (many tokens) and decode
    /// (one token at a time).
    public func step(_ tokens: [Int], state: DecodeState) throws -> [Float] {
        try step(tokens, state: state, shouldCancel: { false })
    }

    /// Cancellable incremental step. The reference path checks only between
    /// complete decoder layers, where no BLAS operation is in flight. A
    /// cancellation after an earlier layer may leave `state` partially
    /// updated, so the caller must discard it (SwiftletSession does).
    public func step(
        _ tokens: [Int],
        state: DecodeState,
        shouldCancel: () -> Bool
    ) throws -> [Float] {
        try checkGenerationCancellation(shouldCancel)
        let cfg = config
        let S = tokens.count
        let D = cfg.hiddenSize, W = cfg.residualWidth
        try ContextWindow(maximumTokens: cfg.maxPositionEmbeddings).validateStep(
            processedTokens: state.position, incomingTokens: S
        )

        var h = embedRows(tokens)
        // A throw once a layer has begun mutating `state` (its KV rows,
        // conv tail, delta state, or Qwen4's n-gram and indexer fields) and
        // before `position` advances leaves the state half-advanced; mark it
        // so a snapshot refuses it instead of persisting a state no restore
        // could continue from.
        var mutating = false
        do {
            for li in 0..<cfg.numHiddenLayers {
                try checkGenerationCancellation(shouldCancel)
                mutating = true
                h = try layerForward(h, S: S, layerIndex: li, state: state, tokens: tokens)
            }
            try checkGenerationCancellation(shouldCancel)
        } catch {
            if mutating { state.tainted = true }
            throw error
        }
        state.position += S

        let last = finalHidden(Array(h[(S - 1) * W..<S * W]), rows: 1)
        try checkGenerationCancellation(shouldCancel)
        let logits = Self.linear(last, rows: 1, inDim: D, weight: lmHead, outDim: cfg.vocabSize)
        try checkGenerationCancellation(shouldCancel)
        return logits
    }

    /// One decoder layer: norm -> (DeltaNet | gated GQA) -> residual -> norm -> MoE -> residual.
    /// Qwen4 instead mixes its streams before each sublayer and adds the
    /// output back to each stream by a learned weight, with the PLE block
    /// first on its layer (which needs `tokens`).
    /// Passing a fresh `DecodeState` reproduces the stateless whole-sequence pass.
    public func layerForward(
        _ h: [Float], S: Int, layerIndex: Int, state: DecodeState? = nil, tokens: [Int]? = nil
    ) throws -> [Float] {
        let cfg = config
        let D = cfg.hiddenSize
        let layer = try layerWeights(layerIndex)
        let state = state ?? DecodeState()
        if cfg.isQwen4 {
            return try qwen4LayerForward(h, S: S, layer: layer, layerIndex: layerIndex, state: state, tokens: tokens)
        }
        var h = h

        var x = h
        Self.rmsNorm(&x, rows: S, dim: D, weight: layer.inputNorm, eps: Float(cfg.rmsNormEps))
        let r: [Float]
        if let delta = layer.delta {
            r = deltaNetForward(x, S: S, w: delta, layerIndex: layerIndex, state: state)
        } else {
            r = attentionForward(x, S: S, w: layer.attn!, layerIndex: layerIndex, state: state)
        }
        for i in 0..<h.count { h[i] += r[i] }

        var x2 = h
        Self.rmsNorm(&x2, rows: S, dim: D, weight: layer.postAttnNorm, eps: Float(cfg.rmsNormEps))
        let m = try moeForward(x2, S: S, w: layer.moe)
        for i in 0..<h.count { h[i] += m[i] }
        return h
    }

    // MARK: - Qwen4 residual streams and n-gram embedding

    func qwen4LayerForward(
        _ h: [Float], S: Int, layer: LayerWeights, layerIndex: Int, state: DecodeState, tokens: [Int]?
    ) throws -> [Float] {
        var h = h
        if let ple = layer.ple {
            guard let tokens, tokens.count == S else {
                throw Checkpoint.Error.badShape("layer \(layerIndex) n-gram embedding needs the token ids")
            }
            let add = try pleForward(h, S: S, tokens: tokens, w: ple, layerIndex: layerIndex, state: state)
            for i in 0..<h.count { h[i] += add[i] }
        }

        let (x, inject) = hyperMixForward(h, S: S, w: layer.attnMix!)
        let r: [Float]
        if let delta = layer.delta {
            r = deltaNetForward(x, S: S, w: delta, layerIndex: layerIndex, state: state)
        } else {
            r = attentionForward(x, S: S, w: layer.attn!, layerIndex: layerIndex, state: state)
        }
        injectStreams(&h, r, inject, S: S)

        let (x2, inject2) = hyperMixForward(h, S: S, w: layer.mlpMix!)
        let m = try moeForward(x2, S: S, w: layer.moe)
        injectStreams(&h, m, inject2, S: S)
        return h
    }

    /// RMSNorm of each stream on its own (no weight), then the
    /// residualWidth-long `weight`.
    func streamNorm(_ x: inout [Float], rows S: Int, weight: [Float]) {
        let D = config.hiddenSize, W = config.residualWidth
        Self.rmsNorm(&x, rows: S * config.hcCount, dim: D, weight: nil, eps: Float(config.rmsNormEps))
        for s in 0..<S {
            for i in 0..<W { x[s * W + i] *= weight[i] }
        }
    }

    /// Qwen4 gated residual (reference `GatedResidual`): the normed streams
    /// are gated per element by sigmoid(up(silu(down(normed) / hc))) and
    /// averaged into one sublayer input. When `down` also carries the block
    /// inject rows, `inject` holds 2 * sigmoid(row / hc) per stream, else is empty.
    func hyperMixForward(_ h: [Float], S: Int, w: HyperMix) -> (mixed: [Float], inject: [Float]) {
        let D = config.hiddenSize, W = config.residualWidth
        let hc = config.hcCount, R = config.hcLowRank
        var normed = h
        streamNorm(&normed, rows: S, weight: w.norm)
        let down = Self.linear(normed, rows: S, inDim: W, weight: w.down, outDim: w.downRows)
        var gate = [Float](repeating: 0, count: S * R)
        for s in 0..<S {
            for r in 0..<R { gate[s * R + r] = Self.silu(down[s * w.downRows + r] / Float(hc)) }
        }
        let up = Self.linear(gate, rows: S, inDim: R, weight: w.up, outDim: W)
        var mixed = [Float](repeating: 0, count: S * D)
        for s in 0..<S {
            for k in 0..<hc {
                let base = s * W + k * D
                for i in 0..<D { mixed[s * D + i] += Self.sigmoid(up[base + i]) * normed[base + i] }
            }
            for i in 0..<D { mixed[s * D + i] /= Float(hc) }
        }
        var inject: [Float] = []
        if w.downRows > R {
            inject = [Float](repeating: 0, count: S * hc)
            for s in 0..<S {
                for k in 0..<hc { inject[s * hc + k] = 2 * Self.sigmoid(down[s * w.downRows + R + k] / Float(hc)) }
            }
        }
        return (mixed, inject)
    }

    /// Adds the sublayer output `x` [S][D] to every stream of `h`, weighted per stream.
    func injectStreams(_ h: inout [Float], _ x: [Float], _ inject: [Float], S: Int) {
        let D = config.hiddenSize, W = config.residualWidth, hc = config.hcCount
        for s in 0..<S {
            for k in 0..<hc {
                let wk = inject[s * hc + k]
                for i in 0..<D { h[s * W + k * D + i] += wk * x[s * D + i] }
            }
        }
    }

    /// One token's concatenated n-gram rows [embedDim], advancing the history.
    /// Read from the checkpoint like an embedding row; the Metal path shares it.
    static func ngramRows(
        _ ckpt: Checkpoint, hash: NGramHash, tablePrefix: String, token: Int, previous: inout [Int]
    ) throws -> [Float] {
        let rows = hash.rows(previous: previous, token: token)
        previous = hash.advance(previous: previous, with: [token])
        var out: [Float] = []
        for (head, row) in rows.enumerated() {
            out += try ckpt.moduleWeightSlice(tablePrefix + "\(head)", rowRange: row..<row + 1)
        }
        return out
    }

    func ngramRows(_ token: Int, previous: inout [Int], w: PLEWeights) throws -> [Float] {
        try Self.ngramRows(ckpt, hash: w.hash, tablePrefix: w.tablePrefix, token: token, previous: &previous)
    }

    /// Qwen4 PLE block (reference `PLELayer`): the n-gram rows give one key
    /// per stream and a shared value; each stream's normed state scores its
    /// key, the sign-preserving square root of that score gates the value
    /// into the stream, and a dilated causal conv over the normed result adds
    /// local context. Returns what to add to `h`.
    func pleForward(
        _ h: [Float], S: Int, tokens: [Int], w: PLEWeights, layerIndex: Int, state: DecodeState
    ) throws -> [Float] {
        let cfg = config
        let n = cfg.ngram!
        let D = cfg.hiddenSize, W = cfg.residualWidth, hc = cfg.hcCount
        let E = n.embedDim

        var previous = state.ngramPrevious[layerIndex]
            ?? [Int](repeating: n.eosTokenId, count: n.ngramSize - 1)
        var emb = [Float](repeating: 0, count: S * E)
        for s in 0..<S {
            let rows = try ngramRows(tokens[s], previous: &previous, w: w)
            for i in 0..<E { emb[s * E + i] = rows[i] }
        }
        state.ngramPrevious[layerIndex] = previous

        var key = Self.linear(emb, rows: S, inDim: E, weight: w.keyProj, outDim: W)
        streamNorm(&key, rows: S, weight: w.normKey)
        let value = Self.linear(emb, rows: S, inDim: E, weight: w.valueProj, outDim: D)
        var query = h
        streamNorm(&query, rows: S, weight: w.normQuery)

        var gated = [Float](repeating: 0, count: S * W)
        for s in 0..<S {
            for k in 0..<hc {
                let base = s * W + k * D
                var score: Float = 0
                for i in 0..<D { score += key[base + i] * query[base + i] }
                score /= Float(D).squareRoot()
                let sign: Float = score > 0 ? 1 : (score < 0 ? -1 : 0)
                let g = Self.sigmoid(max(abs(score), 1e-6).squareRoot() * sign)
                for i in 0..<D { gated[base + i] = g * value[s * D + i] }
            }
        }

        var normed = gated
        streamNorm(&normed, rows: S, weight: w.normConv)
        // Depthwise conv, kernel K, dilation ngramSize, continuing from the
        // session's tail. mlx Conv1d weight is (C, K, 1): w.conv[c * K + j].
        let K = n.convKernelSize, dil = n.convDilation, tailRows = n.convStateRows
        var padded = state.pleConvTail[layerIndex] ?? [Float](repeating: 0, count: tailRows * W)
        padded.append(contentsOf: normed)
        var out = gated
        for s in 0..<S {
            for c in 0..<W {
                var acc: Float = 0
                for j in 0..<K { acc += w.conv[c * K + j] * padded[(s + j * dil) * W + c] }
                out[s * W + c] += Self.silu(acc)
            }
        }
        state.pleConvTail[layerIndex] = Array(padded.suffix(tailRows * W))
        return out
    }

    // MARK: - Gated full attention (GQA layers)

    func attentionForward(_ x: [Float], S: Int, w: AttnWeights, layerIndex: Int, state: DecodeState) -> [Float] {
        let cfg = config
        let H = cfg.numAttentionHeads, KVH = cfg.numKeyValueHeads, hd = cfg.headDim
        let eps = Float(cfg.rmsNormEps)
        let past = state.position

        // q_proj emits (H, 2*hd) per position: first hd = query, second hd = output gate.
        let qOut = Self.linear(x, rows: S, inDim: cfg.hiddenSize, weight: w.qProj, outDim: H * hd * 2)
        var q = [Float](repeating: 0, count: S * H * hd)
        var gate = [Float](repeating: 0, count: S * H * hd)
        for s in 0..<S {
            for head in 0..<H {
                let src = s * H * hd * 2 + head * 2 * hd
                for i in 0..<hd {
                    q[(s * H + head) * hd + i] = qOut[src + i]
                    gate[(s * H + head) * hd + i] = qOut[src + hd + i]
                }
            }
        }
        var k = Self.linear(x, rows: S, inDim: cfg.hiddenSize, weight: w.kProj, outDim: KVH * hd)
        let v = Self.linear(x, rows: S, inDim: cfg.hiddenSize, weight: w.vProj, outDim: KVH * hd)

        Self.rmsNorm(&q, rows: S * H, dim: hd, weight: w.qNorm, eps: eps)
        Self.rmsNorm(&k, rows: S * KVH, dim: hd, weight: w.kNorm, eps: eps)

        applyRope(&q, S: S, heads: H, offset: past)
        applyRope(&k, S: S, heads: KVH, offset: past)

        // Append new rows to the layer's KV cache.
        var cache = state.kv[layerIndex] ?? (k: [], v: [])
        cache.k.append(contentsOf: k)
        cache.v.append(contentsOf: v)
        state.kv[layerIndex] = cache
        let kAll = cache.k, vAll = cache.v

        // Qwen4: past the indexer's budget a query reads only the key
        // positions the indexer picks for it (nil: all of its past).
        let picks = w.indexer.flatMap {
            indexerSelect(x, S: S, w: $0, layerIndex: layerIndex, past: past, state: state)
        }

        // Causal softmax attention per head over past + new; GQA maps head -> kv head.
        let scale = 1 / Float(hd).squareRoot()
        var attnOut = [Float](repeating: 0, count: S * H * hd)
        let group = H / KVH
        var scores = [Float](repeating: 0, count: past + S)
        for head in 0..<H {
            let kvHead = head / group
            for si in 0..<S {
                let picked = picks?[si] ?? nil
                let count = picked?.count ?? past + si + 1
                for idx in 0..<count {
                    let sj = picked?[idx] ?? idx
                    var dot: Float = 0
                    for i in 0..<hd { dot += q[(si * H + head) * hd + i] * kAll[(sj * KVH + kvHead) * hd + i] }
                    scores[idx] = dot * scale
                }
                Self.softmaxRow(&scores, base: 0, count: count)
                let dst = (si * H + head) * hd
                for idx in 0..<count {
                    let p = scores[idx]
                    let vBase = ((picked?[idx] ?? idx) * KVH + kvHead) * hd
                    for i in 0..<hd { attnOut[dst + i] += p * vAll[vBase + i] }
                }
            }
        }

        for i in 0..<attnOut.count { attnOut[i] *= Self.sigmoid(gate[i]) }
        return Self.linear(attnOut, rows: S, inDim: H * hd, weight: w.oProj, outDim: cfg.hiddenSize)
    }

    /// Qwen4 QSA indexer (reference `QSAIndexer`). Adds this step's keys to
    /// the layer's indexer state, then, once the layer holds more than
    /// `budget` keys, picks for each query the key positions it attends to.
    /// Returns nil within the budget (plain causal).
    func indexerSelect(
        _ x: [Float], S: Int, w: IndexerWeights, layerIndex: Int, past: Int, state: DecodeState
    ) -> [[Int]?]? {
        let ix = config.indexer!
        let qk = Self.linear(x, rows: S, inDim: config.hiddenSize, weight: w.qkProj, outDim: (ix.heads + 1) * ix.headDim)
        Self.indexerAppend(
            qk: qk, S: S, past: past, config: config, kNorm: w.kNorm,
            keys: &state.indexerKeys[layerIndex, default: []],
            blocks: &state.indexerBlockKeys[layerIndex, default: []])
        guard past + S > ix.budget else { return nil }
        return Self.indexerPicks(
            qk: qk, S: S, past: past, config: config, qNorm: w.qNorm,
            blocks: state.indexerBlockKeys[layerIndex] ?? [])
    }

    /// Appends S tokens' indexer keys (the last head of each `qk` row, laid
    /// out [S][heads + 1][headDim]) to `keys`. A block of `compressRatio`
    /// keys, once complete, is pooled by mean, normed, and rotated at its
    /// first position into `blocks`.
    static func indexerAppend(
        qk: [Float], S: Int, past: Int, config cfg: QwenConfig, kNorm: [Float],
        keys: inout [Float], blocks: inout [Float]
    ) {
        let ix = cfg.indexer!
        let nh = ix.heads, hd = ix.headDim, r = ix.compressRatio
        for s in 0..<S {
            let row = s * (nh + 1) * hd
            keys.append(contentsOf: qk[row + nh * hd..<row + (nh + 1) * hd])
            let p = past + s
            if (p + 1) % r == 0 {
                let first = p + 1 - r
                var pooled = [Float](repeating: 0, count: hd)
                for t in first...p {
                    for i in 0..<hd { pooled[i] += keys[t * hd + i] }
                }
                for i in 0..<hd { pooled[i] /= Float(r) }
                rmsNorm(&pooled, rows: 1, dim: hd, weight: kNorm, eps: Float(cfg.rmsNormEps))
                rope(&pooled, S: 1, heads: 1, offset: first, headDim: hd, config: cfg)
                blocks.append(contentsOf: pooled)
            }
        }
    }

    /// For each query in `qk`, the `blockTopK` complete blocks scoring
    /// highest (the sum over indexer heads of relu(q . k), scaled) plus the
    /// query's own unfinished block, as sorted key positions; nil for a
    /// query whose complete blocks all fit.
    static func indexerPicks(
        qk: [Float], S: Int, past: Int, config cfg: QwenConfig, qNorm: [Float], blocks: [Float]
    ) -> [[Int]?] {
        let ix = cfg.indexer!
        let nh = ix.heads, hd = ix.headDim, r = ix.compressRatio
        var q = [Float](repeating: 0, count: S * nh * hd)
        for s in 0..<S {
            for i in 0..<nh * hd { q[s * nh * hd + i] = qk[s * (nh + 1) * hd + i] }
        }
        rmsNorm(&q, rows: S * nh, dim: hd, weight: qNorm, eps: Float(cfg.rmsNormEps))
        rope(&q, S: S, heads: nh, offset: past, headDim: hd, config: cfg)
        let scale = 1 / Float(hd).squareRoot()
        var picks: [[Int]?] = []
        var dots = [Float](repeating: 0, count: nh * (blocks.count / hd))
        for s in 0..<S {
            let p = past + s
            let complete = (p + 1) / r
            guard complete > ix.blockTopK else {
                picks.append(nil)
                continue
            }
            // One product per query, whatever S is, so a query scores (and
            // picks) the same in a chunk as on its own.
            q.withUnsafeBufferPointer {
                cblas_sgemm(
                    CblasRowMajor, CblasNoTrans, CblasTrans,
                    Int32(nh), Int32(complete), Int32(hd),
                    1, $0.baseAddress! + s * nh * hd, Int32(hd), blocks, Int32(hd),
                    0, &dots, Int32(complete)
                )
            }
            var scored: [(block: Int, score: Float)] = []
            scored.reserveCapacity(complete)
            for b in 0..<complete {
                var score: Float = 0
                for head in 0..<nh { score += max(dots[head * complete + b], 0) }
                scored.append((b, score * scale))
            }
            scored.sort { $0.score != $1.score ? $0.score > $1.score : $0.block < $1.block }
            var positions: [Int] = []
            for block in scored.prefix(ix.blockTopK).map(\.block).sorted() {
                positions += block * r..<(block + 1) * r
            }
            positions += complete * r..<p + 1
            picks.append(positions)
        }
        return picks
    }

    /// Partial NeoX-style RoPE over the first `rotaryDims` of each head
    /// (`headDim` wide; the attention heads' by default).
    func applyRope(_ x: inout [Float], S: Int, heads: Int, offset: Int, headDim: Int? = nil) {
        Self.rope(&x, S: S, heads: heads, offset: offset, headDim: headDim ?? config.headDim, config: config)
    }

    static func rope(_ x: inout [Float], S: Int, heads: Int, offset: Int, headDim hd: Int, config: QwenConfig) {
        let rot = config.rotaryDims
        let half = rot / 2
        for s in 0..<S {
            for head in 0..<heads {
                let base = (s * heads + head) * hd
                for j in 0..<half {
                    let invFreq = powf(Float(config.ropeTheta), -Float(2 * j) / Float(rot))
                    let angle = Float(offset + s) * invFreq
                    let c = cosf(angle), sn = sinf(angle)
                    let a = x[base + j]
                    let b = x[base + half + j]
                    x[base + j] = a * c - b * sn
                    x[base + half + j] = b * c + a * sn
                }
            }
        }
    }

    // MARK: - Gated DeltaNet (linear layers)

    func deltaNetForward(_ x: [Float], S: Int, w: DeltaWeights, layerIndex: Int, state: DecodeState) -> [Float] {
        let cfg = config
        let nk = cfg.linearNumKeyHeads, nv = cfg.linearNumValueHeads
        let dk = cfg.linearKeyHeadDim, dv = cfg.linearValueHeadDim
        let rep = nv / nk
        let keyDim = cfg.keyDim, valueDim = cfg.valueDim, convDim = cfg.convDim
        let K = cfg.linearConvKernelDim

        var mixedQKV: [Float]
        var z: [Float]
        var bArr: [Float]
        var aArr: [Float]

        switch cfg.deltaLayout {
        case .fusedInterleaved:
            // Interleaved per-k-head layout: [q(dk), k(dk), v(rep*dv), z(rep*dv)] per k-head.
            let qkvz = Self.linear(x, rows: S, inDim: cfg.hiddenSize, weight: w.qkvz!, outDim: 2 * keyDim + 2 * valueDim)
            let ba = Self.linear(x, rows: S, inDim: cfg.hiddenSize, weight: w.ba!, outDim: 2 * nv)
            let chunk = 2 * dk + 2 * rep * dv
            mixedQKV = [Float](repeating: 0, count: S * convDim)   // [q | k | v] head-major
            z = [Float](repeating: 0, count: S * valueDim)
            bArr = [Float](repeating: 0, count: S * nv)
            aArr = [Float](repeating: 0, count: S * nv)
            for s in 0..<S {
                for hk in 0..<nk {
                    let src = s * (2 * keyDim + 2 * valueDim) + hk * chunk
                    for i in 0..<dk {
                        mixedQKV[s * convDim + hk * dk + i] = qkvz[src + i]
                        mixedQKV[s * convDim + keyDim + hk * dk + i] = qkvz[src + dk + i]
                    }
                    for ri in 0..<rep {
                        let hv = hk * rep + ri
                        for i in 0..<dv {
                            mixedQKV[s * convDim + 2 * keyDim + hv * dv + i] = qkvz[src + 2 * dk + ri * dv + i]
                            z[s * valueDim + hv * dv + i] = qkvz[src + 2 * dk + rep * dv + ri * dv + i]
                        }
                    }
                    let baSrc = s * 2 * nv + hk * 2 * rep
                    for ri in 0..<rep {
                        bArr[s * nv + hk * rep + ri] = ba[baSrc + ri]
                        aArr[s * nv + hk * rep + ri] = ba[baSrc + rep + ri]
                    }
                }
            }
        case .split:
            // qwen3_5: in_proj_qkv already emits flat [q | k | v]; z/b/a separate.
            mixedQKV = Self.linear(x, rows: S, inDim: cfg.hiddenSize, weight: w.qkv!, outDim: convDim)
            z = Self.linear(x, rows: S, inDim: cfg.hiddenSize, weight: w.zProj!, outDim: valueDim)
            bArr = Self.linear(x, rows: S, inDim: cfg.hiddenSize, weight: w.bProj!, outDim: nv)
            aArr = Self.linear(x, rows: S, inDim: cfg.hiddenSize, weight: w.aProj!, outDim: nv)
        }

        // Causal depthwise conv1d (kernel K) + silu, continuing from the
        // session's conv tail (zeros on a fresh session).
        // mlx Conv1d weight is (C, K, 1): w.conv[c * K + j].
        let tailRows = K - 1
        var padded = state.convTail[layerIndex] ?? [Float](repeating: 0, count: tailRows * convDim)
        padded.append(contentsOf: mixedQKV)
        var convOut = [Float](repeating: 0, count: S * convDim)
        for s in 0..<S {
            for c in 0..<convDim {
                var acc: Float = 0
                for j in 0..<K {
                    acc += w.conv[c * K + j] * padded[(s + j) * convDim + c]
                }
                convOut[s * convDim + c] = Self.silu(acc)
            }
        }
        state.convTail[layerIndex] = Array(padded.suffix(tailRows * convDim))

        // Split conv output and normalize q, k per head (no weight, deltaQKNormEps),
        // with q scaled by 1/dk and k by 1/sqrt(dk) (mlx: inv_scale^2, inv_scale).
        var qh = [Float](repeating: 0, count: S * keyDim)
        var kh = [Float](repeating: 0, count: S * keyDim)
        var vh = [Float](repeating: 0, count: S * valueDim)
        for s in 0..<S {
            for i in 0..<keyDim {
                qh[s * keyDim + i] = convOut[s * convDim + i]
                kh[s * keyDim + i] = convOut[s * convDim + keyDim + i]
            }
            for i in 0..<valueDim { vh[s * valueDim + i] = convOut[s * convDim + 2 * keyDim + i] }
        }
        Self.rmsNorm(&qh, rows: S * nk, dim: dk, weight: nil, eps: cfg.deltaQKNormEps)
        Self.rmsNorm(&kh, rows: S * nk, dim: dk, weight: nil, eps: cfg.deltaQKNormEps)
        let invScale = 1 / Float(dk).squareRoot()
        for i in 0..<qh.count { qh[i] *= invScale * invScale }
        for i in 0..<kh.count { kh[i] *= invScale }

        // Gated delta rule recurrence (references/gated_delta.py, ops path),
        // continuing from the session's persistent state.
        var delta0 = state.deltaState[layerIndex] ?? [Float](repeating: 0, count: nv * dv * dk)
        var out = [Float](repeating: 0, count: S * valueDim)
        for s in 0..<S {
            for hv in 0..<nv {
                let hk = hv / rep
                let g = expf(-expf(w.aLog[hv]) * Self.softplus(aArr[s * nv + hv] + w.dtBias[hv]))
                let beta = Self.sigmoid(bArr[s * nv + hv])
                let qBase = s * keyDim + hk * dk
                let kBase = s * keyDim + hk * dk
                let vBase = s * valueDim + hv * dv
                for dvi in 0..<dv {
                    let stBase = (hv * dv + dvi) * dk
                    var kvMem: Float = 0
                    for dki in 0..<dk {
                        delta0[stBase + dki] *= g
                        kvMem += delta0[stBase + dki] * kh[kBase + dki]
                    }
                    let delta = (vh[vBase + dvi] - kvMem) * beta
                    var y: Float = 0
                    for dki in 0..<dk {
                        delta0[stBase + dki] += kh[kBase + dki] * delta
                        y += delta0[stBase + dki] * qh[qBase + dki]
                    }
                    out[s * valueDim + hv * dv + dvi] = y
                }
            }
        }
        state.deltaState[layerIndex] = delta0

        // Gated RMSNorm: act(z) * (rmsnorm(out) * weight), per v-head; act is
        // silu, or sigmoid for Qwen4 (output_gate_type).
        var normed = out
        Self.rmsNorm(&normed, rows: S * nv, dim: dv, weight: w.norm, eps: Float(cfg.rmsNormEps))
        switch cfg.deltaGateActivation {
        case .silu: for i in 0..<normed.count { normed[i] *= Self.silu(z[i]) }
        case .sigmoid: for i in 0..<normed.count { normed[i] *= Self.sigmoid(z[i]) }
        }

        return Self.linear(normed, rows: S, inDim: valueDim, weight: w.outProj, outDim: cfg.hiddenSize)
    }

    // MARK: - Mixture of experts

    func moeForward(_ x: [Float], S: Int, w: MoEWeights) throws -> [Float] {
        let cfg = config
        let D = cfg.hiddenSize, E = cfg.numExperts, inter = cfg.moeIntermediateSize
        let sharedInter = cfg.sharedExpertIntermediateSize
        let topK = cfg.numExpertsPerTok

        var router = Self.linear(x, rows: S, inDim: D, weight: w.gate, outDim: E)
        var picksPerRow: [[(Int, Float)]] = []
        for s in 0..<S {
            Self.softmaxRow(&router, base: s * E, count: E)
            var picks: [(Int, Float)] = []
            for e in 0..<E {
                let p = router[s * E + e]
                if picks.count < topK {
                    picks.append((e, p))
                    picks.sort { $0.1 > $1.1 }
                } else if p > picks[topK - 1].1 {
                    picks[topK - 1] = (e, p)
                    picks.sort { $0.1 > $1.1 }
                }
            }
            picksPerRow.append(picks)
        }

        // Batch union: dequantize each selected expert exactly once for the
        // whole batch (same pattern the streaming runtime uses for prefill).
        var expertWeights: [Int: (g: [Float], u: [Float], d: [Float])] = [:]
        for picks in picksPerRow {
            for (e, _) in picks where expertWeights[e] == nil {
                expertWeights[e] = (
                    g: try ckpt.moduleWeightSlice(w.expertPrefix + "gate_proj", rowRange: e * inter..<(e + 1) * inter),
                    u: try ckpt.moduleWeightSlice(w.expertPrefix + "up_proj", rowRange: e * inter..<(e + 1) * inter),
                    d: try ckpt.moduleWeightSlice(w.expertPrefix + "down_proj", rowRange: e * D..<(e + 1) * D)
                )
            }
        }

        var out = [Float](repeating: 0, count: S * D)
        var gBuf = [Float](repeating: 0, count: inter)
        var uBuf = [Float](repeating: 0, count: inter)
        var dBuf = [Float](repeating: 0, count: D)
        var sharedG = [Float](repeating: 0, count: sharedInter)
        var sharedU = [Float](repeating: 0, count: sharedInter)

        for s in 0..<S {
            let picks = picksPerRow[s]
            var scoreSum: Float = 0
            for (_, p) in picks { scoreSum += p }

            for (e, p) in picks {
                let weight = cfg.normTopkProb ? p / scoreSum : p
                let ew = expertWeights[e]!
                Self.matvec(ew.g, 0, outDim: inter, inDim: D, x, s * D, into: &gBuf, 0)
                Self.matvec(ew.u, 0, outDim: inter, inDim: D, x, s * D, into: &uBuf, 0)
                for i in 0..<inter { gBuf[i] = Self.silu(gBuf[i]) * uBuf[i] }
                Self.matvec(ew.d, 0, outDim: D, inDim: inter, gBuf, 0, into: &dBuf, 0)
                for i in 0..<D { out[s * D + i] += weight * dBuf[i] }
            }

            Self.matvec(w.sharedGateProj, 0, outDim: sharedInter, inDim: D, x, s * D, into: &sharedG, 0)
            Self.matvec(w.sharedUpProj, 0, outDim: sharedInter, inDim: D, x, s * D, into: &sharedU, 0)
            for i in 0..<sharedInter { sharedG[i] = Self.silu(sharedG[i]) * sharedU[i] }
            Self.matvec(w.sharedDownProj, 0, outDim: D, inDim: sharedInter, sharedG, 0, into: &dBuf, 0)
            var sg: Float = 0
            for i in 0..<D { sg += w.sharedExpertGate[i] * x[s * D + i] }
            let sharedScale = Self.sigmoid(sg)
            for i in 0..<D { out[s * D + i] += sharedScale * dBuf[i] }
        }
        return out
    }
}
