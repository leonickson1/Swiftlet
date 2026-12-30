import Foundation

/// Runtime model configuration decoded from a checkpoint's `config.json`.
/// Handles both layouts of the family:
///  - qwen3_next (80B): flat fields, `rope_theta` / `partial_rotary_factor`
///    at top level, fused DeltaNet projections.
///  - qwen3_5_moe (Qwen3.5/3.6): multimodal checkpoint with text fields under
///    `text_config`, rope under `rope_parameters`, split DeltaNet projections,
///    weights prefixed `language_model.`.
///  - qwen4_moe and qwen4_exp (Qwen4): the qwen3_5 layout plus hyper-connection residual
///    streams, a hashed n-gram embedding (PLE) and indexed sparse attention.
public struct QwenConfig: Sendable {
    public enum DeltaProjectionLayout: Sendable {
        /// qwen3_next: in_proj_qkvz (interleaved per k-head) + in_proj_ba.
        case fusedInterleaved
        /// qwen3_5: in_proj_qkv (flat [q|k|v]) + in_proj_z + in_proj_b + in_proj_a.
        case split
    }

    /// Activation on the DeltaNet output gate (`output_gate_type`): silu for
    /// Qwen3-Next and Qwen3.5/3.6, sigmoid for Qwen4.
    public enum GateActivation: String, Sendable {
        case silu
        case sigmoid
    }

    /// Qwen4's hashed n-gram embedding (PLE): at each layer in `layers`, the
    /// token's bigram and trigram hashes index one table per head, and the
    /// rows are gated into every residual stream. Mirrors the reference
    /// `Qwen4MoeTextNGramEmbedding` / `Qwen4MoeTextPLELayer`.
    public struct NGramConfig: Sendable, Equatable {
        /// 0-based decoder layers carrying a PLE block (`ple_layer_ids` is 1-based).
        public var layers: [Int]
        /// 3: bigram and trigram heads.
        public var ngramSize: Int
        public var headsPerNgram: Int
        /// Each head's table has the next prime after this many rows.
        public var vocabSizeBase: Int
        /// Width of one token's concatenated rows (all heads).
        public var embedDim: Int
        /// Depthwise causal conv over the gated rows; dilation is `ngramSize`.
        public var convKernelSize: Int
        /// Hash seed. config.json does not record it; the reference default is 1234.
        public var seed: Int
        /// Positions before a prompt, and history past an EOS, read as this token.
        public var eosTokenId: Int

        public var heads: Int { (ngramSize - 1) * headsPerNgram }
        public var headDim: Int { embedDim / heads }
        public var convDilation: Int { ngramSize }
        /// Rows of conv history carried between steps.
        public var convStateRows: Int { (convKernelSize - 1) * ngramSize }
    }

    /// Qwen4's sparse attention indexer: past `budget` visible tokens, each
    /// query attends only to the `budget / compressRatio` key blocks the
    /// indexer scores highest, plus its own unfinished block.
    public struct IndexerConfig: Sendable, Equatable {
        public var heads: Int
        public var headDim: Int
        public var budget: Int
        public var compressRatio: Int

        public var blockTopK: Int { budget / compressRatio }
    }

    public var modelType: String
    public var hiddenSize: Int
    public var numHiddenLayers: Int
    public var numAttentionHeads: Int
    public var numKeyValueHeads: Int
    public var headDim: Int
    public var partialRotaryFactor: Double
    public var ropeTheta: Double
    public var rmsNormEps: Double
    public var vocabSize: Int
    public var maxPositionEmbeddings: Int
    public var tieWordEmbeddings: Bool
    public var fullAttentionInterval: Int

    public var linearNumValueHeads: Int
    public var linearNumKeyHeads: Int
    public var linearKeyHeadDim: Int
    public var linearValueHeadDim: Int
    public var linearConvKernelDim: Int

    public var numExperts: Int
    public var numExpertsPerTok: Int
    public var moeIntermediateSize: Int
    public var sharedExpertIntermediateSize: Int
    public var normTopkProb: Bool

    public var deltaLayout: DeltaProjectionLayout
    public var deltaGateActivation: GateActivation
    /// Prepended to every weight name ("" or "language_model.").
    public var weightPrefix: String

    /// Residual streams (`hc_count`). 1 is the plain residual of the older
    /// families; Qwen4 keeps 4 copies of the hidden state, mixed by a
    /// low-rank gate before each sublayer and merged by a final mixer that
    /// stands in for the final norm.
    public var hcCount: Int
    /// Bottleneck rank of the stream-mixing gate (`hc_lowrank`); 0 without streams.
    public var hcLowRank: Int
    public var ngram: NGramConfig?
    public var indexer: IndexerConfig?

    /// Qwen4: streams, n-gram embedding and sparse attention.
    public var isQwen4: Bool { hcCount > 1 }
    /// The DeltaNet q/k norm's eps as an RMSNorm adds it to mean(x^2). The
    /// reference l2norm adds 1e-6 to sum(x^2), so 1e-6 / dk here; Qwen4
    /// follows it. The older families keep the flat 1e-6 of mlx-lm 0.31,
    /// which their fixtures came from; the two differ only for near-zero
    /// vectors.
    public var deltaQKNormEps: Float { isQwen4 ? 1e-6 / Float(linearKeyHeadDim) : 1e-6 }
    /// Floats in one token's residual: hiddenSize per stream.
    public var residualWidth: Int { hcCount * hiddenSize }

    public enum Error: Swift.Error, CustomStringConvertible {
        case missingField(String)
        case invalidField(String)
        /// `config.json` names a model family this engine does not implement.
        /// mlx-lm selects its model module by `model_type`, so a checkpoint
        /// that names another family has a different graph however familiar
        /// its field names look. Refused before any tensor is read; before
        /// this the field defaulted to `qwen3_next` and a foreign checkpoint
        /// failed later on whichever tensor differed first.
        case unsupportedModelType(String)
        /// `config.json` names no `model_type` at all. Every mlx-lm checkpoint
        /// records one, and guessing the family is the failure above.
        case missingModelType

        public var description: String {
            switch self {
            case .missingField(let key): return "config.json: missing field \(key)"
            case .invalidField(let why): return "config.json: \(why)"
            case .unsupportedModelType(let type):
                return "unsupported model_type \"\(type)\": " + QwenConfig.supportedFamilies
            case .missingModelType:
                return "config.json names no model_type; refusing to guess the family (" + QwenConfig.supportedFamilies + ")"
            }
        }
    }

    /// The `model_type` values this engine implements: the Qwen3.5/3.6 MoE
    /// spellings (`qwen3_5_moe`, `qwen3_6_moe`, their nested `text_config`
    /// and `*_text` variants), Qwen4 MoE (`qwen4_moe`, `qwen4_exp` and their `*_text` variants)
    /// and Qwen3-Next (`qwen3_next`). Matched by prefix so a `_text` suffix
    /// or a point release still lands in its family; anything else is
    /// refused by name.
    public static let supportedModelTypePrefixes = ["qwen3_5", "qwen3_6", "qwen3_next", "qwen4_moe", "qwen4_exp"]
    static let supportedFamilies =
        "Swiftlet implements Qwen3.5/3.6 MoE (qwen3_5_moe, qwen3_6_moe and their *_text variants), "
        + "Qwen4 MoE (qwen4_moe, qwen4_exp) and Qwen3-Next (qwen3_next) only"

    /// The single deciding function for the family. Checkpoint open, the
    /// repacker and the streaming installer (before its shard plan, so a
    /// foreign checkpoint is refused before the first weight byte) all decide
    /// here, so every entry point names the same type the same way. Returns
    /// the accepted `model_type`; multimodal checkpoints carry it under
    /// `text_config` as well as at the top level, and either spelling counts.
    public static func modelType(fromConfig top: [String: Any]) throws -> String {
        let text = (top["text_config"] as? [String: Any]) ?? top
        guard let modelType = (text["model_type"] as? String) ?? (top["model_type"] as? String) else {
            throw Error.missingModelType
        }
        guard supportedModelTypePrefixes.contains(where: { modelType.hasPrefix($0) }) else {
            throw Error.unsupportedModelType(modelType)
        }
        return modelType
    }

    public init(url: URL) throws {
        // Absent or non-object config.json is refused by name (the same
        // decision Checkpoint makes), not read as an empty config whose first
        // missing field then gets the blame.
        try self.init(config: Checkpoint.readConfig(inDirectory: url.deletingLastPathComponent()))
    }

    /// The same from a `config.json` already in memory: the streaming
    /// installer plans from it before it writes anything.
    init(config top: [String: Any]) throws {
        // Multimodal checkpoints nest the text model under text_config.
        let text = (top["text_config"] as? [String: Any]) ?? top
        let isNested = top["text_config"] != nil

        func int(_ key: String) throws -> Int {
            guard let v = text[key] as? Int else { throw Error.missingField(key) }
            return v
        }
        func positiveInt(_ key: String) throws -> Int {
            let v = try int(key)
            guard v > 0 else { throw Error.invalidField("\(key) must be positive") }
            return v
        }
        func dbl(_ key: String, _ fallback: Double? = nil) throws -> Double {
            if let v = text[key] as? Double { return v }
            if let v = text[key] as? Int { return Double(v) }
            if let f = fallback { return f }
            throw Error.missingField(key)
        }

        modelType = try Self.modelType(fromConfig: top)
        let isQwen35Family = modelType.hasPrefix("qwen3_5") || modelType.hasPrefix("qwen3_6") || isNested
        hiddenSize = try positiveInt("hidden_size")
        numHiddenLayers = try positiveInt("num_hidden_layers")
        numAttentionHeads = try positiveInt("num_attention_heads")
        numKeyValueHeads = try positiveInt("num_key_value_heads")
        guard numAttentionHeads % numKeyValueHeads == 0 else {
            throw Error.invalidField(
                "num_attention_heads (\(numAttentionHeads)) must be a multiple of num_key_value_heads (\(numKeyValueHeads))"
            )
        }
        headDim = try positiveInt("head_dim")
        rmsNormEps = try dbl("rms_norm_eps", 1e-6)
        guard rmsNormEps > 0, rmsNormEps.isFinite else {
            throw Error.invalidField("rms_norm_eps must be positive")
        }
        vocabSize = try positiveInt("vocab_size")
        maxPositionEmbeddings = try positiveInt("max_position_embeddings")
        tieWordEmbeddings = (text["tie_word_embeddings"] as? Bool)
            ?? (top["tie_word_embeddings"] as? Bool) ?? false
        fullAttentionInterval = (text["full_attention_interval"] as? Int) ?? 4
        guard fullAttentionInterval > 0 else {
            throw Error.invalidField("full_attention_interval must be positive")
        }

        // Rope: qwen3_5 keeps theta/partial factor inside rope_parameters.
        let ropeParams = text["rope_parameters"] as? [String: Any]
        if let rp = ropeParams {
            ropeTheta = (rp["rope_theta"] as? Double) ?? Double(rp["rope_theta"] as? Int ?? 10_000_000)
            partialRotaryFactor = (rp["partial_rotary_factor"] as? Double)
                ?? (rp["partial_rotary_factor"] as? Int).map(Double.init) ?? 0.25
        } else {
            ropeTheta = try dbl("rope_theta")
            partialRotaryFactor = try dbl("partial_rotary_factor", 0.25)
        }
        guard ropeTheta > 0, ropeTheta.isFinite else {
            throw Error.invalidField("rope_theta must be positive")
        }
        guard partialRotaryFactor > 0, partialRotaryFactor <= 1, partialRotaryFactor.isFinite else {
            throw Error.invalidField("partial_rotary_factor must be in (0, 1]")
        }

        linearNumValueHeads = try positiveInt("linear_num_value_heads")
        linearNumKeyHeads = try positiveInt("linear_num_key_heads")
        guard linearNumValueHeads % linearNumKeyHeads == 0 else {
            throw Error.invalidField(
                "linear_num_value_heads (\(linearNumValueHeads)) must be a multiple of linear_num_key_heads (\(linearNumKeyHeads))"
            )
        }
        linearKeyHeadDim = try positiveInt("linear_key_head_dim")
        linearValueHeadDim = try positiveInt("linear_value_head_dim")
        linearConvKernelDim = try positiveInt("linear_conv_kernel_dim")

        numExperts = try positiveInt("num_experts")
        numExpertsPerTok = try positiveInt("num_experts_per_tok")
        guard numExpertsPerTok <= numExperts else {
            throw Error.invalidField(
                "num_experts_per_tok (\(numExpertsPerTok)) must not exceed num_experts (\(numExperts))"
            )
        }
        moeIntermediateSize = try positiveInt("moe_intermediate_size")
        sharedExpertIntermediateSize = try positiveInt("shared_expert_intermediate_size")
        // Absent-key default is FAMILY-SPECIFIC in mlx-lm: qwen3_5's
        // TextModelArgs defaults to true, qwen3_next's ModelArgs to false.
        // Qwen3.5/3.6 checkpoints omit the key and rely on that default;
        // missing the renormalization scales every MoE output by the raw
        // top-k softmax mass (~0.2-0.6) and wrecks generation.
        normTopkProb = (text["norm_topk_prob"] as? Bool) ?? isQwen35Family

        deltaLayout = isQwen35Family ? .split : .fusedInterleaved
        weightPrefix = isNested ? "language_model." : ""

        let gateType = (text["output_gate_type"] as? String) ?? (text["hidden_act"] as? String) ?? "silu"
        guard let gateActivation = GateActivation(rawValue: gateType) else {
            throw Error.invalidField("output_gate_type \"\(gateType)\" is not silu or sigmoid")
        }
        deltaGateActivation = gateActivation

        hcCount = (text["hc_count"] as? Int) ?? 1
        guard hcCount > 0 else { throw Error.invalidField("hc_count must be positive") }
        if modelType.hasPrefix("qwen4"), hcCount < 2 {
            throw Error.invalidField("qwen4 checkpoints carry hc_count >= 2 residual streams")
        }
        hcLowRank = hcCount > 1 ? try positiveInt("hc_lowrank") : 0

        if let ids = text["ple_layer_ids"] as? [Int], !ids.isEmpty {
            guard ids.allSatisfy({ (1...numHiddenLayers).contains($0) }) else {
                throw Error.invalidField("ple_layer_ids must name layers 1...\(numHiddenLayers)")
            }
            let eos: Int
            if let e = text["eos_token_id"] as? Int {
                eos = e
            } else if let list = text["eos_token_id"] as? [Int], let e = list.first {
                eos = e
            } else if let e = top["eos_token_id"] as? Int {
                eos = e
            } else {
                throw Error.missingField("eos_token_id")
            }
            let n = NGramConfig(
                layers: ids.map { $0 - 1 },
                ngramSize: try positiveInt("ngram_size"),
                headsPerNgram: try positiveInt("heads_per_ngram"),
                vocabSizeBase: try positiveInt("ngram_vocab_size_base"),
                embedDim: try positiveInt("ple_embed_dim"),
                convKernelSize: (text["ple_conv_kernel_size"] as? Int) ?? 4,
                seed: (text["seed"] as? Int) ?? 1234,
                eosTokenId: eos
            )
            guard n.ngramSize >= 2, n.convKernelSize > 0, n.embedDim % n.heads == 0 else {
                throw Error.invalidField(
                    "ngram_size (\(n.ngramSize)) must be at least 2 and ple_embed_dim (\(n.embedDim)) "
                    + "a multiple of the \(n.heads) n-gram heads")
            }
            guard hcCount > 1 else {
                throw Error.invalidField("ple_layer_ids needs hc_count >= 2 residual streams")
            }
            ngram = n
        } else {
            ngram = nil
        }

        if text["indexer_budget"] != nil {
            let x = IndexerConfig(
                heads: try positiveInt("indexer_n_heads"),
                headDim: try positiveInt("indexer_head_dim"),
                budget: try positiveInt("indexer_budget"),
                compressRatio: try positiveInt("indexer_compress_ratio")
            )
            // The reference indexer has a single shared key head.
            guard (text["indexer_kv_heads"] as? Int ?? 1) == 1 else {
                throw Error.invalidField("indexer_kv_heads must be 1")
            }
            guard x.budget % x.compressRatio == 0, x.blockTopK > 0 else {
                throw Error.invalidField(
                    "indexer_budget (\(x.budget)) must be a positive multiple of indexer_compress_ratio (\(x.compressRatio))")
            }
            // The indexer rotates as many dims as the attention heads do.
            guard Int(Double(headDim) * partialRotaryFactor) <= x.headDim else {
                throw Error.invalidField("indexer_head_dim (\(x.headDim)) is narrower than the rotary dims")
            }
            indexer = x
        } else {
            indexer = nil
        }
        if modelType.hasPrefix("qwen4"), ngram == nil || indexer == nil {
            throw Error.invalidField("qwen4 checkpoints carry ple_layer_ids and the indexer_* fields")
        }
    }

    /// 0-based; matches mlx-lm: layer i is DeltaNet unless (i+1) % interval == 0.
    public func isLinearLayer(_ index: Int) -> Bool {
        (index + 1) % fullAttentionInterval != 0
    }

    public var keyDim: Int { linearNumKeyHeads * linearKeyHeadDim }
    public var valueDim: Int { linearNumValueHeads * linearValueHeadDim }
    public var convDim: Int { 2 * keyDim + valueDim }
    public var rotaryDims: Int { Int(Double(headDim) * partialRotaryFactor) }
}
