import Foundation

/// Architecture description for the Qwen3-Next, Qwen3.5-MoE and Qwen4-MoE hybrids.
///
/// The family interleaves Gated DeltaNet linear-attention layers with gated GQA
/// full-attention layers (`fullAttentionInterval`, 1-based: every Nth layer is
/// full attention), and every layer carries a high-sparsity routed MoE plus one
/// shared expert. Constants verified against the Hugging Face `config.json` of
/// each checkpoint and mlx-lm's `qwen3_next.py` (vendored in `references/`).
public struct ArchConfig: Sendable, Equatable {
    public enum Family: String, Sendable {
        case qwen3Next = "qwen3_next"
        case qwen3_5Moe = "qwen3_5_moe"
        /// Includes Qwen3.8-Flash-Next (qwen4_exp).
        case qwen4Moe = "qwen4_moe"
    }

    public let family: Family
    public let name: String
    public let repackSource: String

    public let hiddenSize: Int
    public let layerCount: Int
    public let fullAttentionInterval: Int
    public let vocabSize: Int
    public let tieWordEmbeddings: Bool
    public let rmsNormEps: Double
    /// Norm weights are stored zero-centered; apply as (1 + w). See qwen3_next.py sanitize.
    public let zeroCenteredNorms: Bool = true

    // Full attention (GQA) layers. q_proj emits 2x width: queries + output gate.
    public let attnHeads: Int
    public let kvHeads: Int
    public let headDim: Int
    public let partialRotaryFactor: Double
    public let ropeTheta: Double
    public let maxPositionEmbeddings: Int

    // Gated DeltaNet linear-attention layers.
    public let linearVHeads: Int
    public let linearKHeads: Int
    public let linearKHeadDim: Int
    public let linearVHeadDim: Int
    public let convKernelSize: Int

    // Mixture of experts (every layer; decoder_sparse_step == 1 for all targets).
    public let expertCount: Int
    public let expertTopK: Int
    public let moeIntermediateSize: Int
    public let sharedExpertIntermediateSize: Int
    public let normTopKProb: Bool
    public let ngram: QwenConfig.NGramConfig?

    // MARK: - Derived layout facts

    public var fullAttentionLayerCount: Int { layerCount / fullAttentionInterval }
    public var linearLayerCount: Int { layerCount - fullAttentionLayerCount }
    /// 0-based check matching mlx-lm: layer i is linear unless (i+1) % interval == 0.
    public func isLinearLayer(_ index: Int) -> Bool {
        (index + 1) % fullAttentionInterval != 0
    }

    /// Parameters in one routed expert: gate/up/down projections.
    public var expertParamCount: Int { 3 * hiddenSize * moeIntermediateSize }
    public var routedExpertTotal: Int { layerCount * expertCount }
    public var routedFetchesPerToken: Int { layerCount * expertTopK }

    /// Bytes for one expert at MLX affine int4, group 64 (4 bits + bf16 scale
    /// + bf16 bias per 64 weights = 4.5 bits/weight effective).
    public var expertBlobBytesInt4G64: Int {
        bytesInt4G64(expertParamCount)
    }

    private func bytesInt4G64(_ weights: Int) -> Int {
        (weights * 4 + (weights / 64) * 32) / 8
    }

    /// One row per head per PLE layer. Each head has its own prime-sized table.
    public var ngramBudgetInt4G64: (bytes: Int, rowsPerToken: Int)? {
        guard let ngram else { return nil }
        var rows = 0
        for i in ngram.layers.indices {
            let hash = NGramHash(config: ngram, vocabSize: vocabSize, pleIndex: i)
            rows += hash.headSizes.reduce(0, +)
        }
        return (bytesInt4G64(rows * ngram.headDim), ngram.heads * ngram.layers.count)
    }

    /// KV bytes per token across the full-attention layers only (fp16 K and V).
    public var kvBytesPerToken: Int {
        fullAttentionLayerCount * kvHeads * headDim * 2 * 2
    }

    /// Fixed DeltaNet recurrent state across all linear layers (f32), constant
    /// with respect to context length.
    public var deltaNetStateBytes: Int {
        linearLayerCount * linearVHeads * linearKHeadDim * linearVHeadDim * 4
    }

    // MARK: - Known models

    public static let qwen3Next80B = ArchConfig(
        family: .qwen3Next,
        name: "Qwen3-Next-80B-A3B-Instruct",
        repackSource: "lmstudio-community/Qwen3-Next-80B-A3B-Instruct-MLX-4bit",
        hiddenSize: 2048,
        layerCount: 48,
        fullAttentionInterval: 4,
        vocabSize: 151_936,
        tieWordEmbeddings: false,
        rmsNormEps: 1e-6,
        attnHeads: 16,
        kvHeads: 2,
        headDim: 256,
        partialRotaryFactor: 0.25,
        ropeTheta: 10_000_000,
        maxPositionEmbeddings: 262_144,
        linearVHeads: 32,
        linearKHeads: 16,
        linearKHeadDim: 128,
        linearVHeadDim: 128,
        convKernelSize: 4,
        expertCount: 512,
        expertTopK: 10,
        moeIntermediateSize: 512,
        sharedExpertIntermediateSize: 512,
        normTopKProb: true,
        ngram: nil
    )

    public static let qwen3_5_397B = ArchConfig(
        family: .qwen3_5Moe,
        name: "Qwen3.5-397B-A17B",
        repackSource: "mlx-community/Qwen3.5-397B-A17B-4bit",
        hiddenSize: 4096,
        layerCount: 60,
        fullAttentionInterval: 4,
        vocabSize: 248_320,
        tieWordEmbeddings: false,
        rmsNormEps: 1e-6,
        attnHeads: 32,
        kvHeads: 2,
        headDim: 256,
        partialRotaryFactor: 0.25,
        ropeTheta: 10_000_000,
        maxPositionEmbeddings: 262_144,
        linearVHeads: 64,
        linearKHeads: 16,
        linearKHeadDim: 128,
        linearVHeadDim: 128,
        convKernelSize: 4,
        expertCount: 512,
        expertTopK: 10,
        moeIntermediateSize: 1024,
        sharedExpertIntermediateSize: 1024,
        normTopKProb: true,
        ngram: nil
    )

    public static let qwen3_6_35B = ArchConfig(
        family: .qwen3_5Moe,
        name: "Qwen3.6-35B-A3B",
        repackSource: "mlx-community/Qwen3.6-35B-A3B-4bit",
        hiddenSize: 2048,
        layerCount: 40,
        fullAttentionInterval: 4,
        vocabSize: 248_320,
        tieWordEmbeddings: false,
        rmsNormEps: 1e-6,
        attnHeads: 16,
        kvHeads: 2,
        headDim: 256,
        partialRotaryFactor: 0.25,
        ropeTheta: 10_000_000,
        maxPositionEmbeddings: 262_144,
        linearVHeads: 32,
        linearKHeads: 16,
        linearKHeadDim: 128,
        linearVHeadDim: 128,
        convKernelSize: 4,
        expertCount: 256,
        expertTopK: 8,
        moeIntermediateSize: 512,
        sharedExpertIntermediateSize: 512,
        normTopKProb: true,
        ngram: nil
    )

    /// Leonickson/Qwen4-35B-A3B-qpack, config.json (text_config).
    public static let qwen4_35B = ArchConfig(
        family: .qwen4Moe,
        name: "Qwen4-35B-A3B",
        repackSource: "Leonickson/Qwen4-35B-A3B-qpack",
        hiddenSize: 2048,
        layerCount: 40,
        fullAttentionInterval: 4,
        vocabSize: 248_320,
        tieWordEmbeddings: false,
        rmsNormEps: 1e-6,
        attnHeads: 16,
        kvHeads: 2,
        headDim: 256,
        partialRotaryFactor: 0.25,
        ropeTheta: 10_000_000,
        maxPositionEmbeddings: 1_048_576,
        linearVHeads: 32,
        linearKHeads: 16,
        linearKHeadDim: 128,
        linearVHeadDim: 128,
        convKernelSize: 4,
        expertCount: 256,
        expertTopK: 8,
        moeIntermediateSize: 512,
        sharedExpertIntermediateSize: 512,
        normTopKProb: true,
        ngram: .init(
            layers: [1], ngramSize: 3, headsPerNgram: 8, vocabSizeBase: 10_000_000,
            embedDim: 2048, convKernelSize: 4, seed: 1234, eosTokenId: 248_044
        )
    )

    /// mlx-community/Qwen3.8-Flash-Next-4bit, config.json (text_config).
    public static let qwen3_8FlashNext = ArchConfig(
        family: .qwen4Moe,
        name: "Qwen3.8-Flash-Next-4bit",
        repackSource: "mlx-community/Qwen3.8-Flash-Next-4bit",
        hiddenSize: 2560,
        layerCount: 48,
        fullAttentionInterval: 4,
        vocabSize: 248_320,
        tieWordEmbeddings: false,
        rmsNormEps: 1e-6,
        attnHeads: 24,
        kvHeads: 2,
        headDim: 256,
        partialRotaryFactor: 0.25,
        ropeTheta: 10_000_000,
        maxPositionEmbeddings: 262_144,
        linearVHeads: 48,
        linearKHeads: 16,
        linearKHeadDim: 128,
        linearVHeadDim: 128,
        convKernelSize: 4,
        expertCount: 512,
        expertTopK: 10,
        moeIntermediateSize: 640,
        sharedExpertIntermediateSize: 640,
        normTopKProb: true,
        ngram: .init(
            layers: [1], ngramSize: 3, headsPerNgram: 8, vocabSizeBase: 20_000_000,
            embedDim: 2560, convKernelSize: 4, seed: 1234, eosTokenId: 248_044
        )
    )

    public static let known: [String: ArchConfig] = [
        "qwen3-next-80b": .qwen3Next80B,
        "qwen3.5-397b": .qwen3_5_397B,
        "qwen3.6-35b": .qwen3_6_35B,
        "qwen3.8-flash-next": .qwen3_8FlashNext,
        "qwen4-35b": .qwen4_35B,
    ]
}

extension ArchConfig {
    /// Use the dimensions and defaults already resolved by the checkpoint loader.
    public init(qwenConfig q: QwenConfig, name: String, repackSource: String) throws {
        let family: Family
        if q.modelType.hasPrefix("qwen3_next") {
            family = .qwen3Next
        } else if q.modelType.hasPrefix("qwen3_5") || q.modelType.hasPrefix("qwen3_6") {
            family = .qwen3_5Moe
        } else if q.modelType.hasPrefix("qwen4_moe") || q.modelType.hasPrefix("qwen4_exp") {
            family = .qwen4Moe
        } else {
            throw QwenConfig.Error.unsupportedModelType(q.modelType)
        }

        self.init(
            family: family,
            name: name,
            repackSource: repackSource,
            hiddenSize: q.hiddenSize,
            layerCount: q.numHiddenLayers,
            fullAttentionInterval: q.fullAttentionInterval,
            vocabSize: q.vocabSize,
            tieWordEmbeddings: q.tieWordEmbeddings,
            rmsNormEps: q.rmsNormEps,
            attnHeads: q.numAttentionHeads,
            kvHeads: q.numKeyValueHeads,
            headDim: q.headDim,
            partialRotaryFactor: q.partialRotaryFactor,
            ropeTheta: q.ropeTheta,
            maxPositionEmbeddings: q.maxPositionEmbeddings,
            linearVHeads: q.linearNumValueHeads,
            linearKHeads: q.linearNumKeyHeads,
            linearKHeadDim: q.linearKeyHeadDim,
            linearVHeadDim: q.linearValueHeadDim,
            convKernelSize: q.linearConvKernelDim,
            expertCount: q.numExperts,
            expertTopK: q.numExpertsPerTok,
            moeIntermediateSize: q.moeIntermediateSize,
            sharedExpertIntermediateSize: q.sharedExpertIntermediateSize,
            normTopKProb: q.normTopkProb,
            ngram: q.ngram
        )
    }
}
