import Testing
@testable import SwiftletCore

/// The Qwen4 n-gram hash must pick exactly the rows the reference picks:
/// a different row reads a different embedding with no error anywhere.
struct NGramHashTests {
    static let qwen4 = QwenConfig.NGramConfig(
        layers: [1], ngramSize: 3, headsPerNgram: 8, vocabSizeBase: 10_000_000,
        embedDim: 2048, convKernelSize: 4, seed: 1234, eosTokenId: 248_044
    )
    static let eos = 248_044

    /// Qwen/Qwen4-35B-A3B stores these beside its n-gram table
    /// (layers.1.ple.ple_embedding.layer_multipliers / ngram_heads_vocab_sizes).
    @Test func constantsMatchTheCheckpoint() {
        let hash = NGramHash(config: Self.qwen4, vocabSize: 248_320, pleIndex: 0)
        #expect(hash.multipliers == [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071])
        #expect(hash.headSizes == [
            10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169, 10_000_189,
            10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271, 10_000_303, 10_000_339,
        ])
    }

    /// Rows from the reference formula (mlx-lm qwen4_exp NGramEmbedding),
    /// including history before the prompt and past an EOS.
    @Test func rowsMatchTheReference() {
        let hash = NGramHash(config: Self.qwen4, vocabSize: 248_320, pleIndex: 0)
        let eos = Self.eos
        #expect(hash.rows(previous: [eos, eos], token: 9707) == [
            3_759_915, 772_435, 1_318_557, 4_880_714, 1_144_751, 2_748_304, 7_588_892, 2_350_152,
            7_530_101, 7_760_161, 7_614_208, 7_286_816, 7_744_610, 5_468_291, 6_915_160, 51_095,
        ])
        #expect(hash.rows(previous: [100, 200], token: 300) == [
            6_259_723, 2_723_092, 7_439_239, 3_525_304, 9_653_520, 2_559_141, 3_293_705, 2_452_058,
            932_359, 2_835_394, 8_571_067, 491_561, 3_059_437, 6_280_352, 6_669_633, 8_508_092,
        ])
        // The token before is EOS: the trigram does not reach past it.
        #expect(hash.rows(previous: [5, eos], token: 7) == [
            5_567_144, 2_260_289, 1_489_053, 8_617_149, 8_064_769, 1_109_437, 5_631_643, 3_884_814,
            2_632_353, 6_101_815, 5_925_101, 9_004_625, 736_439, 7_657_857, 5_318_259, 1_868_372,
        ])
        #expect(hash.rows(previous: [eos, 5], token: 7) == [
            6_832_071, 467_076, 7_925_717, 1_021_279, 4_118_420, 8_907_145, 5_950_212, 3_840_277,
            9_893_392, 2_345_503, 8_331_314, 6_536_093, 6_379_609, 9_779_414, 7_503_306, 8_838_429,
        ])
    }

    @Test func advanceKeepsTheLastTokens() {
        let hash = NGramHash(config: Self.qwen4, vocabSize: 248_320, pleIndex: 0)
        #expect(hash.advance(previous: [Self.eos, Self.eos], with: [1]) == [Self.eos, 1])
        #expect(hash.advance(previous: [Self.eos, 1], with: [2, 3, 4]) == [3, 4])
    }
}
