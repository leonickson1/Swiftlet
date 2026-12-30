import Foundation

/// Row indices of Qwen4's hashed n-gram embedding (PLE) for one PLE layer.
/// Mirrors the reference `Qwen4MoeTextNGramEmbedding` (transformers) and
/// `NGramEmbedding` (mlx-lm `qwen4_exp`): the token and the ones before it
/// are mixed with odd multipliers, and each bigram/trigram head takes the
/// mix modulo its own prime-sized table.
///
/// The constants are rebuilt from the config, as the reference does; Qwen's
/// checkpoint stores them too (`layer_multipliers`, `ngram_heads_vocab_sizes`)
/// and the tests check the two agree.
public struct NGramHash: Sendable, Equatable {
    /// One per n-gram position: token t, t-1, t-2, ...
    public let multipliers: [UInt64]
    /// Rows in each head's table; heads run bigram heads first, then trigram.
    public let headSizes: [Int]
    public let headsPerNgram: Int
    public let eosTokenId: Int

    static let gamma: UInt64 = 0x9E37_79B9_7F4A_7C15
    static let prime1 = 10_007

    /// `pleIndex` is the layer's position in `ple_layer_ids` (0 for the only
    /// PLE layer of Qwen4-35B); it shifts both the seed and the primes.
    public init(config n: QwenConfig.NGramConfig, vocabSize: Int, pleIndex: Int) {
        let seed = UInt64(truncatingIfNeeded: n.seed + Self.prime1 * pleIndex)
        // Small enough that token * multiplier never overflows an Int64.
        let half = UInt64(max(1, Int.max / max(vocabSize, 1) / 2))
        multipliers = (0..<n.ngramSize).map { i in
            2 * (Self.splitmix64(seed &+ Self.gamma &* UInt64(i + 1)) % half) + 1
        }
        var sizes: [Int] = []
        var prime = n.vocabSizeBase - 1
        // Head g's table is the (g + 1)-th prime after the base, counted over
        // every PLE layer's heads.
        for _ in 0..<(pleIndex * n.heads) { prime = Self.nextPrime(after: prime) }
        for _ in 0..<n.heads {
            prime = Self.nextPrime(after: prime)
            sizes.append(prime)
        }
        headSizes = sizes
        headsPerNgram = n.headsPerNgram
        eosTokenId = n.eosTokenId
    }

    var ngramSize: Int { multipliers.count }

    /// Each head's row for `token`, given the tokens before it, oldest first
    /// (`ngramSize - 1` of them; a fresh prompt passes EOS for each). History
    /// past an EOS reads as EOS: an n-gram never spans a document boundary.
    public func rows(previous: [Int], token: Int) -> [Int] {
        precondition(previous.count == ngramSize - 1)
        var tokens = [token]
        for s in 1..<ngramSize {
            let older = previous[previous.count - s]
            tokens.append(tokens[s - 1] == eosTokenId && s > 1 ? eosTokenId : older)
        }
        var mixed = UInt64(tokens[0]) &* multipliers[0]
        var rows: [Int] = []
        rows.reserveCapacity(headSizes.count)
        for s in 1..<ngramSize {
            mixed ^= UInt64(tokens[s]) &* multipliers[s]
            for h in (s - 1) * headsPerNgram..<s * headsPerNgram {
                rows.append(Int(mixed % UInt64(headSizes[h])))
            }
        }
        return rows
    }

    /// The `ngramSize - 1` tokens that precede the next token, after `tokens`.
    public func advance(previous: [Int], with tokens: [Int]) -> [Int] {
        Array((previous + tokens).suffix(ngramSize - 1))
    }

    static func splitmix64(_ v: UInt64) -> UInt64 {
        var v = v &+ gamma
        v = (v ^ (v >> 30)) &* 0xBF58_476D_1CE4_E5B9
        v = (v ^ (v >> 27)) &* 0x94D0_49BB_1331_11EB
        return v ^ (v >> 31)
    }

    static func nextPrime(after n: Int) -> Int {
        var p = n + 1
        while !isPrime(p) { p += 1 }
        return p
    }

    static func isPrime(_ v: Int) -> Bool {
        if v < 2 { return false }
        if v % 2 == 0 { return v == 2 }
        var d = 3
        while d * d <= v {
            if v % d == 0 { return false }
            d += 2
        }
        return true
    }
}

/// mlx-lm stores one table per head. The Flash-Next checkpoint instead
/// concatenates those tables, pads the end, then cuts equal row shards.
/// Translate the row address on demand so neither path loads a whole table.
struct NGramTable {
    private let checkpoint: Checkpoint
    private let prefix: String
    private let hash: NGramHash
    private let headDim: Int
    private let shardRows: Int?

    init(_ checkpoint: Checkpoint, prefix: String, config: QwenConfig.NGramConfig,
         vocabSize: Int, pleIndex: Int) throws {
        self.checkpoint = checkpoint
        self.prefix = prefix
        hash = NGramHash(config: config, vocabSize: vocabSize, pleIndex: pleIndex)
        headDim = config.headDim
        let first = prefix + "shards.0.weight"
        if checkpoint.contains(first) {
            let shape = try checkpoint.shape(first)
            guard shape.count == 2, shape[0] > 0 else { throw Checkpoint.Error.badShape(first) }
            shardRows = shape[0]
        } else {
            shardRows = nil
        }
    }

    func embedding(token: Int, previous: inout [Int]) throws -> [Float] {
        let rows = hash.rows(previous: previous, token: token)
        var out: [Float] = []
        out.reserveCapacity(rows.count * headDim)
        var offset = 0
        for (head, row) in rows.enumerated() {
            let path: String, index: Int
            if let shardRows {
                let address = offset + row
                path = prefix + "shards.\(address / shardRows)"
                index = address % shardRows
                offset += hash.headSizes[head]
            } else {
                path = prefix + "\(head)"
                index = row
            }
            let slice = try checkpoint.moduleWeightSlice(path, rowRange: index..<index + 1)
            guard slice.count == headDim else { throw Checkpoint.Error.badShape(path + ".weight") }
            out += slice
        }
        previous = hash.advance(previous: previous, with: [token])
        return out
    }
}
