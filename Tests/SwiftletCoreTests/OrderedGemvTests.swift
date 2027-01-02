import Foundation
import Metal
import Testing
@testable import SwiftletCore

/// With `gemvOrdered` on, the one-row GEMVs add in the block kernels' order,
/// so a token's row has the same bits whether it is computed alone or in a
/// block, and chunked prefill equals token-by-token prefill bit for bit.
@Suite(
    .serialized,
    .enabled(if: MetalSupport.isAvailable, "no usable Metal GPU")
)
struct OrderedGemvTests {
    private static func engine() throws -> MetalEngine {
        let engine = try MetalEngine()
        engine.gemvOrdered = true
        engine.gemvBlocks = true
        return engine
    }

    /// (outputs, inputs, group): a tail of outputs, the expert shapes, and a
    /// width that is no multiple of the group count per simdgroup.
    static let shapes = [(1, 32, 32), (65, 96, 32), (48, 128, 32), (70, 256, 64),
                         (128, 2048, 64), (96, 512, 64)]

    @Test(arguments: [4, 8], shapes)
    func quantizedRowEqualsItsBlock(bits: Int, shape: (Int, Int, Int)) throws {
        let engine = try Self.engine()
        guard engine.simdgroupMatrixSupported else { return }
        var kernels = Set<String>()
        engine.gemvBatchKernelObserver = { kernels.insert($0) }
        for scalesType: UInt32 in [0, 1, 2] {
            let lin = MetalKernelTests.quantizedLinear(
                engine, bits: bits, pad: 0, outDim: shape.0, inDim: shape.1, group: shape.2,
                scalesType: scalesType)
            for tokens in [5, 7, 8, 9, 31, 32, 33] {
                try MetalKernelTests.expectBatchMatches(
                    engine, lin, label: "q\(bits) \(shape) scales \(scalesType) x\(tokens)", tokens: tokens)
            }
        }
        #expect(kernels == ["gemm_block_q\(bits)"], "ran \(kernels)")
    }

    @Test(arguments: [UInt32(0), 1, 2], [(1, 32), (65, 96), (48, 128), (70, 256), (128, 2048)])
    func plainRowEqualsItsBlock(dtype: UInt32, shape: (Int, Int)) throws {
        let engine = try Self.engine()
        guard engine.simdgroupMatrixSupported else { return }
        let lin = MetalKernelTests.plainLinear(engine, dtype: dtype, outDim: shape.0, inDim: shape.1)
        for tokens in [5, 7, 8, 9, 31, 32, 33] {
            try MetalKernelTests.expectBatchMatches(
                engine, lin, label: "plain \(dtype) \(shape) x\(tokens)", tokens: tokens)
        }
    }

    /// Fewer tokens than a block takes run as single rows, with the same bits.
    @Test func shortTablesKeepTheOrder() throws {
        let engine = try Self.engine()
        let lin = MetalKernelTests.quantizedLinear(engine, bits: 4, pad: 0, outDim: 70, inDim: 256, group: 64)
        var kernels: [String] = []
        engine.gemvBatchKernelObserver = { kernels.append($0) }
        try MetalKernelTests.expectBatchMatches(engine, lin, label: "3 tokens", tokens: 3)
        #expect(kernels == ["gemv_affine_ordered_batch_q4"])
    }

    @Test func plainRowKeepsCancellationOrder() throws {
        let engine = try Self.engine()
        for dtype: UInt32 in [0, 1, 2] {
            let values = [Float](repeating: 1, count: 32)
            let data: Data
            switch dtype {
            case 0: data = values.withUnsafeBytes { Data($0) }
            case 1: data = values.map { Float16($0) }.withUnsafeBytes { Data($0) }
            default: data = values.map(MetalKernelTests.bf16).withUnsafeBytes { Data($0) }
            }
            let w = engine.makeBuffer(data)
            let lin = MetalShardStore.GPULinear(
                wBuffer: w, sBuffer: w, bBuffer: w, outDim: 1, inDim: 32,
                isQuantized: false, plainDtype: dtype)
            var inputs = [Float](repeating: 0, count: 32)
            inputs[0] = 16_777_216; inputs[1] = 1; inputs[2] = -16_777_216; inputs[3] = 3
            let x = engine.makeBuffer(inputs), y = engine.makeBuffer([Float.nan])
            _ = try MetalKernelTests.runEncoded(engine) { enc in
                try engine.encodeGemv(enc, lin, x: x, y: y, yOff: 0)
            }
            #expect(MetalKernelTests.floats(y, 1).map(\.bitPattern) == [Float(3).bitPattern])
        }
    }

    /// A fused dequantization followed by one fused product per input is the
    /// contract, independently of whether a matrix kernel is available.
    @Test(arguments: [4, 8])
    func quantizedRowMatchesFmaReference(bits: Int) throws {
        let engine = try Self.engine()
        let outputs = 3, inputs = 96, group = 32, perWord = 32 / bits
        var rng = MetalKernelTests.Rand(7331)
        let packed = (0..<outputs * inputs / perWord).map { _ in rng.next32() }
        let scales = (0..<outputs * inputs / group).map { _ in rng.float() * 0.1 }
        let biases = (0..<scales.count).map { _ in rng.float() * 0.05 }
        let x = (0..<inputs).map { _ in rng.float() }
        let expected = (0..<outputs).map { row -> UInt32 in
            var sum: Float = 0
            for k in 0..<inputs {
                let word = packed[row * inputs / perWord + k / perWord]
                let code = Float((word >> UInt32(bits * (k % perWord))) & UInt32((1 << bits) - 1))
                let g = row * inputs / group + k / group
                let weight = biases[g].addingProduct(scales[g], code)
                sum = sum.addingProduct(x[k], weight)
            }
            return sum.bitPattern
        }
        for useFast in [false, true] {
            let actual = try engine.gemvQuantized(
                x: x, packed: packed.withUnsafeBytes { Data($0) },
                scales: scales.withUnsafeBytes { Data($0) }, biases: biases.withUnsafeBytes { Data($0) },
                outDim: outputs, inDim: inputs, groupSize: group, bits: bits, scalesType: .f32,
                useFast: useFast)
            #expect(actual.map(\.bitPattern) == expected)
        }
    }

    /// No matrix support, unaligned tensors, narrow groups, odd plain input
    /// widths and a table split must all retain the ordered row arithmetic.
    @Test func fallbacksAndTableSplitsKeepTheOrder() throws {
        let engine = try Self.engine()
        engine.simdgroupMatrixSupported = false
        for bits in [4, 8] {
            for scalesType: UInt32 in [0, 1, 2] {
                let lin = MetalKernelTests.quantizedLinear(
                    engine, bits: bits, pad: 2, outDim: 37, inDim: 120, group: 8, scalesType: scalesType)
                try MetalKernelTests.expectBatchMatches(engine, lin, label: "unaligned q\(bits)", tokens: 9)
            }
        }
        for dtype: UInt32 in [0, 1, 2] {
            let lin = MetalKernelTests.plainLinear(engine, dtype: dtype, pad: 2, outDim: 37, inDim: 127)
            try MetalKernelTests.expectBatchMatches(engine, lin, label: "odd plain \(dtype)", tokens: 9)
        }
        let lin = MetalKernelTests.quantizedLinear(engine, bits: 4, pad: 0, outDim: 3, inDim: 32)
        try MetalKernelTests.expectBatchMatches(engine, lin, label: "one token", tokens: 1)
        try MetalKernelTests.expectBatchMatches(
            engine, lin, label: "513 tokens", tokens: 513, expectedBatchDispatches: 2)
    }

    /// Decode's shared dispatch over many experts gives each expert's own bits.
    @Test(arguments: [4, 8])
    func multiGemvKeepsTheOrder(bits: Int) throws {
        let engine = try Self.engine()
        for scalesType: UInt32 in [0, 1, 2] {
            let lins = (0..<5).map {
                MetalKernelTests.quantizedLinear(engine, bits: bits, pad: 4 * $0, outDim: 40 + 8 * $0,
                                                 scalesType: scalesType, seed: UInt64($0))
            }
            try MetalKernelTests.expectGemvsMatch(
                engine, MetalKernelTests.gemvJobs(lins, rows: [40, 17, 56, 1, 72]),
                label: "q\(bits) scales \(scalesType)", batchedDispatches: 1)
        }
        let many = (0..<25).map {
            MetalKernelTests.quantizedLinear(engine, bits: bits, pad: 0, outDim: 3, seed: UInt64($0))
        }
        try MetalKernelTests.expectGemvsMatch(
            engine, MetalKernelTests.gemvJobs(many), label: "q\(bits) 25 ordered slices", batchedDispatches: 2)
    }

    /// A group too short for the four-word loads runs one dispatch per tensor
    /// on the byte-loading kernel, still in order.
    @Test func shortGroupsKeepTheOrder() throws {
        let engine = try Self.engine()
        let lins = (0..<3).map {
            MetalKernelTests.quantizedLinear(engine, bits: 4, pad: 0, outDim: 20, inDim: 96, group: 8, seed: UInt64($0))
        }
        try MetalKernelTests.expectGemvsMatch(
            engine, MetalKernelTests.gemvJobs(lins), label: "q4 groups of 8", batchedDispatches: 3)
    }

    /// The point of it: the fast chunked prefill and the token-by-token path
    /// agree in every bit of the logits, however the prompt is split.
    @Test(arguments: ["tiny-model-q4", "tiny-model-q35", "tiny-model-qwen4"])
    func chunkedPrefillEqualsTokenMajorBitwise(modelName: String) throws {
        let dir = try BatchedGemvTests.repacked(modelName)
        defer { try? FileManager.default.removeItem(at: dir) }
        let tokens = try SafetensorsFile(
            url: LayerMajorPrefillTests.fixturesDir.appendingPathComponent("tiny_forward_qwen4.safetensors"))
            .ints("input_ids")
        func model() throws -> QwenMetalModel {
            let m = try QwenMetalModel(modelDir: dir, cacheBudgetGB: 0.05)
            m.engine.gemvOrdered = true
            m.engine.gemvBlocks = true
            m.engine.concurrentDispatch = true
            return m
        }
        let reference = try model()
        guard reference.engine.simdgroupMatrixSupported else { return }
        reference.prefillMode = .tokenMajor
        let expected = try reference.step(tokens, state: QwenCPUModel.DecodeState())
        #expect(expected.allSatisfy { $0.isFinite })
        var kernels = Set<String>()
        for minSlots in [2, 5] {
            for (chunk, sweep) in [(64, 64), (24, 24), (16, 64), (8, 8)] {
                let m = try model()
                m.engine.gemvBlockMinSlots = minSlots
                m.engine.gemvBatchKernelObserver = { kernels.insert($0) }
                m.prefillMode = .layerMajor(chunkTokens: chunk)
                m.prefillSweepOverride = sweep
                let logits = try m.step(tokens, state: QwenCPUModel.DecodeState())
                let same = zip(logits, expected).filter { $0.bitPattern == $1.bitPattern }.count
                #expect(same == expected.count,
                        "\(modelName) min \(minSlots) chunk \(chunk) sweep \(sweep): \(same) of \(expected.count) logits equal")
            }
        }
        #expect(kernels.contains { $0.hasPrefix("gemm_block") }, "ran \(kernels)")
    }
}
