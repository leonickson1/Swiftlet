import Foundation
import SwiftletCore
import Testing
@testable import SwiftletCLI

@Suite struct BenchTests {
    @Test func arguments() throws {
        let defaults = try BenchOptions(["model"])
        #expect(defaults.runs == 3 && defaults.cacheGB == 8 && !defaults.json)
        let opts = try BenchOptions(["--json", "a model", "--cache-gb", "0.4", "--runs", "2"])
        #expect(opts.modelDir == "a model")
        #expect(opts.runs == 2 && opts.cacheGB == 0.4 && opts.json)
        for bad in [[], ["--json"], ["m", "n"], ["m", "--gpu"], ["m", "--runs"],
                    ["m", "--runs", "0"], ["m", "--runs", "-1"], ["m", "--runs", "1.5"],
                    ["m", "--cache-gb", "nan"], ["m", "--cache-gb", "0"],
                    ["m", "--runs", "1", "--runs", "2"]] {
            #expect(throws: (any Error).self) { try BenchOptions(bad[...]) }
        }
    }

    @Test func mediansAreIndependentForEachMetric() throws {
        let a = BenchTiming(ttftSeconds: 3, prefill: 10, decode: 4)
        let b = BenchTiming(ttftSeconds: 1, prefill: 14, decode: 1)
        let c = BenchTiming(ttftSeconds: 2, prefill: 5, decode: 2)
        let odd = try BenchResult(promptTokens: 16, samples: [a, b, c], minimumResidency: 1)
        let even = try BenchResult(promptTokens: 503, samples: [a, b], minimumResidency: nil)
        #expect(odd.median == BenchTiming(ttftSeconds: 2, prefill: 10, decode: 2))
        #expect(even.median == BenchTiming(ttftSeconds: 2, prefill: 12, decode: 2.5))
        let one = try BenchResult(promptTokens: 16, samples: [c], minimumResidency: 1)
        #expect(one.median == c)
        #expect(throws: BenchError.self) {
            try BenchResult(promptTokens: 16, samples: [], minimumResidency: nil)
        }
    }

    @Test func duplicateRoutesCountOnceAndMissingProbesStayUnknown() {
        let experts = BenchWorkingSet([
            .init(layer: 1, experts: [0, 1], outcomes: [.hit, .hit], seconds: 0),
            .init(layer: 1, experts: [0], outcomes: [.hit], seconds: 0),
            .init(layer: 2, experts: [0], outcomes: [.hit], seconds: 0),
        ])
        let fraction = experts.residency { layer, id in
            if layer == 2 { return 0.5 }
            return id == 0 ? 1 : 0
        }
        #expect(fraction == 0.5)
        #expect(experts.residency { layer, _ in layer == 2 ? nil : 1 } == nil)
        #expect(BenchWorkingSet([]).residency { _, _ in 1 } == nil)
    }

    @Test func fixedLengthGenerationAndContextLimit() throws {
        let dir = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("fixtures/tiny-model")
        let model = try QwenCPUModel(modelDir: dir)
        let generator = TextGenerator(model: model)
        let sample = try benchTiming(generator, ids: [1, 2, 3])
        #expect(sample.ttftSeconds > 0 && sample.prefill > 0 && sample.decode > 0)
        // TextGenerator clamps to the available space. A shorter decode must
        // never appear in a row labelled as a full benchmark.
        final class ShortContext: InferenceModel {
            let base: QwenCPUModel
            let contextCapacity = 4
            var config: QwenConfig { base.config }
            var modelDir: URL { base.modelDir }

            init(_ model: QwenCPUModel) { base = model }
            func step(_ tokens: [Int], state: QwenCPUModel.DecodeState) throws -> [Float] {
                try base.step(tokens, state: state)
            }
        }
        let limited = TextGenerator(model: ShortContext(model))
        #expect(throws: BenchError.self) { try benchTiming(limited, ids: [1, 2, 3]) }
    }

    @Test func reportsKeepBothLengthsAndMachineDetails() throws {
        let timing = BenchTiming(ttftSeconds: 0.5, prefill: 32, decode: 4)
        let info = SystemInfo(model: "Mac1,1", chip: nil, gpu: nil, ram: 1 << 30,
                              os: "Example OS", freeDisk: nil, version: "1.0")
        let report = try BenchReport(
            model: "Example", cacheGB: 2, sysinfo: info,
            short: BenchResult(promptTokens: 16, samples: [timing], minimumResidency: 0.99999),
            long: BenchResult(promptTokens: 503, samples: [timing], minimumResidency: nil), runs: 1)
        let text = report.markdown
        #expect(text.split(separator: "\n").filter { $0.hasPrefix("|") }.count == 3)
        #expect(text.contains("16 / 503") && text.contains("99.9% / unknown"))
        #expect(text.contains("one warmup and 1 timed run per prompt"))
        #expect(text.contains(info.report))

        let data = Data(try encodeCLIJSON(report).utf8)
        let obj = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        let sys = try #require(obj["sysinfo"] as? [String: Any])
        #expect(sys["swiftlet_version"] as? String == "1.0")
        #expect(obj["new_tokens"] as? Int == 64)
        #expect(obj["runs"] as? Int == 1)
        #expect(obj["warmups_per_prompt"] as? Int == 1)
        let long = try #require(obj["long"] as? [String: Any])
        #expect(long["prompt_tokens"] as? Int == 503)
        #expect(long["min_expert_page_residency"] is NSNull)
        let median = try #require(long["median"] as? [String: Double])
        #expect(median["decode_tokens_per_second"] == 4)
    }
}
