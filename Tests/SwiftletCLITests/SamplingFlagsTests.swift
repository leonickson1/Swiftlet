import Testing
@testable import SwiftletCLI
@testable import SwiftletCore

@Suite struct SamplingFlagsTests {
    @Test func absentFlagsKeepTheDefaults() throws {
        let flags = try SamplingFlags(["chat", "model"])
        let options = flags.chatOptions(thinking: false, qwen4: false)
        #expect(options.temperature == 0.7 && options.topP == 0.8 && options.seed == nil)
        #expect(flags.generateOptions == nil)
    }

    @Test func explicitValuesOverrideTheThinkingDefaults() throws {
        let defaults = try SamplingFlags([]).chatOptions(thinking: true, qwen4: true)
        #expect(defaults.temperature == 1 && defaults.topP == 0.95)
        let options = try SamplingFlags(["--temperature", "0.2", "--top-p", "0.5"])
            .chatOptions(thinking: true, qwen4: true)
        #expect(options.temperature == 0.2 && options.topP == 0.5)
        #expect(options.presencePenalty == defaults.presencePenalty)
    }

    @Test func aNegativeSeedKeepsItsBitsAsOnTheServer() throws {
        #expect(try SamplingFlags(["--seed", "-1"]).seed == .max)
        #expect(try SamplingFlags(["--seed", "42"]).seed == 42)
    }

    @Test(arguments: ["0", "-1"]) func zeroOrNegativeTemperatureIsGreedy(_ value: String) throws {
        let flags = try SamplingFlags(["--temperature", value, "--seed", "1"])
        let options = flags.chatOptions(thinking: false, qwen4: false)
        #expect(options.temperature == 0 && options.presencePenalty == 0)
        #expect(flags.generateOptions == nil)
    }

    @Test(arguments: [["--temperature", "0.5"], ["--top-p", "0.5"], ["--seed", "1"]])
    func anySamplingFlagMakesGenerateSample(_ args: [String]) throws {
        let options = try #require(try SamplingFlags(args).generateOptions)
        #expect(options.temperature > 0)
    }

    @Test func greedyAllowsASeedButNotATemperatureOrTopP() throws {
        #expect(try SamplingFlags(["--greedy", "--seed", "1"]).generateOptions == nil)
        for flag in ["--temperature", "--top-p"] {
            #expect(throws: SamplingFlagConflict(flag: "--greedy", other: flag)) {
                try SamplingFlags([flag, "0.5", "--greedy"])
            }
        }
    }
}
