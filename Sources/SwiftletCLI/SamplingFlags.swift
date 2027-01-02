import SwiftletCore

/// A sampling flag given together with one it contradicts.
struct SamplingFlagConflict: Error, Equatable, CustomStringConvertible {
    let flag: String
    let other: String

    var description: String { "\(flag) cannot be used with \(other)" }
}

/// `--temperature`, `--top-p` and `--seed`, with the server's ranges: any
/// finite number for the first two and a signed 64-bit integer for the seed.
struct SamplingFlags: Equatable {
    var temperature: Float?
    var topP: Float?
    var seed: UInt64?
    var greedy = false

    init(_ args: [String]) throws {
        func value<T: LosslessStringConvertible & Comparable>(
            _ flag: String, _ unused: T, in range: ClosedRange<T>
        ) throws -> T? {
            guard args.contains(flag) else { return nil }
            return try parseNumericFlag(args, flag, default: unused, in: range)
        }
        let finite = -Float.greatestFiniteMagnitude...Float.greatestFiniteMagnitude
        temperature = try value("--temperature", 0, in: finite)
        topP = try value("--top-p", 0, in: finite)
        seed = try value("--seed", Int64(0), in: Int64.min...Int64.max).map { UInt64(bitPattern: $0) }
        greedy = args.contains("--greedy")
        if greedy, let flag = ["--temperature", "--top-p"].first(where: args.contains) {
            throw SamplingFlagConflict(flag: "--greedy", other: flag)
        }
        // A suite is always greedy, so that two runs see identical routing.
        if args.contains("--prompts-file"),
           let flag = ["--temperature", "--top-p", "--seed"].first(where: args.contains) {
            throw SamplingFlagConflict(flag: "--prompts-file", other: flag)
        }
    }

    /// Chat's settings: as on the server, explicit values override the
    /// defaults and a temperature of zero or less is greedy.
    func chatOptions(thinking: Bool, qwen4: Bool) -> SwiftletSession.GenerationOptions {
        var options = SwiftletSession.GenerationOptions.chat(
            thinking: thinking, qwen4: qwen4, greedy: greedy || (temperature ?? 1) <= 0)
        if let temperature, temperature > 0 { options.temperature = temperature }
        if let topP { options.topP = topP }
        options.seed = seed
        return options
    }

    /// `generate` takes the top token unless a flag asks for sampling. Nil
    /// keeps that plain argmax, which benchmarks compare token for token.
    var generateOptions: SwiftletSession.GenerationOptions? {
        guard !greedy, (temperature ?? 1) > 0,
              temperature != nil || topP != nil || seed != nil else { return nil }
        return chatOptions(thinking: false, qwen4: false)
    }
}
