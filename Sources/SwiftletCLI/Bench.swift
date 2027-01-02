import Foundation
import SwiftletCore
import Tokenizers

struct BenchOptions: Equatable {
    let modelDir: String
    let cacheGB: Double
    let runs: Int
    let json: Bool

    init(_ args: ArraySlice<String>) throws {
        var rest = args
        var dir: String?
        var flags = Set<String>()
        while let arg = rest.popFirst() {
            if !arg.hasPrefix("-") {
                guard dir == nil else {
                    throw ReportArgumentError.unexpectedArgument(command: "bench", argument: arg)
                }
                dir = arg
                continue
            }
            guard flags.insert(arg).inserted else { throw BenchError("repeated flag \(arg)") }
            switch arg {
            case "--cache-gb", "--runs": _ = rest.popFirst() // parsed and checked below
            case "--json": break
            default: throw ReportArgumentError.unknownFlag(command: "bench", flag: arg)
            }
        }
        cacheGB = try parseNumericFlag(Array(args), "--cache-gb", default: 8, in: cacheGBRange)
        runs = try parseNumericFlag(Array(args), "--runs", default: 3, in: 1...Int.max)
        guard let dir, !dir.isEmpty else { throw BenchError("missing model directory for bench") }
        modelDir = dir
        json = flags.contains("--json")
    }
}

struct BenchError: Error, CustomStringConvertible {
    let description: String
    init(_ message: String) { description = message }
}

/// Keep prompt text and decode length fixed across machines. The short
/// completion is from BENCH_QWEN36_35B_M4MAX.md. Neither uses a chat template.
enum BenchPrompt {
    static let newTokens = 64
    static let short = "The fieldfare is a large thrush that breeds across northern Europe and winters in"
    static let long = """
    For a week in November we followed a flock of fieldfares along the river. Each morning we started \
    at the same bend before sunrise. The water was low enough to cross in boots. On the far bank an \
    old orchard ran uphill to a line of beech trees, and beyond them lay a patchwork of wet fields. \
    The birds spent the first hour feeding on fallen apples. From a distance it was easy to mistake \
    the dark shapes under the branches for clods of earth. Then a dog would come through the gate \
    and the whole slope would rise into the air.

    We tried to count them on the ground. There were always several hidden behind the trunks, and \
    others kept moving between rows. One of us suggested taking photographs just as the flock crossed \
    the hedge. That afternoon we set up a camera on the bridge. The first photograph showed mostly \
    sky. In the second the birds overlapped so closely that we could only guess how many there were. \
    By the third attempt we had learned to wait until the leaders had turned back towards the river. \
    The flock stretched into a thin arc and for a moment every bird was visible.

    Back at the house we laid a sheet of tracing paper over the print and marked each bird with a \
    pencil. We counted twice, starting at opposite ends. Our totals differed by three. Two marks were \
    leaves caught by the wind, and a bird at the edge of the frame had almost disappeared against \
    the dark roof of the mill. We wrote the final number in the notebook beside the time, the wind \
    direction and a sketch of the route across the fields.

    We returned the next morning with the camera set to take several pictures a second. By laying \
    the pictures side by side we could follow a single bird as it moved from the front of the group \
    to the back. A gap in one frame closed in the next. When we played the sequence backwards, the \
    outline of the flock looked almost the same, yet the individual birds had changed places many \
    times before they reached the far bank. We drew the path of each bird in a different colour \
    and pinned the chart beside the window.

    On the last morning the ground was white with frost. We reached the bridge in time to hear a \
    few calls from the orchard, but the birds did not fly down to the river. They climbed above \
    the trees in small groups and headed out over the ridge. For the first time we could see how \
    the separate groups joined one another. The most surprising part of the flight was
    """
}

struct BenchTiming: Encodable, Equatable {
    let ttftSeconds: Double
    let prefill: Double
    let decode: Double

    enum CodingKeys: String, CodingKey {
        case ttftSeconds = "ttft_seconds"
        case prefill = "prefill_tokens_per_second"
        case decode = "decode_tokens_per_second"
    }
}

struct BenchResult: Encodable {
    let promptTokens: Int
    let samples: [BenchTiming]
    let median: BenchTiming
    let minimumResidency: Double?

    enum CodingKeys: String, CodingKey {
        case promptTokens = "prompt_tokens"
        case samples, median
        case minimumResidency = "min_expert_page_residency"
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(promptTokens, forKey: .promptTokens)
        try container.encode(samples, forKey: .samples)
        try container.encode(median, forKey: .median)
        try container.encode(minimumResidency, forKey: .minimumResidency)
    }

    init(promptTokens: Int, samples: [BenchTiming], minimumResidency: Double?) throws {
        guard !samples.isEmpty else { throw BenchError("no timed samples") }
        func middle(_ key: KeyPath<BenchTiming, Double>) -> Double {
            let values = samples.map { $0[keyPath: key] }.sorted()
            let i = values.count / 2
            return values.count % 2 == 0 ? (values[i - 1] + values[i]) / 2 : values[i]
        }
        self.promptTokens = promptTokens
        self.samples = samples
        self.minimumResidency = minimumResidency
        median = BenchTiming(ttftSeconds: middle(\.ttftSeconds), prefill: middle(\.prefill),
                             decode: middle(\.decode))
    }
}

struct BenchReport: Encodable {
    let model: String
    let cacheGB: Double
    let sysinfo: SystemInfo
    let short: BenchResult
    let long: BenchResult
    let runs: Int
    let newTokens = BenchPrompt.newTokens
    let warmupsPerPrompt = 1

    enum CodingKeys: String, CodingKey {
        case model, sysinfo, short, long, runs
        case warmupsPerPrompt = "warmups_per_prompt"
        case cacheGB = "cache_gb"
        case newTokens = "new_tokens"
    }

    var markdown: String {
        func pair(_ key: KeyPath<BenchTiming, Double>) -> String {
            String(format: "%.3f / %.3f", short.median[keyPath: key], long.median[keyPath: key])
        }
        func pages(_ result: BenchResult) -> String {
            guard let f = result.minimumResidency else { return "unknown" }
            return f == 1 ? "100%" : String(format: "%.1f%%", floor(1000 * f) / 10)
        }
        return """
        Metal, greedy, \(newTokens) new tokens. Short / long medians with one warmup and \(runs) timed \(runs == 1 ? "run" : "runs") per prompt.
        Page cache shows the lowest residency of the warmup experts before a run.

        | Model | Cache (GiB) | Prompt tokens | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Page cache |
        |---|---:|---:|---:|---:|---:|---:|
        | \(model) | \(cacheGB) | \(short.promptTokens) / \(long.promptTokens) | \(pair(\.ttftSeconds)) | \(pair(\.prefill)) | \(pair(\.decode)) | \(pages(short)) / \(pages(long)) |

        ```
        \(sysinfo.report)
        ```
        """
    }
}

/// A hot expert counts once even if it was used by every generated token.
/// Probe before the timed run, never on the critical path of a measured read.
struct BenchWorkingSet {
    private var layers: [Int: Set<Int>] = [:]

    init(_ records: [ExpertFetchTrace.FetchRecord]) {
        for record in records {
            layers[record.layer, default: []].formUnion(record.experts)
        }
    }

    func residency(_ probe: (Int, Int) -> Double?) -> Double? {
        var sum = 0.0
        var count = 0
        for (layer, experts) in layers {
            for expert in experts {
                guard let fraction = probe(layer, expert) else { return nil }
                sum += fraction
                count += 1
            }
        }
        return count == 0 ? nil : sum / Double(count)
    }
}

func benchTiming(_ generator: TextGenerator, ids: [Int]) throws -> BenchTiming {
    let start = ProcessInfo.processInfo.systemUptime
    var first: Double?
    let stats = try generator.generate(promptIds: ids, maxNew: BenchPrompt.newTokens) { _ in
        if first == nil { first = ProcessInfo.processInfo.systemUptime - start }
        return true
    }
    guard let first, stats.generatedTokens == BenchPrompt.newTokens else {
        throw BenchError("expected \(BenchPrompt.newTokens) new tokens, got \(stats.generatedTokens)")
    }
    guard stats.prefillSeconds > 0, stats.decodeSeconds > 0 else {
        throw BenchError("invalid prefill or decode duration")
    }
    return BenchTiming(ttftSeconds: first, prefill: Double(ids.count) / stats.prefillSeconds,
                       decode: Double(stats.generatedTokens) / stats.decodeSeconds)
}

private func benchmark(_ model: QwenMetalModel, ids: [Int], options: BenchOptions) throws -> BenchResult {
    let generator = TextGenerator(model: model)
    // Keep the model loaded. Each call to generate starts at position zero.
    // Also empty the expert pool between runs, leaving the OS page cache alone.
    func resetCache() throws {
        guard let previous = model.expertCache else { return }
        model.resizeCache(toGB: options.cacheGB)
        guard model.expertCache !== previous else { throw BenchError("could not reset the expert cache") }
    }

    try resetCache()
    let trace = ExpertFetchTrace()
    do {
        model.expertCache?.trace = trace
        defer { model.expertCache?.trace = nil }
        FileHandle.standardError.write(Data("bench: \(ids.count) tokens, warming up\n".utf8))
        _ = try benchTiming(generator, ids: ids)
    }
    let experts = BenchWorkingSet(trace.drain())
    let reader = model.expertCache == nil ? nil : try? QpackExpertReader(containerDir: model.modelDir)
    var minimum: Double? = 1
    var samples: [BenchTiming] = []
    for run in 0..<options.runs {
        let message = "bench: \(ids.count) tokens, run \(run + 1)/\(options.runs)\n"
        FileHandle.standardError.write(Data(message.utf8))
        try resetCache()
        if let current = minimum {
            minimum = experts.residency { reader?.pageCacheResidentFraction(layer: $0, expert: $1) }
                .map { min($0, current) }
        }
        samples.append(try benchTiming(generator, ids: ids))
    }
    return try BenchResult(promptTokens: ids.count, samples: samples, minimumResidency: minimum)
}

func runBench(_ options: BenchOptions) async throws {
    // Keep initialization and runtime diagnostics out of the pasteable report.
    let output = try reserveAnswerOutput()
    defer {
        fflush(stdout)
        _ = dup2(output.fileDescriptor, STDOUT_FILENO)
    }
    let dir = URL(fileURLWithPath: options.modelDir, isDirectory: true)
    let tokenizer = try await AutoTokenizer.from(modelFolder: dir)
    let model = try QwenMetalModel(modelDir: dir, cacheBudgetGB: options.cacheGB)
    let short = tokenizer.encode(text: BenchPrompt.short)
    let long = tokenizer.encode(text: BenchPrompt.long)
    for ids in [short, long] {
        let room = try ContextWindow(maximumTokens: model.contextCapacity)
            .admittedMaxNew(processedTokens: 0, incomingTokens: ids.count, requestedMaxNew: BenchPrompt.newTokens)
        guard room == BenchPrompt.newTokens else {
            throw BenchError("context too short for \(ids.count) prompt and \(BenchPrompt.newTokens) new tokens")
        }
    }

    let config = model.config
    var details = "\(config.numHiddenLayers) layers, \(config.numExperts) experts"
    // Report the packed experts' precision without printing any local paths.
    if let data = try? Data(contentsOf: dir.appendingPathComponent("manifest.json")),
       let manifest = try? JSONDecoder().decode(Qpack.Manifest.self, from: data),
       let bits = manifest.quantBits {
        details += ", \(bits)-bit"
        if let group = manifest.quantGroupSize { details += ", group \(group)" }
    }
    let report = try BenchReport(
        model: "\(config.modelType) (\(details))",
        cacheGB: options.cacheGB, sysinfo: .current(modelsDirectory: dir),
        short: benchmark(model, ids: short, options: options),
        long: benchmark(model, ids: long, options: options), runs: options.runs)
    let text = options.json ? try encodeCLIJSON(report) : report.markdown
    try output.write(contentsOf: Data((text + "\n").utf8))
}
