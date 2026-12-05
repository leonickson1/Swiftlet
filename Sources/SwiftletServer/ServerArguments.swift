import Foundation

enum ServerArgumentError: Error, Equatable, CustomStringConvertible {
    case unknownFlag(String)
    case missingValue(String)

    var description: String {
        switch self {
        case .unknownFlag(let flag): "unknown flag \(String(reflecting: flag))"
        case .missingValue(let flag): "missing value for \(flag)"
        }
    }
}

/// Validate the flag names before reading values or loading the model.
/// The existing numeric flag parser remains responsible for ranges and types.
func validateServerFlags(_ arguments: ArraySlice<String>) throws {
    let valued = ["--model", "--model-name", "--port", "--cache-gb"]
    let switches = ["--no-startup-fill"]
    var args = arguments.makeIterator()
    while let flag = args.next() {
        if switches.contains(flag) { continue }
        guard valued.contains(flag) else { throw ServerArgumentError.unknownFlag(flag) }
        guard let value = args.next() else { throw ServerArgumentError.missingValue(flag) }
        if value.hasPrefix("--") {
            if !(valued + switches).contains(value) { throw ServerArgumentError.unknownFlag(value) }
            throw ServerArgumentError.missingValue(flag)
        }
        if flag == "--model-name", value.allSatisfy(\.isWhitespace) {
            throw ServerArgumentError.missingValue(flag)
        }
    }
}

/// Name the checkpoint clients picked, even if several share an architecture.
func servedModelID(for directory: URL, override: String?) -> String {
    if let override { return override }
    let name = directory.standardizedFileURL.lastPathComponent
    let suffix = ".qpack"
    guard name.hasSuffix(suffix), name != suffix else { return name }
    return String(name.dropLast(suffix.count))
}
