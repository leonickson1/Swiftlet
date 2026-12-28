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
    let known = ["--model", "--port", "--cache-gb"]
    var args = arguments.makeIterator()
    while let flag = args.next() {
        guard known.contains(flag) else { throw ServerArgumentError.unknownFlag(flag) }
        guard let value = args.next() else { throw ServerArgumentError.missingValue(flag) }
        if value.hasPrefix("--") {
            if !known.contains(value) { throw ServerArgumentError.unknownFlag(value) }
            throw ServerArgumentError.missingValue(flag)
        }
    }
}
