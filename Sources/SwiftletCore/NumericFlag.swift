/// A numeric command-line flag whose value is missing, malformed or out of range.
public struct NumericFlagError: Error, Equatable, CustomStringConvertible {
    public let flag: String
    public let value: String?

    public var description: String {
        guard let value else { return "missing value for \(flag)" }
        return "invalid value \"\(value)\" for \(flag)"
    }
}

/// Accepted `--cache-gb` values. The upper bound keeps the budget in bytes within `Int`.
public let cacheGBRange: ClosedRange<Double> = Double.leastNonzeroMagnitude...8e9

/// The value after `flag` in `args`, or `defaultValue` when the flag is absent.
/// Throws `NumericFlagError` when the flag is there but its value is not in `range`.
public func parseNumericFlag<T: LosslessStringConvertible & Comparable>(
    _ args: [String], _ flag: String, default defaultValue: T, in range: ClosedRange<T>
) throws -> T {
    guard let i = args.firstIndex(of: flag) else { return defaultValue }
    guard i + 1 < args.count else { throw NumericFlagError(flag: flag, value: nil) }
    guard let value = T(args[i + 1]), range.contains(value) else {
        throw NumericFlagError(flag: flag, value: args[i + 1])
    }
    return value
}
