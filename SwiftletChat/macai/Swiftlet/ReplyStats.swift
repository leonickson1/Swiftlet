//
//  ReplyStats.swift
//  Swiftlet Chat
//
//  The speed line under a reply: how long the first token took, how many
//  tokens came and how fast. Added in the Swiftlet Chat fork of macai.
//

import Foundation

struct ReplyStats: Codable, Equatable {
    /// `usage.completion_tokens` from the server.
    var tokens: Int?
    /// Tokens divided by the time from the first delta to the last.
    var tokensPerSecond: Double?
    /// From sending the request to the first content or reasoning delta.
    var secondsToFirstToken: Double?

    /// For example "40 tokens, 8.6 tok/s, first token 1.1 s"; nil with nothing to say.
    var line: String? {
        var parts: [String] = []
        if let tokens { parts.append(tokens == 1 ? "1 token" : "\(tokens) tokens") }
        if let tokensPerSecond { parts.append(String(format: "%.1f tok/s", tokensPerSecond)) }
        if let secondsToFirstToken { parts.append(String(format: "first token %.1f s", secondsToFirstToken)) }
        return parts.isEmpty ? nil : parts.joined(separator: ", ")
    }
}

/// Times one streamed Chat Completions reply from its server-sent events.
/// Times are seconds on a clock that only moves forward.
struct ReplyMeter {
    private let sentAt: TimeInterval
    private var firstDeltaAt: TimeInterval?
    private var lastDeltaAt: TimeInterval?
    private var tokens: Int?

    init(sentAt: TimeInterval = ProcessInfo.processInfo.systemUptime) {
        self.sentAt = sentAt
    }

    /// Takes the JSON of one `data:` event. Anything else is ignored.
    mutating func read(_ event: Data, at now: TimeInterval = ProcessInfo.processInfo.systemUptime) {
        guard let json = (try? JSONSerialization.jsonObject(with: event)) as? [String: Any] else { return }
        if let count = (json["usage"] as? [String: Any])?["completion_tokens"] as? Int {
            tokens = count
        }
        let delta = (json["choices"] as? [[String: Any]])?.first?["delta"] as? [String: Any]
        // Swiftlet streams reasoning as reasoning_content; some servers say reasoning.
        let hasText = ["content", "reasoning_content", "reasoning"].contains {
            !((delta?[$0] as? String) ?? "").isEmpty
        }
        if hasText {
            firstDeltaAt = firstDeltaAt ?? now
            lastDeltaAt = now
        }
    }

    var stats: ReplyStats {
        var speed: Double?
        // One delta has no duration to divide by.
        if let tokens, let firstDeltaAt, let lastDeltaAt, lastDeltaAt > firstDeltaAt {
            speed = Double(tokens) / (lastDeltaAt - firstDeltaAt)
        }
        return ReplyStats(
            tokens: tokens,
            tokensPerSecond: speed,
            secondsToFirstToken: firstDeltaAt.map { $0 - sentAt }
        )
    }
}
