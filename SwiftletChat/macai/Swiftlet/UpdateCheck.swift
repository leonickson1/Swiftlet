//
//  UpdateCheck.swift
//  Swiftlet Chat
//
//  Asks GitHub at most once a day whether a newer Swiftlet release is out,
//  and the banner that says so. Added in the Swiftlet Chat fork of macai.
//

import AppKit
import SwiftUI

enum UpdateCheck {
    static let enabledKey = "updateCheckEnabled"
    static let lastCheckKey = "updateCheckLastDate"
    static let latestVersionKey = "updateCheckLatestVersion"
    static let dismissedVersionKey = "updateCheckDismissedVersion"

    static let upgradeCommands = """
        brew upgrade leonickson1/tap/swiftlet
        brew upgrade --cask leonickson1/tap/swiftlet-chat
        """

    static var appVersion: String {
        Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "0"
    }

    struct Release: Decodable {
        let tag_name: String
        let draft: Bool
        let prerelease: Bool

        /// The number in `v0.2.0`, or nil for a draft, a prerelease or any other tag.
        var version: String? {
            guard !draft, !prerelease,
                  tag_name.range(of: #"^v[0-9]+(\.[0-9]+)*$"#, options: .regularExpression) != nil
            else { return nil }
            return String(tag_name.dropFirst())
        }
    }

    /// Fetches the latest release and stores its version for the banner, unless
    /// the check is off or already ran in the last 24 hours.
    static func run(
        defaults: UserDefaults = .standard,
        now: Date = Date(),
        fetch: (URLRequest) async throws -> (Data, URLResponse) = {
            // Ephemeral: no cookies or cache kept between checks.
            try await URLSession(configuration: .ephemeral).data(for: $0)
        }
    ) async {
        guard defaults.object(forKey: enabledKey) as? Bool ?? true else { return }
        if let last = defaults.object(forKey: lastCheckKey) as? Date,
           (0..<86_400).contains(now.timeIntervalSince(last))
        {
            return
        }
        defaults.set(now, forKey: lastCheckKey)

        var request = URLRequest(url: URL(string: "https://api.github.com/repos/leonickson1/Swiftlet/releases/latest")!)
        // The defaults would send the macOS version and the user's languages.
        request.setValue("Swiftlet-Chat", forHTTPHeaderField: "User-Agent")
        request.setValue("en", forHTTPHeaderField: "Accept-Language")
        guard let (data, response) = try? await fetch(request),
              (response as? HTTPURLResponse)?.statusCode == 200,
              let version = (try? JSONDecoder().decode(Release.self, from: data))?.version
        else { return }
        defaults.set(version, forKey: latestVersionKey)
    }

    static func shouldShow(latest: String, dismissed: String, current: String = appVersion) -> Bool {
        latest != dismissed && latest.compare(current, options: .numeric) == .orderedDescending
    }
}

struct UpdateBanner: View {
    @AppStorage(UpdateCheck.enabledKey) private var enabled = true
    @AppStorage(UpdateCheck.latestVersionKey) private var latest = ""
    @AppStorage(UpdateCheck.dismissedVersionKey) private var dismissed = ""

    var body: some View {
        if enabled && UpdateCheck.shouldShow(latest: latest, dismissed: dismissed) {
            VStack(spacing: 0) {
                HStack(alignment: .top, spacing: 12) {
                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text("Swiftlet \(latest) is out.")
                            Link(
                                "Release notes",
                                destination: URL(
                                    string: "https://github.com/leonickson1/Swiftlet/releases/tag/v\(latest)")!
                            )
                        }
                        Text(UpdateCheck.upgradeCommands)
                            .font(.system(.caption, design: .monospaced))
                            .textSelection(.enabled)
                    }
                    Spacer()
                    Button("Copy") {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(UpdateCheck.upgradeCommands, forType: .string)
                    }
                    .help("Copy the upgrade commands")
                    Button {
                        dismissed = latest
                    } label: {
                        Image(systemName: "xmark")
                    }
                    .buttonStyle(.plain)
                    .help("Hide until the next release")
                    .accessibilityLabel("Dismiss")
                }
                .padding(10)
                Divider()
            }
            .background(.bar)
        }
    }
}
