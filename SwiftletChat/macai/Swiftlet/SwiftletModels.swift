//
//  SwiftletModels.swift
//  Swiftlet Chat
//
//  Finds Swiftlet model containers (.qpack folders) on disk. Added in the
//  Swiftlet Chat fork of macai.
//

import Foundation

enum SwiftletModels {
    static let extraFoldersKey = "swiftletModelFolders"

    /// Where models are looked for: ~/models (the folder the Swiftlet README
    /// downloads into) plus any folders the user added.
    static var searchFolders: [URL] {
        let home = FileManager.default.homeDirectoryForCurrentUser
        var folders = [home.appendingPathComponent("models")]
        for path in UserDefaults.standard.stringArray(forKey: extraFoldersKey) ?? [] {
            folders.append(URL(fileURLWithPath: path))
        }
        return folders
    }

    /// A model container holds a manifest.json and a config.json.
    static func isModel(_ url: URL) -> Bool {
        let fm = FileManager.default
        return fm.fileExists(atPath: url.appendingPathComponent("manifest.json").path)
            && fm.fileExists(atPath: url.appendingPathComponent("config.json").path)
    }

    /// Model folders found in the search folders (and the folders themselves
    /// when they are models), sorted by name.
    static func discover() -> [URL] {
        var found: [URL] = []
        for folder in searchFolders {
            if isModel(folder) {
                found.append(folder)
                continue
            }
            let children = (try? FileManager.default.contentsOfDirectory(
                at: folder,
                includingPropertiesForKeys: [.isDirectoryKey],
                options: [.skipsHiddenFiles]
            )) ?? []
            found += children.filter(isModel)
        }
        var seen = Set<String>()
        return found
            .map { $0.standardizedFileURL }
            .filter { seen.insert($0.path).inserted }
            .sorted { $0.lastPathComponent.localizedStandardCompare($1.lastPathComponent) == .orderedAscending }
    }

    /// "qwen3-next-80b.qpack" -> "qwen3-next-80b"
    static func displayName(_ path: String) -> String {
        let name = URL(fileURLWithPath: path).lastPathComponent
        return name.hasSuffix(".qpack") ? String(name.dropLast(".qpack".count)) : name
    }

    /// Size on disk in GB, for the model picker.
    static func sizeGB(_ url: URL) -> Double? {
        guard let enumerator = FileManager.default.enumerator(
            at: url,
            includingPropertiesForKeys: [.totalFileAllocatedSizeKey],
            options: [.skipsHiddenFiles]
        ) else { return nil }
        var bytes = 0
        for case let file as URL in enumerator {
            bytes += (try? file.resourceValues(forKeys: [.totalFileAllocatedSizeKey]).totalFileAllocatedSize) ?? 0
        }
        return Double(bytes) / 1_000_000_000
    }
}

/// Service icons. Swiftlet Chat draws system symbols instead of macai's
/// bundled provider logos.
enum ServiceIcon {
    static func symbol(for type: String?) -> String {
        type == "swiftlet" ? "cpu" : "server.rack"
    }
}
