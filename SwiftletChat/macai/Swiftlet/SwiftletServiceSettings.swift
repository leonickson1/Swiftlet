//
//  SwiftletServiceSettings.swift
//  Swiftlet Chat
//
//  The Swiftlet part of the service form: which model to run, the expert
//  cache, the reply limit, and the local server's status. Added in the
//  Swiftlet Chat fork of macai.
//

import AppKit
import SwiftUI

struct SwiftletServiceSettings: View {
    @Binding var model: String
    @ObservedObject private var server = SwiftletServer.shared
    @AppStorage(SwiftletServer.cacheGBKey) private var cacheGB: Double = SwiftletServer.defaultCacheGB
    @AppStorage(SwiftletServer.maxTokensKey) private var maxTokens: Int = SwiftletServer.defaultMaxTokens
    @State private var models: [URL] = SwiftletModels.discover()
    @State private var sizes: [String: Double] = [:]
    @State private var chooseError: String?

    @State private var installer: Process?
    @State private var progress: DownloadProgress?
    @State private var downloadError: String?
    @State private var cancelling = false

    private static let source = "https://pub-c0cfece2dbc340dbb2cd9d94310a7d68.r2.dev/qwen3.6-35b-qpack"
    private static let output = "~/models/qwen3.6-35b.qpack"
    private static let downloadCommand = "swiftlet-repack --from-url \(source) --output \(output)"
    private let labelWidth: CGFloat = 100

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            modelRow
            if models.isEmpty || installer != nil {
                noModelsHelp
            }
            Divider()
            cacheRow
            replyLimitRow
            Divider()
            serverRow
        }
        .onAppear(perform: loadSizes)
        .onDisappear(perform: cancelDownload)
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)) { _ in
            cancelDownload()
        }
    }

    // MARK: - Model

    private var modelRow: some View {
        HStack {
            Text("Model:")
                .frame(width: labelWidth, alignment: .leading)
            Picker("", selection: $model) {
                if model.isEmpty {
                    Text("None").tag("")
                }
                ForEach(models, id: \.path) { url in
                    Text(label(for: url)).tag(url.path)
                }
                if !model.isEmpty && !models.contains(where: { $0.path == model }) {
                    Text("\(SwiftletModels.displayName(model)) (missing)").tag(model)
                }
            }
            .labelsHidden()
            .frame(maxWidth: .infinity, alignment: .leading)
            Button("Choose Folder…", action: chooseFolder)
            Button {
                models = SwiftletModels.discover()
                loadSizes()
            } label: {
                Image(systemName: "arrow.clockwise")
            }
            .help("Look for models again")
        }
        .overlay(alignment: .bottomLeading) {
            if let chooseError {
                Text(chooseError)
                    .font(.caption)
                    .foregroundColor(.red)
                    .offset(x: labelWidth, y: 16)
            }
        }
    }

    private var noModelsHelp: some View {
        VStack(alignment: .leading, spacing: 6) {
            if installer != nil {
                if let progress {
                    ProgressView(value: Double(progress.done), total: Double(max(1, progress.total))) {
                        Text(progress.file)
                    }
                    Text("\(progress.done) of \(progress.total) bytes").monospacedDigit()
                } else {
                    ProgressView("Preparing download…")
                }
                Button("Cancel", action: cancelDownload).disabled(cancelling)
            } else {
                Button("Download Qwen 3.6 35B (18 GB)") { Task { await download() } }
                if let downloadError {
                    Text(downloadError).foregroundColor(.red).textSelection(.enabled)
                }
            }
            Text("Or run in Terminal:")
                .font(.callout)
                .foregroundColor(.secondary)
            HStack(alignment: .top) {
                Text(Self.downloadCommand)
                    .font(.system(.caption, design: .monospaced))
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
                Button("Copy") {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(Self.downloadCommand, forType: .string)
                }
            }
            .padding(8)
            .background(Color.secondary.opacity(0.08), in: RoundedRectangle(cornerRadius: 6))
        }
        .padding(.leading, labelWidth)
    }

    struct DownloadProgress: Decodable {
        let file: String
        let done: Int
        let total: Int
    }

    private func cancelDownload() {
        guard let installer, installer.isRunning else { return }
        cancelling = true
        installer.terminate()
    }

    private func download() async {
        guard installer == nil else { return }
        guard let executable = SwiftletServer.locateTool("swiftlet-repack") else {
            downloadError = "swiftlet-repack not found. Install Swiftlet with Homebrew."
            return
        }
        let output = (Self.output as NSString).expandingTildeInPath
        let process = Process()
        let pipe = Pipe()
        process.executableURL = executable
        process.arguments = ["--from-url", Self.source, "--output", output, "--progress-json"]
        process.standardOutput = FileHandle.nullDevice
        process.standardError = pipe
        installer = process
        downloadError = nil
        defer {
            installer = nil
            progress = nil
            cancelling = false
        }
        do {
            try process.run()
            for try await line in pipe.fileHandleForReading.bytes.lines {
                if let update = try? JSONDecoder().decode(DownloadProgress.self, from: Data(line.utf8)) {
                    progress = update
                } else {
                    downloadError = line
                }
            }
            process.waitUntilExit()
            guard !cancelling else { return }
            guard process.terminationStatus == 0, SwiftletModels.isModel(URL(fileURLWithPath: output)) else {
                downloadError = downloadError ?? "Download failed. Try again to resume."
                return
            }
            models = SwiftletModels.discover()
            model = output
            loadSizes()
        } catch {
            if process.isRunning { process.terminate() }
            downloadError = error.localizedDescription
        }
    }

    private func label(for url: URL) -> String {
        let name = SwiftletModels.displayName(url.path)
        guard let gb = sizes[url.path] else { return name }
        return String(format: "%@  (%.0f GB)", name, gb)
    }

    private func loadSizes() {
        let urls = models
        Task.detached(priority: .utility) {
            var result: [String: Double] = [:]
            for url in urls {
                result[url.path] = SwiftletModels.sizeGB(url)
            }
            await MainActor.run { sizes = result }
        }
    }

    private func chooseFolder() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.treatsFilePackagesAsDirectories = true
        panel.message = "Choose a Swiftlet model folder (for example qwen3.6-35b.qpack)"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        guard SwiftletModels.isModel(url) else {
            chooseError = "That folder is not a Swiftlet model (no manifest.json and config.json)."
            return
        }
        chooseError = nil
        let parent = url.deletingLastPathComponent().path
        var extra = UserDefaults.standard.stringArray(forKey: SwiftletModels.extraFoldersKey) ?? []
        if !SwiftletModels.searchFolders.contains(where: { $0.path == parent }) {
            extra.append(parent)
            UserDefaults.standard.set(extra, forKey: SwiftletModels.extraFoldersKey)
        }
        models = SwiftletModels.discover()
        model = url.standardizedFileURL.path
        loadSizes()
    }

    // MARK: - Cache and reply limit

    private var cacheRow: some View {
        HStack {
            Text("Expert cache:")
                .frame(width: labelWidth, alignment: .leading)
            Stepper(value: $cacheGB, in: 0.5...64, step: 0.5) {
                Text(String(format: "%g GB", cacheGB))
                    .monospacedDigit()
            }
            Image(systemName: "questionmark.circle")
                .foregroundColor(.secondary)
                .help(
                    "Memory for the experts the model reuses often. 2 GB runs on a 16 GB Mac; a bigger cache makes replies faster when the Mac has the RAM to spare. Changing it restarts the server."
                )
            Spacer()
        }
    }

    private var replyLimitRow: some View {
        HStack {
            Text("Reply limit:")
                .frame(width: labelWidth, alignment: .leading)
            Picker("", selection: $maxTokens) {
                ForEach([1024, 2048, 4096, 8192, 16384], id: \.self) { value in
                    Text("\(value) tokens").tag(value)
                }
            }
            .labelsHidden()
            .frame(width: 160)
            Spacer()
        }
    }

    // MARK: - Server

    private var serverRow: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Server:")
                    .frame(width: labelWidth, alignment: .leading)
                Circle()
                    .fill(statusColor)
                    .frame(width: 8, height: 8)
                Text(statusText)
                    .lineLimit(2)
                    .font(.callout)
                Spacer()
                if case .stopped = server.state {
                    Button("Start") { start() }
                        .disabled(model.isEmpty)
                }
                else if case .failed = server.state {
                    Button("Retry") { start() }
                        .disabled(model.isEmpty)
                }
                else {
                    Button("Stop") { server.stop() }
                }
                Button("Log") {
                    NSWorkspace.shared.open(SwiftletServer.logURL)
                }
                .disabled(!FileManager.default.fileExists(atPath: SwiftletServer.logURL.path))
            }
            if SwiftletServer.locateServer() == nil {
                Text("swiftlet-server is not installed. In Terminal: brew install leonickson1/tap/swiftlet")
                    .font(.caption)
                    .foregroundColor(.red)
                    .textSelection(.enabled)
                    .padding(.leading, labelWidth)
            }
        }
    }

    private func start() {
        let selected = model
        Task { try? await server.ensureRunning(model: selected) }
    }

    private var statusColor: Color {
        switch server.state {
        case .stopped: return .gray
        case .starting: return .orange
        case .ready: return .green
        case .failed: return .red
        }
    }

    private var statusText: String {
        switch server.state {
        case .stopped:
            return "Not running. It starts with your first message."
        case .starting(let model):
            return "Loading \(SwiftletModels.displayName(model))…"
        case .ready(let model, let port, _):
            return "Running \(SwiftletModels.displayName(model)) on port \(port)"
        case .failed(let message):
            return message
        }
    }
}
