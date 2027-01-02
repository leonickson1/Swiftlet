import Foundation
import SwiftletCore

// Installer/repacker for .qpack containers.
//   Local repack:      swiftlet-repack --source <mlx-checkpoint-dir> --output <dir>.qpack
//   Streaming install: swiftlet-repack --from-hf <org/repo> --output <dir>.qpack
//                      swiftlet-repack --from-url <base-url> --output <dir>.qpack
// The streaming path never stores the raw checkpoint: bytes route from the
// network straight into the container. Re-run to resume after interruption.

let args = CommandLine.arguments
if args.contains("--version") {
    print("swiftlet-repack \(SwiftletVersion.string)")
    exit(0)
}
func value(_ flag: String) -> String? {
    guard let i = args.firstIndex(of: flag), i + 1 < args.count else { return nil }
    return args[i + 1]
}

let usage = """
    usage:
      swiftlet-repack --source <mlx-checkpoint-dir> --output <dir>.qpack
      swiftlet-repack --from-hf <org/repo> --output <dir>.qpack    (streaming, resumable)
      swiftlet-repack --from-url <base-url> --output <dir>.qpack   (R2/CDN mirror, resumable)
      --progress-json      report direct --from-url download progress to stderr as JSON lines
      --skip-space-check   write even when the disk looks too full for the container
    """
if args.contains("--help") || args.contains("-h") {
    print(usage)
    exit(0)
}
guard let output = value("--output") else {
    FileHandle.standardError.write(Data("\(usage)\n".utf8))
    exit(2)
}

let skipSpaceCheck = args.contains("--skip-space-check")
let start = Date()
do {
    if let repo = value("--from-hf") {
        let installer = StreamingInstaller(
            source: .huggingFace(repo: repo),
            outputDir: URL(fileURLWithPath: output)
        )
        installer.skipSpaceCheck = skipSpaceCheck
        try installer.install()
    } else if let base = value("--from-url") {
        let installer = StreamingInstaller(
            source: .baseURL(base),
            outputDir: URL(fileURLWithPath: output)
        )
        installer.skipSpaceCheck = skipSpaceCheck
        if args.contains("--progress-json") {
            installer.onDownloadProgress = { file, done, total in
                if var data = try? JSONSerialization.data(withJSONObject: ["file": file, "done": done, "total": total]) {
                    data.append(0x0a)
                    FileHandle.standardError.write(data)
                }
            }
        }
        try installer.install()
    } else if let source = value("--source") {
        var repacker = QpackRepacker(
            checkpointDir: URL(fileURLWithPath: source),
            outputDir: URL(fileURLWithPath: output)
        )
        repacker.skipSpaceCheck = skipSpaceCheck
        try repacker.repack()
    } else {
        FileHandle.standardError.write(Data("need --source, --from-hf, or --from-url\n\(usage)\n".utf8))
        exit(2)
    }
    print(String(format: "done in %.1fs", -start.timeIntervalSinceNow))
} catch {
    FileHandle.standardError.write(Data("install failed: \(error)\n".utf8))
    exit(1)
}
