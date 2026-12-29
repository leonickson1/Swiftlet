import Foundation
import Testing
@testable import SwiftletCore

/// An install or a repack that cannot fit is refused before anything is
/// written (issue #114). Before this a full disk showed up minutes or hours
/// in, as a write error beside a half-written container.
@Suite struct OutputSpaceTests {
    typealias Output = OccupiedOutputDirectoryTests
    static let gib = 1 << 30
    static let margin = Qpack.spaceMargin

    static func installer(from src: URL = Output.source, into out: URL, free: Int) -> StreamingInstaller {
        let installer = StreamingInstaller(source: .localDirectory(src), outputDir: out)
        installer.log = { _ in }
        installer.freeSpace = { ($0.deletingLastPathComponent().path, free) }
        return installer
    }

    static func repacker(into out: URL, free: Int) -> QpackRepacker {
        var repacker = QpackRepacker(checkpointDir: Output.source, outputDir: out)
        repacker.log = { _ in }
        repacker.freeSpace = { ($0.deletingLastPathComponent().path, free) }
        return repacker
    }

    static func expectRefusal(_ what: String, _ body: () throws -> Void) {
        do {
            try body()
            Issue.record("\(what) was started without the space for it")
        } catch Qpack.Error.insufficientSpace {
        } catch {
            Issue.record("\(what) was refused with \(error), not for want of space")
        }
    }

    /// Interrupts an install at its first chunk.
    static func interrupt(from src: URL = Output.source, into out: URL) throws {
        do {
            try Output.install(from: src, into: out, cancelOnFirstPoll: true)
            Issue.record("the cancelled install ran to completion")
        } catch StreamingInstaller.Error.cancelled {
        }
    }

    // MARK: the decision

    @Test func theRestOfTheContainerAndTheMarginMustFit() {
        let cases: [(needed: Int, resumed: Int, free: Int, fits: Bool)] = [
            (5 * Self.gib, 0, 6 * Self.gib, true),
            (5 * Self.gib, 0, 6 * Self.gib - 1, false),
            (5 * Self.gib, 0, 0, false),
            // A resume needs room for the rest only.
            (40 * Self.gib, 38 * Self.gib, 3 * Self.gib, true),
            (40 * Self.gib, 38 * Self.gib, 3 * Self.gib - 1, false),
            // Nothing left to write fits any disk.
            (40 * Self.gib, 40 * Self.gib, 0, true),
            (0, 0, 0, true),
            // A size no disk has, from a damaged manifest, is refused, not trapped on.
            (.max, 0, 100 * Self.gib, false),
        ]
        for c in cases {
            let refusal = Qpack.spaceShortfall(needed: c.needed, resumed: c.resumed, free: c.free, path: "/x")
            #expect((refusal == nil) == c.fits, "\(c)")
        }
    }

    @Test func theRefusalSaysWhatIsMissingAndWhere() {
        let refusal = Qpack.spaceShortfall(
            needed: 45_957_000_000, resumed: 1_073_741_824, free: 13_207_000_000, path: "/Users/me/models")
        #expect(refusal?.description
            == "needs 41.8 GiB more plus 1 GiB to spare, 12.3 GiB free on /Users/me/models")
    }

    /// The output directory rarely exists yet; its volume is the one its
    /// nearest existing parent is on.
    @Test func freeSpaceIsReadFromTheNearestExistingParent() throws {
        let tmp = FileManager.default.temporaryDirectory.standardizedFileURL
        let space = try #require(Qpack.freeSpace(for: tmp.appendingPathComponent("not/there/yet.qpack")))
        #expect(space.path == tmp.path)
        #expect(space.bytes > 0)
    }

    // MARK: before the first write

    /// The three ways into a container each stop before they create the
    /// output directory, and leave one that exists as it was.
    @Test func aRefusedInstallWritesNothing() throws {
        let container = Output.freshOutput("space-container")
        defer { try? FileManager.default.removeItem(at: container) }
        try Output.repack(into: container)

        let ways: [(name: String, run: (URL) throws -> Void)] = [
            ("a direct download", { try Self.installer(from: container, into: $0, free: Self.margin).install() }),
            ("a streamed repack", { try Self.installer(into: $0, free: Self.margin).install() }),
            ("a local repack", { try Self.repacker(into: $0, free: Self.margin).repack() }),
        ]
        for (name, run) in ways {
            let absent = Output.freshOutput("space-absent")
            let empty = Output.freshOutput("space-empty")
            try FileManager.default.createDirectory(at: empty, withIntermediateDirectories: true)
            defer {
                try? FileManager.default.removeItem(at: absent)
                try? FileManager.default.removeItem(at: empty)
            }
            Self.expectRefusal(name) { try run(absent) }
            Self.expectRefusal(name) { try run(empty) }
            #expect(!FileManager.default.fileExists(atPath: absent.path), "\(name) created its output directory")
            #expect(try FileManager.default.contentsOfDirectory(atPath: empty.path) == [], "\(name) wrote something")
        }
    }

    @Test func theCheckCanBeSkipped() throws {
        let streamed = Output.freshOutput("space-skip-stream")
        let repacked = Output.freshOutput("space-skip-repack")
        defer {
            try? FileManager.default.removeItem(at: streamed)
            try? FileManager.default.removeItem(at: repacked)
        }
        let installer = Self.installer(into: streamed, free: 0)
        installer.skipSpaceCheck = true
        try installer.install()
        _ = try Qpack.verify(containerDir: streamed)

        var repacker = Self.repacker(into: repacked, free: 0)
        repacker.skipSpaceCheck = true
        try repacker.repack()
        _ = try Qpack.verify(containerDir: repacked)
    }

    // MARK: resuming

    /// A resumed download asks for the files it still lacks, not for the
    /// whole container again.
    @Test func aResumedDownloadNeedsOnlyTheRest() throws {
        let container = Output.freshOutput("space-container")
        let out = Output.freshOutput("space-resume")
        defer {
            try? FileManager.default.removeItem(at: container)
            try? FileManager.default.removeItem(at: out)
        }
        try Output.repack(into: container)
        try Self.interrupt(from: container, into: out)
        let blob = "packed_experts/layer_00.bin"
        try FileManager.default.copyItem(at: container.appendingPathComponent(blob), to: out.appendingPathComponent(blob))

        let files = try Output.manifest(of: container).files
        let blobSize = try #require(files[blob])
        let rest = files.values.reduce(0, +) - blobSize
        Self.expectRefusal("a resume without room for the rest") {
            try Self.installer(from: container, into: out, free: Self.margin + rest / 2).install()
        }
        #expect(Output.exists(Output.sidecar, in: out), "a refused resume must stay resumable")
        try Self.installer(from: container, into: out, free: Self.margin + rest).install()
        _ = try Qpack.verify(containerDir: out)
    }

    /// The streamed repack gives its files their full length before it fills
    /// them. That length is not space already used.
    @Test func filesThatAreSizedButNotFilledStillNeedTheirSpace() throws {
        let out = Output.freshOutput("space-sparse")
        let clean = Output.freshOutput("space-clean")
        defer {
            try? FileManager.default.removeItem(at: out)
            try? FileManager.default.removeItem(at: clean)
        }
        try Output.install(into: clean)
        let total = try Output.manifest(of: clean).files.values.reduce(0, +)

        try Self.interrupt(into: out)
        Self.expectRefusal("a resume of unfilled files") {
            try Self.installer(into: out, free: Self.margin + total / 2).install()
        }
        try Self.installer(into: out, free: Self.margin + total).install()
        _ = try Qpack.verify(containerDir: out)
    }
}
