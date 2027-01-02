//
//  UpdateCheckTests.swift
//  Swiftlet Chat
//

import XCTest
@testable import macai

final class UpdateCheckTests: XCTestCase {
    private let suite = "UpdateCheckTests"
    private var defaults: UserDefaults!
    private var requests: [URLRequest] = []

    override func setUp() {
        super.setUp()
        defaults = UserDefaults(suiteName: suite)
        defaults.removePersistentDomain(forName: suite)
    }

    override func tearDown() {
        defaults.removePersistentDomain(forName: suite)
        super.tearDown()
    }

    /// Runs the check against a canned answer and returns the stored version.
    private func check(
        tag: String, draft: Bool = false, prerelease: Bool = false, status: Int = 200, now: Date = Date()
    ) async -> String? {
        await UpdateCheck.run(defaults: defaults, now: now) { request in
            self.requests.append(request)
            let body = #"{"tag_name": "\#(tag)", "draft": \#(draft), "prerelease": \#(prerelease)}"#
            let response = HTTPURLResponse(url: request.url!, statusCode: status, httpVersion: nil, headerFields: nil)!
            return (Data(body.utf8), response)
        }
        return defaults.string(forKey: UpdateCheck.latestVersionKey)
    }

    func testVersionsCompareAsNumbers() {
        XCTAssertTrue(UpdateCheck.shouldShow(latest: "0.10.0", dismissed: "", current: "0.9.0"))
        XCTAssertFalse(UpdateCheck.shouldShow(latest: "0.9.0", dismissed: "", current: "0.10.0"))
        XCTAssertFalse(UpdateCheck.shouldShow(latest: "0.2.0", dismissed: "", current: "0.2.0"))
    }

    func testDismissingHidesOnlyThatVersion() {
        XCTAssertFalse(UpdateCheck.shouldShow(latest: "0.3.0", dismissed: "0.3.0", current: "0.2.0"))
        XCTAssertTrue(UpdateCheck.shouldShow(latest: "0.3.1", dismissed: "0.3.0", current: "0.2.0"))
    }

    func testStoresAStableRelease() async {
        let version = await check(tag: "v0.10.0")
        XCTAssertEqual(version, "0.10.0")
    }

    func testSkipsDraftsPrereleasesOtherTagsAndErrors() async {
        let day = 86_400.0
        let start = Date()
        let answers = [
            await check(tag: "v9.0.0", draft: true, now: start),
            await check(tag: "v9.0.0", prerelease: true, now: start + day),
            await check(tag: "v9.0.0-rc1", now: start + 2 * day),
            await check(tag: "nightly", now: start + 3 * day),
            await check(tag: "v9.0.0", status: 403, now: start + 4 * day),
        ]
        XCTAssertEqual(answers, [nil, nil, nil, nil, nil])
        XCTAssertEqual(requests.count, 5)
    }

    func testAsksAtMostOnceADay() async {
        let start = Date()
        _ = await check(tag: "v0.3.0", now: start)
        _ = await check(tag: "v0.4.0", now: start + 86_399)
        XCTAssertEqual(requests.count, 1)
        let version = await check(tag: "v0.4.0", now: start + 86_400)
        XCTAssertEqual(requests.count, 2)
        XCTAssertEqual(version, "0.4.0")
    }

    func testMakesNoRequestWhenTurnedOff() async {
        defaults.set(false, forKey: UpdateCheck.enabledKey)
        let version = await check(tag: "v9.0.0")
        XCTAssertNil(version)
        XCTAssertTrue(requests.isEmpty)
    }
}
