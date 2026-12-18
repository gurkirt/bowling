//
//  CloudLayoutTests.swift
//  CricReelTests
//
//  Folder and file names in the app's cloud folder:
//  CricReel/Matches/<date A v B>/… and CricReel/Nets/<date>/<batter>_<bowler>_<id>.mp4
//

import XCTest
@testable import CricReel

final class CloudLayoutTests: XCTestCase {

    let utc = TimeZone(identifier: "UTC")!
    // 2026-12-09 14:32:05 UTC
    let date = Date(timeIntervalSince1970: 1_796_826_725)
    let clipID = UUID(uuidString: "1A2B3C4D-0000-4000-8000-000000000000")!

    func testNetsPathIsOneFolderPerSessionInsideTheDay() {
        let sessionID = UUID()
        let path = CloudLayout.netsPath(sessionID: sessionID, date: date, sessionTitle: "Evening nets · Zurich",
                                        timeZone: utc)
        XCTAssertEqual(path.map(\.title), ["CricReel", "Nets", "2026-12-09", "Evening nets · Zurich"])
        // Keyed by session, so renaming it renames the folder instead of making a new one.
        XCTAssertEqual(path.last?.key, "nets-session-\(sessionID.uuidString)")
    }

    func testSessionFolderTitle() {
        XCTAssertEqual(CloudLayout.sessionFolderTitle(name: "Evening nets", venue: "Zurich", number: 2),
                       "Evening nets · Zurich")
        XCTAssertEqual(CloudLayout.sessionFolderTitle(name: "", venue: "Zurich", number: nil), "Zurich")
        XCTAssertEqual(CloudLayout.sessionFolderTitle(name: "", venue: "", number: 2), "Session 2")
        XCTAssertEqual(CloudLayout.sessionFolderTitle(name: "", venue: "", number: nil), "Session 1")
    }

    func testMatchPathIsOneFolderPerMatch() {
        let id = UUID()
        let path = CloudLayout.matchPath(id: id, date: date, teamA: "Kerala Warriors", teamB: "Gladiators",
                                         timeZone: utc)
        XCTAssertEqual(path.map(\.title), ["CricReel", "Matches", "2026-12-09 Kerala Warriors v Gladiators"])
        // Keyed by match, so renaming a team renames the folder instead of making a new one.
        XCTAssertEqual(path.last?.key, "match-\(id.uuidString)")
    }

    func testNetClipNameIsBatterBowlerID() {
        XCTAssertEqual(CloudLayout.netClipName(batter: "Virat Kohli", bowler: "Jasprit Bumrah", id: clipID),
                       "Virat-Kohli_Jasprit-Bumrah_1a2b3c4d.mp4")
    }

    func testUntaggedPlayersAreNoBatterNoBowler() {
        XCTAssertEqual(CloudLayout.netClipName(batter: "Virat Kohli", bowler: nil, id: clipID),
                       "Virat-Kohli_No-Bowler_1a2b3c4d.mp4")
        XCTAssertEqual(CloudLayout.netClipName(batter: nil, bowler: nil, id: clipID),
                       "No-Batter_No-Bowler_1a2b3c4d.mp4")
        XCTAssertEqual(CloudLayout.netClipName(batter: " / ", bowler: nil, id: clipID),
                       "No-Batter_No-Bowler_1a2b3c4d.mp4")
    }

    func testNamesNeverContainTheSeparator() {
        let name = CloudLayout.netClipName(batter: "Ab_de  Villiers", bowler: "O'Brien/Jr", id: clipID)
        XCTAssertEqual(name, "Ab-de-Villiers_O'Brien-Jr_1a2b3c4d.mp4")
        XCTAssertEqual(name.split(separator: "_").count, 3)
    }

    func testRetagOnlyChangesTheName() {
        let before = CloudLayout.netClipName(batter: "Virat Kohli", bowler: "Jasprit Bumrah", id: clipID)
        let after = CloudLayout.netClipName(batter: "Shubman Gill", bowler: "Jasprit Bumrah", id: clipID)
        XCTAssertNotEqual(before, after)
        XCTAssertTrue(after.hasSuffix("_1a2b3c4d.mp4"))
    }

    func testMatchClipNameSortsInPlayingOrder() {
        XCTAssertEqual(CloudLayout.matchClipName(innings: 1, over: 3, ball: 2, batter: "Virat Kohli",
                                                 bowler: "Jasprit Bumrah", id: clipID),
                       "1-3.2_Virat-Kohli_Jasprit-Bumrah_1a2b3c4d.mp4")
    }

    func testSanitize() {
        XCTAssertEqual(CloudLayout.sanitize("A/B: C?"), "A B C")
        XCTAssertEqual(CloudLayout.sanitize(String(repeating: "x", count: 100)).count, 60)
    }

    func testRedirectScheme() {
        XCTAssertEqual(GoogleDriveStore.redirectScheme(for: " 1234-abc.apps.googleusercontent.com\n"),
                       "com.googleusercontent.apps.1234-abc")
        XCTAssertNil(GoogleDriveStore.redirectScheme(for: ""))
        XCTAssertNil(GoogleDriveStore.redirectScheme(for: "not-a-client-id"))
    }
}
