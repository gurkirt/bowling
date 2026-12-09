//
//  CloudLayoutTests.swift
//  CricReelTests
//
//  Where a nets clip lives in the cloud, and what changes there when it is re-tagged.
//

import XCTest
@testable import CricReel

final class CloudLayoutTests: XCTestCase {

    let kohli = UUID(), bumrah = UUID(), shami = UUID(), gill = UUID()
    let utc = TimeZone(identifier: "UTC")!
    // 2026-12-09 14:32:05 UTC
    let date = Date(timeIntervalSince1970: 1_796_826_725)

    private func names(_ id: UUID) -> String? {
        [kohli: "Virat Kohli", bumrah: "Jasprit Bumrah", shami: "Mohammed Shami", gill: "Shubman Gill"][id]
    }

    private func target(batter: UUID?, bowler: UUID?, sequence: Int = 6) -> CloudClipTarget {
        CloudLayout.target(date: date, sequence: sequence, batterID: batter, bowlerID: bowler,
                           name: names, timeZone: utc)
    }

    /// The cloud state right after `t` was fully synced.
    private func synced(_ t: CloudClipTarget) -> CloudClipState {
        CloudClipState(fileID: "file", batterKey: t.batterKey, bowlerKey: t.bowlerKey,
                       fileName: t.fileName, shortcutID: t.bowlerKey == nil ? nil : "link")
    }

    // MARK: Layout

    func testFileNameSortsByTimeAndNamesBoth() {
        let t = target(batter: kohli, bowler: bumrah)
        XCTAssertEqual(t.fileName, "2026-12-09 14.32.05 #7 Virat Kohli v Jasprit Bumrah.mp4")
        XCTAssertEqual(t.batterTitle, "Virat Kohli")
        XCTAssertEqual(t.bowlerTitle, "Jasprit Bumrah")
        XCTAssertEqual(t.batterKey, "player-\(kohli.uuidString)")
    }

    func testBatterOnlyAndUnassigned() {
        XCTAssertEqual(target(batter: kohli, bowler: nil).fileName, "2026-12-09 14.32.05 #7 Virat Kohli.mp4")
        let none = target(batter: nil, bowler: nil)
        XCTAssertEqual(none.batterKey, "unassigned")
        XCTAssertEqual(none.batterTitle, "Unassigned")
        XCTAssertNil(none.bowlerKey)
    }

    func testDeletedPlayerStillFiles() {
        let gone = UUID()
        let t = target(batter: gone, bowler: UUID())
        XCTAssertEqual(t.batterTitle, "Unknown player")
        XCTAssertEqual(t.batterKey, "player-\(gone.uuidString)")
        XCTAssertTrue(t.fileName.hasSuffix("#7 Unknown player v Unknown player.mp4"))
    }

    func testSanitize() {
        XCTAssertEqual(CloudLayout.sanitize("A/B: C?"), "A B C")
        XCTAssertEqual(CloudLayout.sanitize("  "), "Unknown")
        XCTAssertEqual(CloudLayout.sanitize(String(repeating: "x", count: 100)).count, 60)
    }

    func testFolderKeysAreStableAcrossRenames() {
        XCTAssertEqual(CloudLayout.battingKey(CloudLayout.playerKey(kohli)), "player-\(kohli.uuidString)/batting")
        XCTAssertEqual(CloudLayout.bowlingKey(CloudLayout.playerKey(nil)), "unassigned/bowling")
    }

    // MARK: Plan

    func testNewClipUploadsWithLinkForBowler() {
        let plan = CloudPlan.make(state: CloudClipState(), target: target(batter: kohli, bowler: bumrah))
        XCTAssertTrue(plan.upload)
        XCTAssertTrue(plan.addShortcut)
        XCTAssertFalse(plan.moveFile)
        XCTAssertNil(plan.removeShortcutID)
    }

    func testNewBatterOnlyClipHasNoLink() {
        let plan = CloudPlan.make(state: CloudClipState(), target: target(batter: kohli, bowler: nil))
        XCTAssertEqual(plan, CloudPlan(upload: true))
    }

    func testInSyncDoesNothing() {
        let t = target(batter: kohli, bowler: bumrah)
        XCTAssertTrue(CloudPlan.make(state: synced(t), target: t).isEmpty)
    }

    func testBatterChangedMovesAndRenames() {
        let before = target(batter: kohli, bowler: bumrah)
        let after = target(batter: gill, bowler: bumrah)
        let plan = CloudPlan.make(state: synced(before), target: after)
        XCTAssertTrue(plan.moveFile)
        XCTAssertTrue(plan.renameFile)
        // Same bowler: keep the link, just rename it.
        XCTAssertNil(plan.removeShortcutID)
        XCTAssertFalse(plan.addShortcut)
        XCTAssertTrue(plan.renameShortcut)
    }

    func testBowlerChangedReplacesLink() {
        let before = target(batter: kohli, bowler: bumrah)
        let after = target(batter: kohli, bowler: shami)
        let plan = CloudPlan.make(state: synced(before), target: after)
        XCTAssertFalse(plan.moveFile)
        XCTAssertTrue(plan.renameFile)
        XCTAssertEqual(plan.removeShortcutID, "link")
        XCTAssertTrue(plan.addShortcut)
        XCTAssertFalse(plan.renameShortcut)
    }

    func testBowlerClearedRemovesLink() {
        let before = target(batter: kohli, bowler: bumrah)
        let plan = CloudPlan.make(state: synced(before), target: target(batter: kohli, bowler: nil))
        XCTAssertEqual(plan.removeShortcutID, "link")
        XCTAssertFalse(plan.addShortcut)
        XCTAssertTrue(plan.renameFile)
    }

    func testBowlerAddedLater() {
        let before = target(batter: kohli, bowler: nil)
        let plan = CloudPlan.make(state: synced(before), target: target(batter: kohli, bowler: bumrah))
        XCTAssertNil(plan.removeShortcutID)
        XCTAssertTrue(plan.addShortcut)
        XCTAssertTrue(plan.renameFile)
    }

    func testPlayerRenamedOnlyRenames() {
        let before = target(batter: kohli, bowler: bumrah)
        var after = before
        after.fileName = "2026-12-09 14.32.05 #7 King Kohli v Jasprit Bumrah.mp4"
        after.batterTitle = "King Kohli"
        let plan = CloudPlan.make(state: synced(before), target: after)
        XCTAssertFalse(plan.moveFile)
        XCTAssertTrue(plan.renameFile)
        XCTAssertTrue(plan.renameShortcut)
        XCTAssertFalse(plan.addShortcut)
    }

    func testMissingLinkIsRecreated() {
        let t = target(batter: kohli, bowler: bumrah)
        var state = synced(t)
        state.shortcutID = nil
        XCTAssertEqual(CloudPlan.make(state: state, target: t), CloudPlan(addShortcut: true))
    }

    // MARK: Google Drive

    func testRedirectScheme() {
        XCTAssertEqual(GoogleDriveStore.redirectScheme(for: " 1234-abc.apps.googleusercontent.com\n"),
                       "com.googleusercontent.apps.1234-abc")
        XCTAssertNil(GoogleDriveStore.redirectScheme(for: ""))
        XCTAssertNil(GoogleDriveStore.redirectScheme(for: "not-a-client-id"))
        XCTAssertNil(GoogleDriveStore.redirectScheme(for: ".apps.googleusercontent.com"))
    }
}
