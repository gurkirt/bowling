//
//  NetSquadTests.swift
//  CricReelTests
//
//  Changing a nets session's squad after clips were tagged: remove → tags become none,
//  replace → tags move to the new player.
//

import XCTest
import SwiftData
@testable import CricReel

@MainActor
final class NetSquadTests: XCTestCase {

    let kohli = UUID(), gill = UUID(), bumrah = UUID(), shami = UUID(), siraj = UUID()
    private var container: ModelContainer?

    private func makeSession() throws -> NetSession {
        let schema = Schema([NetSession.self, NetDelivery.self])
        let c = try ModelContainer(for: schema, configurations: ModelConfiguration(isStoredInMemoryOnly: true))
        container = c
        let s = NetSession(squadIDs: [kohli, gill, bumrah, shami], tagsBowlers: true,
                           bowlerIDs: [bumrah, shami], currentBatterID: kohli, currentBowlerID: shami)
        c.mainContext.insert(s)
        for (i, (bat, bowl)) in [(kohli, bumrah), (kohli, shami), (gill, bumrah)].enumerated() {
            let d = NetDelivery(sequence: i, batterID: bat, bowlerID: bowl, clipFilename: nil)
            c.mainContext.insert(d)
            s.deliveries.append(d)
        }
        return s
    }

    func testRemoveSetsTagsToNone() throws {
        let s = try makeSession()
        XCTAssertEqual(s.removeFromSquad(bumrah), 2)
        XCTAssertEqual(s.orderedDeliveries.map(\.bowlerID), [nil, shami, nil])
        XCTAssertFalse(s.squadIDs.contains(bumrah))
        XCTAssertEqual(s.bowlerIDs, [shami])
        XCTAssertEqual(s.untaggedCount, 2)
    }

    func testRemoveCurrentBatterClearsIt() throws {
        let s = try makeSession()
        XCTAssertEqual(s.removeFromSquad(kohli), 2)
        XCTAssertNil(s.currentBatterID)
        XCTAssertEqual(s.orderedDeliveries.map(\.batterID), [nil, nil, gill])
    }

    func testRemoveLastBowlerEndsBowlerTagging() throws {
        let s = try makeSession()
        s.removeFromSquad(bumrah)
        s.removeFromSquad(shami)
        XCTAssertFalse(s.tagsBowlers)
        XCTAssertNil(s.currentBowlerID)
    }

    func testReplaceMovesTagsAndKeepsOrder() throws {
        let s = try makeSession()
        XCTAssertEqual(s.replaceInSquad(shami, with: siraj), 1)
        XCTAssertEqual(s.orderedDeliveries.map(\.bowlerID), [bumrah, siraj, bumrah])
        XCTAssertEqual(s.squadIDs, [kohli, gill, bumrah, siraj])
        XCTAssertEqual(s.bowlerIDs, [bumrah, siraj])
        XCTAssertEqual(s.currentBowlerID, siraj)
    }

    func testReplaceWithSomeoneAlreadyInSquadMerges() throws {
        let s = try makeSession()
        s.replaceInSquad(gill, with: kohli)
        XCTAssertEqual(s.squadIDs, [kohli, bumrah, shami])
        XCTAssertEqual(s.orderedDeliveries.map(\.batterID), [kohli, kohli, kohli])
    }

    func testSetBowls() throws {
        let s = try makeSession()
        s.setBowls(gill, true)
        XCTAssertEqual(s.bowlerIDs, [bumrah, shami, gill])
        s.setBowls(bumrah, false)
        XCTAssertEqual(s.bowlerIDs, [shami, gill])
    }

    // MARK: Titles and resume

    private var utcCal: Calendar {
        var c = Calendar(identifier: .gregorian); c.timeZone = TimeZone(identifier: "UTC")!; return c
    }
    // 2026-12-11 09:00 UTC
    private let morning = Date(timeIntervalSince1970: 1_796_979_600)

    func testDefaultTitleIsDateWithNumberWhenSeveral() {
        let evening = morning.addingTimeInterval(9 * 3600)
        let nextDay = morning.addingTimeInterval(24 * 3600)
        let dates = [morning, evening, nextDay]
        XCTAssertNil(NetSessionNaming.sameDayNumber(of: nextDay, among: dates, calendar: utcCal))
        XCTAssertEqual(NetSessionNaming.sameDayNumber(of: morning, among: dates, calendar: utcCal), 1)
        XCTAssertEqual(NetSessionNaming.sameDayNumber(of: evening, among: dates, calendar: utcCal), 2)
        XCTAssertEqual(NetSessionNaming.title(name: "", venue: "", date: evening, number: 2, calendar: utcCal),
                       "11 Dec #2")
        XCTAssertEqual(NetSessionNaming.title(name: "", venue: "Zurich", date: morning, number: nil, calendar: utcCal),
                       "11 Dec · Zurich")
    }

    func testNameAndVenueAreJoined() {
        XCTAssertEqual(NetSessionNaming.title(name: "Evening nets", venue: "Zurich", date: morning, number: 2,
                                              calendar: utcCal), "Evening nets · Zurich")
        XCTAssertEqual(NetSessionNaming.title(name: " Indoor ", venue: "", date: morning, number: nil,
                                              calendar: utcCal), "Indoor")
    }

    func testResumeSameDayOrWithinAnHour() {
        let lateNight = morning.addingTimeInterval(14.5 * 3600)      // 23:30
        let afterMidnight = lateNight.addingTimeInterval(45 * 60)    // 00:15 next day
        XCTAssertTrue(NetSessionNaming.canResume(start: morning, lastActivity: morning,
                                                 now: lateNight, calendar: utcCal))
        XCTAssertTrue(NetSessionNaming.canResume(start: morning, lastActivity: lateNight,
                                                 now: afterMidnight, calendar: utcCal))
        XCTAssertFalse(NetSessionNaming.canResume(start: morning, lastActivity: morning,
                                                  now: afterMidnight, calendar: utcCal))
    }
}
