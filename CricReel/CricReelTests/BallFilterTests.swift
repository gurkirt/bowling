//
//  BallFilterTests.swift
//  CricReelTests
//
//  Ball-by-ball filter: outcome matching, combining facets, and reel names / titles.
//

import XCTest
import SwiftData
@testable import CricReel

final class BallFilterTests: XCTestCase {

    let striker = UUID(), other = UUID(), bowlerA = UUID(), bowlerB = UUID()
    private var container: ModelContainer?

    private func ball(runs: Int = 0, extra: ExtraType = .none, wicket: Bool = false,
                      bowler: UUID? = nil, striker s: UUID? = nil) -> Delivery {
        Delivery(sequence: 0, overNumber: 0, ballInOver: 1, strikerID: s ?? striker, nonStrikerID: other,
                 bowlerID: bowler ?? bowlerA, runsOffBat: extra == .none ? runs : 0, extraType: extra,
                 extraRuns: extra == .none ? 0 : 1, isLegalDelivery: extra != .wide && extra != .noBall,
                 isWicket: wicket, dismissalType: wicket ? .bowled : nil)
    }

    func testOutcomes() {
        XCTAssertTrue(BallOutcome.four.matches(ball(runs: 4)))
        XCTAssertFalse(BallOutcome.four.matches(ball(runs: 6)))
        XCTAssertTrue(BallOutcome.six.matches(ball(runs: 6)))
        XCTAssertTrue(BallOutcome.wicket.matches(ball(wicket: true)))
        XCTAssertTrue(BallOutcome.runs.matches(ball(runs: 2)))
        XCTAssertFalse(BallOutcome.runs.matches(ball(runs: 4)))
        XCTAssertTrue(BallOutcome.dot.matches(ball()))
        XCTAssertFalse(BallOutcome.dot.matches(ball(wicket: true)))
        XCTAssertTrue(BallOutcome.extra.matches(ball(extra: .wide)))
        XCTAssertFalse(BallOutcome.dot.matches(ball(extra: .wide)))
    }

    func testFacetsCombine() {
        var f = BallFilter()
        f.outcomes = [.four, .six]
        f.bowlerID = bowlerB
        XCTAssertTrue(f.matches(ball(runs: 6, bowler: bowlerB)))
        XCTAssertFalse(f.matches(ball(runs: 6, bowler: bowlerA)), "other bowler")
        XCTAssertFalse(f.matches(ball(runs: 1, bowler: bowlerB)), "not a boundary")
        XCTAssertTrue(f.matches(ball(runs: 1, bowler: bowlerB), ignoring: .outcome), "faceted count ignores outcome")
        f.batterID = other
        XCTAssertFalse(f.matches(ball(runs: 6, bowler: bowlerB)))
        XCTAssertTrue(f.matches(ball(runs: 6, bowler: bowlerB, striker: other)))
    }

    @MainActor
    func testReelNameAndTitle() throws {
        let schema = Schema([Player.self, Team.self, Match.self, Innings.self, Delivery.self,
                             NetSession.self, NetDelivery.self])
        let c = try ModelContainer(for: schema, configurations: ModelConfiguration(isStoredInMemoryOnly: true))
        container = c
        let context = ModelContext(c)
        let joys = Player(name: "Joys Rajan", reelName: "Joys")
        let anil = Player(name: "Anil Kumar", reelName: "Anil")
        context.insert(joys); context.insert(anil)
        let match = Match(teamAName: "Kerala Warriors", teamBName: "Zurich Mavericks",
                          teamAReelName: "KW", teamBReelName: "ZMA")
        context.insert(match)
        let inn = Innings(order: 1, battingTeamIsA: true)
        inn.match = match
        let lookup = PlayerLookup([joys, anil])

        var f = BallFilter()
        XCTAssertEqual(f.reelName(match: match, lookup: lookup), "match_selection")
        f.inningsOrder = 1
        f.batterID = joys.id
        f.outcomes = [.six, .four]
        XCTAssertEqual(f.reelName(match: match, lookup: lookup), "KW_Joys_fours_sixes")
        XCTAssertEqual(f.reelTitle(match: match, lookup: lookup), "KW · Joys Rajan — fours & sixes")

        var g = BallFilter()
        g.bowlerID = anil.id
        g.outcomes = [.wicket]
        XCTAssertEqual(g.reelName(match: match, lookup: lookup), "Anil_bowling_wickets")
    }

    @MainActor
    func testFocusedOverlayShowsPlayerFigures() throws {
        let schema = Schema([Player.self, Team.self, Match.self, Innings.self, Delivery.self,
                             NetSession.self, NetDelivery.self])
        let c = try ModelContainer(for: schema, configurations: ModelConfiguration(isStoredInMemoryOnly: true))
        container = c
        let context = ModelContext(c)
        let joys = Player(name: "Joys Rajan", reelName: "Joys")
        let anil = Player(name: "Anil Kumar", reelName: "Anil")
        context.insert(joys); context.insert(anil)
        let match = Match(teamAName: "Kerala Warriors", teamBName: "Zurich Mavericks",
                          teamAReelName: "KW", teamBReelName: "ZMA")
        context.insert(match)
        let inn = Innings(order: 1, battingTeamIsA: true)
        context.insert(inn)
        inn.match = match
        let runs = [1, 4, 0, 6]
        var balls: [Delivery] = []
        for (i, r) in runs.enumerated() {
            let d = Delivery(sequence: i, overNumber: 0, ballInOver: i + 1, strikerID: joys.id, nonStrikerID: other,
                             bowlerID: anil.id, runsOffBat: r, extraType: .none, extraRuns: 0,
                             isLegalDelivery: true, isWicket: false, dismissalType: nil)
            d.facedByBatsman = true
            d.bowlerChargedRuns = r
            context.insert(d)
            d.innings = inn
            balls.append(d)
        }
        let lookup = PlayerLookup([joys, anil])
        let six = balls[3]

        let bat = ClipOverlay.info(for: six, match: match, lookup: lookup, focus: OverlayFocus(batterID: joys.id))
        XCTAssertEqual(bat.left.title, "Joys")
        XCTAssertEqual(bat.left.chips.first, OverlayChip("5 (3)", "11 (4)"))
        XCTAssertEqual(bat.left.chips.last, OverlayChip("1×4", "1×4 · 1×6"))
        XCTAssertTrue(bat.right.isEmpty)

        let both = ClipOverlay.info(for: six, match: match, lookup: lookup,
                                    focus: OverlayFocus(batterID: joys.id, bowlerID: anil.id))
        XCTAssertEqual(both.right.title, "Anil")
        XCTAssertEqual(both.right.chips, [OverlayChip("0-5", "0-11"), OverlayChip("0.3 ov", "0.4 ov")])

        let team = ClipOverlay.info(for: six, match: match, lookup: lookup)
        XCTAssertEqual(team.left.title, "KW")
        XCTAssertEqual(team.left.chips.first, OverlayChip("5/0", "11/0"))

        var f = BallFilter()
        f.batterID = joys.id
        f.bowlerID = anil.id
        XCTAssertEqual(f.figures(balls, lookup: lookup),
                       ["Joys Rajan 11* (4) · 1×4 · 1×6 · SR 275.0", "Anil Kumar 0.4-0-11-0 · Econ 16.50"])
    }
}
