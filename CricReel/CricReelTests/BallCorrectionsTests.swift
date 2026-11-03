//
//  BallCorrectionsTests.swift
//  CricReelTests
//
//  Fixing past balls and the chain after them: a missed single, a double entry, the
//  wrong batter given run out, a wicket that wasn't, and the wrong batter on strike.
//

import XCTest
import SwiftData
@testable import CricReel

@MainActor
final class BallCorrectionsTests: XCTestCase {

    let p1 = UUID(), p2 = UUID(), p3 = UUID(), p4 = UUID(), p5 = UUID()
    let bowler = UUID()
    private var container: ModelContainer?
    private var context: ModelContext!
    private var match: Match!
    private var innings: Innings!
    private var lookup: PlayerLookup { PlayerLookup([]) }

    override func setUp() async throws {
        let schema = Schema([Player.self, Team.self, Match.self, Innings.self, Delivery.self,
                             NetSession.self, NetDelivery.self])
        let c = try ModelContainer(for: schema, configurations: ModelConfiguration(isStoredInMemoryOnly: true))
        container = c
        context = ModelContext(c)
        match = Match(oversPerInnings: 5, playersPerSide: 5,
                      teamALineupIDs: [p1, p2, p3, p4, p5], teamBLineupIDs: [bowler, UUID()])
        context.insert(match)
        innings = Innings(order: 1, battingTeamIsA: true, openerStrikerID: p1, openerNonStrikerID: p2)
        context.insert(innings)
        innings.match = match
    }

    /// Record a ball the way live scoring does (state → Delivery).
    @discardableResult
    private func score(_ runs: Int = 0, wicket: DismissalType? = nil, out: UUID? = nil,
                       newBatter: UUID? = nil, after: (UUID, UUID)? = nil) -> Delivery {
        let s = MatchScoring.state(for: innings, in: match)
        var input = BallInput()
        input.padRuns = runs
        if let wicket {
            input.isWicket = true
            input.dismissal = wicket
            input.dismissedPlayerID = out ?? s.strikerID
            input.newBatterID = newBatter
            input.strikerAfterID = after?.0
            input.nonStrikerAfterID = after?.1
        }
        let r = ScoringEngine.resolve(extra: .none, padRuns: runs, rules: MatchScoring.rules(for: match, innings: innings))
        let d = Delivery(sequence: innings.deliveries.count, overNumber: s.nextOverNumber, ballInOver: s.nextBallInOver,
                         strikerID: s.strikerID!, nonStrikerID: s.nonStrikerID ?? s.strikerID!, bowlerID: bowler,
                         runsOffBat: r.runsOffBat, physicalRuns: r.physicalRuns, bowlerChargedRuns: r.bowlerChargedRuns,
                         isWicket: input.isWicket, dismissalType: input.dismissal,
                         dismissedPlayerID: input.dismissedPlayerID, newBatterID: input.newBatterID,
                         strikerAfterID: input.strikerAfterID, nonStrikerAfterID: input.nonStrikerAfterID)
        context.insert(d)
        innings.deliveries.append(d)
        return d
    }

    private var balls: [Delivery] { innings.orderedDeliveries }
    private var state: InningsState { MatchScoring.state(for: innings, in: match) }
    private var batting: [UUID: BattingLine] { StatsBuilder.batting(from: innings.deliveries) }

    func testMissedSingleChangesStrikeForLaterBalls() {
        let first = score(); score(); score()
        XCTAssertEqual(balls.map(\.strikerID), [p1, p1, p1])

        BallCorrections.insertBall(near: first, before: false, extra: .none, runs: 1,
                                   in: innings, match: match, context: context)
        BallCorrections.finish(innings, match: match, lookup: lookup)

        XCTAssertEqual(balls.map(\.sequence), [0, 1, 2, 3], "numbering stays contiguous for live scoring")
        XCTAssertEqual(balls.map(\.strikerID), [p1, p1, p2, p2])
        XCTAssertEqual(balls.map(\.ballInOver), [1, 2, 3, 4])
        XCTAssertEqual(state.totalRuns, 1)
        XCTAssertEqual(state.strikerID, p2)

        // Live scoring carries on after the fix.
        score(1)
        XCTAssertEqual(Set(balls.map(\.sequence)).count, 5)
        XCTAssertEqual(state.strikerID, p1)
    }

    func testDeletingADoubleEntry() {
        let extraSingle = score(1); score(); score()
        XCTAssertEqual(balls.map(\.strikerID), [p1, p2, p2])
        BallCorrections.deleteBall(extraSingle, in: innings, context: context)
        BallCorrections.finish(innings, match: match, lookup: lookup)
        XCTAssertEqual(balls.map(\.sequence), [0, 1])
        XCTAssertEqual(balls.map(\.strikerID), [p1, p1])
        XCTAssertEqual(state.totalRuns, 0)
        XCTAssertEqual(state.legalBalls, 2)
    }

    func testWrongBatterGivenRunOut() {
        // Recorded: p1 run out, p3 in on strike; p3 single; p2 bowled, p4 in.
        let runOut = score(wicket: .runOut, out: p1, newBatter: p3, after: (p3, p2))
        score(1)
        score(wicket: .bowled, newBatter: p4, after: (p4, p3))
        XCTAssertEqual(balls[2].strikerID, p2)

        // Actually p2 was run out at the other end.
        BallCorrections.changeBatterOut(runOut, to: p2, in: innings)
        BallCorrections.finish(innings, match: match, lookup: lookup)

        XCTAssertEqual(runOut.dismissedPlayerID, p2)
        XCTAssertEqual(balls[1].strikerID, p3)
        XCTAssertEqual(balls[1].nonStrikerID, p1, "p1 stayed in")
        XCTAssertEqual(balls[2].strikerID, p1)
        XCTAssertEqual(balls[2].dismissedPlayerID, p1, "the later wicket was p1's")
        XCTAssertEqual(batting[p2]?.dismissal, .runOut)
        XCTAssertEqual(batting[p1]?.dismissal, .bowled)
        XCTAssertEqual(state.wickets, 2)
        XCTAssertEqual(Set([state.strikerID, state.nonStrikerID]), Set([p4, p3]))
    }

    func testWicketThatWasNotOut() {
        // Recorded: p1 bowled, p3 in and hits a four.
        let wicket = score(wicket: .bowled, newBatter: p3, after: (p3, p2))
        score(4)
        BallCorrections.removeWicket(wicket, in: innings)
        BallCorrections.finish(innings, match: match, lookup: lookup)

        XCTAssertEqual(state.wickets, 0)
        XCTAssertEqual(balls[1].strikerID, p1, "p1 batted on")
        XCTAssertEqual(batting[p1]?.runs, 4)
        XCTAssertNil(batting[p3], "p3 never came in")
        XCTAssertEqual(MatchScoring.availableBatters(for: innings, in: match).first, p3)
    }

    func testWrongBatterOnStrike() {
        score(); score(); let third = score(); score(1); score()
        XCTAssertEqual(balls.map(\.strikerID), [p1, p1, p1, p1, p2])
        BallCorrections.setStriker(p2, for: third, in: innings)
        BallCorrections.finish(innings, match: match, lookup: lookup)
        XCTAssertEqual(balls.map(\.strikerID), [p1, p1, p2, p2, p1])

        // First ball of the innings: fixes the openers.
        BallCorrections.setStriker(p2, for: balls[0], in: innings)
        BallCorrections.finish(innings, match: match, lookup: lookup)
        XCTAssertEqual(innings.openerStrikerID, p2)
        XCTAssertEqual(balls[0].strikerID, p2)
    }
}
