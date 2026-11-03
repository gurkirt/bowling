//
//  ClubRulesTests.swift
//  CricReelTests
//
//  Last man stands, retirements, min bowlers, re-flowing an edited innings, and the
//  squad-paste parser.
//

import XCTest
import SwiftData
@testable import CricReel

final class ClubRulesTests: XCTestCase {

    let p1 = UUID(), p2 = UUID(), p3 = UUID(), p4 = UUID()
    /// Keeps the in-memory store alive for the duration of a test.
    private var container: ModelContainer?

    private func rules(lineup: Int, lms: Bool = false, overs: Int = 6) -> InningsRules {
        InningsRules(oversLimit: overs, ballsPerOver: 6, runsPerWide: 1, runsPerNoBall: 1,
                     wideIsLegalBall: false, noBallIsLegalBall: false,
                     lineupSize: lineup, target: nil, lastManStands: lms)
    }

    private func event(_ seq: Int, striker: UUID, nonStriker: UUID, runs: Int = 0, legal: Bool = true,
                       wicket: Bool = false, dismissed: UUID? = nil, newBatter: UUID? = nil,
                       after: (UUID?, UUID?)? = nil) -> DeliveryData {
        DeliveryData(sequence: seq, strikerID: striker, nonStrikerID: nonStriker, bowlerID: UUID(),
                     runsOffBat: runs, extraType: .none, extraRuns: 0, physicalRuns: runs,
                     isLegalDelivery: legal, isWicket: wicket,
                     strikerAfterID: after?.0, nonStrikerAfterID: after?.1,
                     newBatterID: newBatter, dismissedPlayerID: dismissed)
    }

    // MARK: - Last man stands

    /// Three batters: two wickets leave p2 alone; he bats on without strike rotation and
    /// the side is all out only when he's out too.
    func testLastManStandsBatsOnAlone() {
        let r = rules(lineup: 3, lms: true)
        let order = [p1, p2, p3]
        var list = [event(0, striker: p1, nonStriker: p2, wicket: true, dismissed: p1,
                          newBatter: p3, after: (p3, p2))]
        list.append(event(1, striker: p3, nonStriker: p2, wicket: true, dismissed: p3, after: (p2, nil)))
        var s = ScoringEngine.computeState(battingOrder: order, deliveries: list, rules: r)
        XCTAssertFalse(s.isAllOut)
        XCTAssertEqual(s.strikerID, p2)
        XCTAssertNil(s.nonStrikerID)

        // A single (odd runs) and the end of the over don't move the lone batter off strike.
        list.append(event(2, striker: p2, nonStriker: p2, runs: 1))
        for i in 3..<6 { list.append(event(i, striker: p2, nonStriker: p2)) }
        s = ScoringEngine.computeState(battingOrder: order, deliveries: list, rules: r)
        XCTAssertEqual(s.oversCompleted, 1)
        XCTAssertEqual(s.strikerID, p2)
        XCTAssertNil(s.nonStrikerID)

        list.append(event(6, striker: p2, nonStriker: p2, wicket: true, dismissed: p2))
        s = ScoringEngine.computeState(battingOrder: order, deliveries: list, rules: r)
        XCTAssertTrue(s.isAllOut)
        XCTAssertTrue(s.isInningsComplete)
    }

    func testWithoutLastManStandsSecondWicketIsAllOut() {
        let r = rules(lineup: 3, lms: false)
        let list = [
            event(0, striker: p1, nonStriker: p2, wicket: true, dismissed: p1, newBatter: p3, after: (p3, p2)),
            event(1, striker: p3, nonStriker: p2, wicket: true, dismissed: p3),
        ]
        let s = ScoringEngine.computeState(battingOrder: [p1, p2, p3], deliveries: list, rules: r)
        XCTAssertTrue(s.isAllOut)
    }

    // MARK: - Retirements

    func testRetiredHurtCanComeBack() {
        let order = [p1, p2, p3, p4]
        let r = rules(lineup: 4)
        // p1 retires hurt before any ball is bowled, p3 comes in on strike.
        let list = [event(0, striker: p1, nonStriker: p2, legal: false,
                          dismissed: p1, newBatter: p3, after: (p3, p2))]
        let s = ScoringEngine.computeState(battingOrder: order, deliveries: list, rules: r)
        XCTAssertEqual(s.wickets, 0)
        XCTAssertEqual(s.legalBalls, 0)
        XCTAssertEqual(s.strikerID, p3)
        // Yet-to-bat first, then the retired-hurt batter.
        XCTAssertEqual(ScoringEngine.availableBatters(battingOrder: order, deliveries: list, state: s), [p4, p1])
    }

    func testRetiredOutIsAWicketAndCantReturn() {
        let order = [p1, p2, p3, p4]
        let r = rules(lineup: 4)
        let list = [event(0, striker: p1, nonStriker: p2, legal: false, wicket: true,
                          dismissed: p1, newBatter: p3, after: (p3, p2))]
        let s = ScoringEngine.computeState(battingOrder: order, deliveries: list, rules: r)
        XCTAssertEqual(s.wickets, 1)
        XCTAssertEqual(ScoringEngine.availableBatters(battingOrder: order, deliveries: list, state: s), [p4])
    }

    // MARK: - Replay

    func testPreStatesMatchPrefixReplay() {
        let order = [p1, p2, p3, p4]
        let r = rules(lineup: 4)
        let list = (0..<9).map { event($0, striker: p1, nonStriker: p2, runs: $0 % 3) }
        let pre = ScoringEngine.preStates(battingOrder: order, deliveries: list, rules: r)
        XCTAssertEqual(pre.count, list.count)
        for i in list.indices {
            let prefix = ScoringEngine.computeState(battingOrder: order, deliveries: Array(list.prefix(i)), rules: r)
            XCTAssertEqual(pre[i].legalBalls, prefix.legalBalls)
            XCTAssertEqual(pre[i].strikerID, prefix.strikerID)
            XCTAssertEqual(pre[i].totalRuns, prefix.totalRuns)
        }
    }

    // MARK: - SwiftData-backed rules

    @MainActor
    private func makeMatch(minBowlers: Int, overs: Int) throws -> (ModelContext, Match, Innings, [UUID]) {
        let schema = Schema([Player.self, Team.self, Match.self, Innings.self, Delivery.self,
                             NetSession.self, NetDelivery.self])
        let container = try ModelContainer(for: schema, configurations: ModelConfiguration(isStoredInMemoryOnly: true))
        let context = ModelContext(container)
        let bowlers = (0..<4).map { _ in UUID() }
        let match = Match(oversPerInnings: overs, playersPerSide: 4, minBowlers: minBowlers,
                          teamALineupIDs: [p1, p2, p3, p4], teamBLineupIDs: bowlers)
        let innings = Innings(order: 1, battingTeamIsA: true, openerStrikerID: p1, openerNonStrikerID: p2)
        context.insert(match)
        innings.match = match
        self.container = container
        return (context, match, innings, bowlers)
    }

    @MainActor
    private func bowlOver(_ over: Int, by bowler: UUID, in innings: Innings, context: ModelContext) {
        for b in 1...6 {
            let d = Delivery(sequence: innings.deliveries.count, overNumber: over, ballInOver: b,
                             strikerID: p1, nonStrikerID: p2, bowlerID: bowler)
            context.insert(d)
            innings.deliveries.append(d)
        }
    }

    /// 3 overs, min 3 bowlers: after two different bowlers, the last over must go to a
    /// bowler who hasn't bowled yet.
    @MainActor
    func testMinBowlersRestrictsLastOver() throws {
        let (context, match, innings, b) = try makeMatch(minBowlers: 3, overs: 3)
        bowlOver(0, by: b[0], in: innings, context: context)
        bowlOver(1, by: b[1], in: innings, context: context)
        let choice = MatchScoring.bowlerChoice(for: innings, in: match, excluding: b[1])
        XCTAssertEqual(choice.ids, [b[2], b[3]])
        XCTAssertNotNil(choice.note)
    }

    @MainActor
    func testMinBowlersDoesNotRestrictEarly() throws {
        let (context, match, innings, b) = try makeMatch(minBowlers: 3, overs: 6)
        bowlOver(0, by: b[0], in: innings, context: context)
        let choice = MatchScoring.bowlerChoice(for: innings, in: match, excluding: b[0])
        XCTAssertEqual(choice.ids, [b[1], b[2], b[3]])
    }

    /// Editing a wide into a legal ball shifts the following ball's number.
    @MainActor
    func testReflowRenumbersAfterLegalityEdit() throws {
        let (context, match, innings, b) = try makeMatch(minBowlers: 2, overs: 6)
        let wide = Delivery(sequence: 0, overNumber: 0, ballInOver: 1, strikerID: p1, nonStrikerID: p2,
                            bowlerID: b[0], extraType: .wide, extraRuns: 1, bowlerChargedRuns: 1,
                            isLegalDelivery: false, facedByBatsman: false)
        let dot = Delivery(sequence: 1, overNumber: 0, ballInOver: 1, strikerID: p1, nonStrikerID: p2, bowlerID: b[0])
        [wide, dot].forEach { context.insert($0); innings.deliveries.append($0) }

        wide.extraType = .none
        wide.extraRuns = 0
        wide.bowlerChargedRuns = 0
        wide.isLegalDelivery = true
        wide.facedByBatsman = true
        MatchScoring.reflow(innings, in: match)
        XCTAssertEqual(wide.ballInOver, 1)
        XCTAssertEqual(dot.ballInOver, 2)
    }

    @MainActor
    func testReplaceBatterRewritesInnings() throws {
        let (context, _, innings, b) = try makeMatch(minBowlers: 2, overs: 6)
        let d = Delivery(sequence: 0, overNumber: 0, ballInOver: 1, strikerID: p1, nonStrikerID: p2,
                         bowlerID: b[0], runsOffBat: 4, physicalRuns: 4, bowlerChargedRuns: 4)
        context.insert(d)
        innings.deliveries.append(d)
        MatchScoring.replaceBatter(p1, with: p4, in: innings)
        XCTAssertEqual(innings.openerStrikerID, p4)
        XCTAssertEqual(d.strikerID, p4)
        XCTAssertEqual(StatsBuilder.batting(from: innings.orderedDeliveries)[p4]?.runs, 4)
    }

    // MARK: - Squad paste + reel names

    func testTwoTeamPaste() {
        let text = """
        Kerala Warriors (KW); Zurich Mavericks Adliswil (ZMA)
        1 Joys Rajan; Anil Kumar
        2 Deepu Stephen; Brighton Thomas
        7 Ajay Babu; Vijay Gulati
        10 Ajay Babu; Gurkirt Singh
        """
        XCTAssertEqual(SquadParser.columnCount(in: text), 2)
        let left = SquadParser.parse(text, column: 0)
        XCTAssertEqual(left.teamName, "Kerala Warriors")
        XCTAssertEqual(left.teamReel, "KW")
        XCTAssertEqual(left.names, ["Joys Rajan", "Deepu Stephen", "Ajay Babu"])   // duplicate dropped
        let right = SquadParser.parse(text, column: 1)
        XCTAssertEqual(right.teamName, "Zurich Mavericks Adliswil")
        XCTAssertEqual(right.names, ["Anil Kumar", "Brighton Thomas", "Vijay Gulati", "Gurkirt Singh"])
    }

    func testSingleListPaste() {
        let text = """
        1. Virat Kohli (c)
        2) MS Dhoni (WK), Rohit Sharma
        • Jasprit Bumrah*
        MS Dhoni (WK)
        """
        XCTAssertEqual(SquadParser.columnCount(in: text), 1)
        let r = SquadParser.parse(text)
        XCTAssertNil(r.teamName)
        XCTAssertEqual(r.names, ["Virat Kohli", "MS Dhoni", "Rohit Sharma", "Jasprit Bumrah"])
    }

    func testReelNames() {
        XCTAssertEqual(ReelNames.team(from: "Zurich Mavericks Adliswil"), "ZMA")
        XCTAssertEqual(ReelNames.team(from: "Gladiators"), "GLA")
        XCTAssertEqual(ReelNames.player(from: "Deepak Moghadas Sathyaprakash"), "Deepak")
        XCTAssertEqual(ReelNames.player(from: "Abdulqahar Popalzai"), "Abdulqah")
    }
}
