//
//  MatchScoring.swift
//  CricReel
//
//  Bridges SwiftData models to the pure ScoringEngine: batting order, openers, rules,
//  derived state, chase target, run rates and bowler quota.
//

import Foundation

enum MatchScoring {

    static func battingOrder(for innings: Innings, in match: Match) -> [UUID] {
        match.lineupIDs(isTeamA: innings.battingTeamIsA)
    }

    static func bowlingOrder(for innings: Innings, in match: Match) -> [UUID] {
        match.lineupIDs(isTeamA: !innings.battingTeamIsA)
    }

    static func deliveryData(for innings: Innings) -> [DeliveryData] {
        innings.orderedDeliveries.map(DeliveryData.init)
    }

    /// Chosen openers (falls back to the first two in the batting order).
    static func openers(for innings: Innings, in match: Match) -> (striker: UUID, nonStriker: UUID?)? {
        let order = battingOrder(for: innings, in: match)
        if let s = innings.openerStrikerID {
            return (s, innings.openerNonStrikerID)
        }
        guard let first = order.first else { return nil }
        return (first, order.count > 1 ? order[1] : nil)
    }

    /// Whether openers still need to be chosen for this innings.
    static func needsOpeners(_ innings: Innings) -> Bool {
        innings.openerStrikerID == nil && innings.deliveries.isEmpty
    }

    static func firstInningsTotal(in match: Match) -> Int? {
        guard let first = match.innings.first(where: { $0.order == 1 }) else { return nil }
        return state(for: first, in: match, target: nil).totalRuns
    }

    static func target(for innings: Innings, in match: Match) -> Int? {
        guard innings.order == 2, let t = firstInningsTotal(in: match) else { return nil }
        return t + 1
    }

    static func rules(for match: Match, innings: Innings, target: Int?) -> InningsRules {
        InningsRules(
            oversLimit: match.oversPerInnings,
            ballsPerOver: match.ballsPerOver,
            runsPerWide: match.runsPerWide,
            runsPerNoBall: match.runsPerNoBall,
            wideIsLegalBall: match.wideIsLegalBall,
            noBallIsLegalBall: match.noBallIsLegalBall,
            lineupSize: max(2, match.playersPerSide),
            target: target,
            lastManStands: match.lastManStands)
    }

    static func rules(for match: Match, innings: Innings) -> InningsRules {
        rules(for: match, innings: innings, target: target(for: innings, in: match))
    }

    static func state(for innings: Innings, in match: Match) -> InningsState {
        state(for: innings, in: match, target: target(for: innings, in: match))
    }

    static func state(for innings: Innings, in match: Match, target: Int?) -> InningsState {
        ScoringEngine.computeState(
            battingOrder: battingOrder(for: innings, in: match),
            deliveries: deliveryData(for: innings),
            rules: rules(for: match, innings: innings, target: target),
            openers: openers(for: innings, in: match))
    }

    /// State computed from an explicit delivery list (used by undo, where the SwiftData
    /// relationship may not reflect a just-deleted delivery synchronously).
    static func state(for innings: Innings, in match: Match, deliveries: [Delivery]) -> InningsState {
        ScoringEngine.computeState(
            battingOrder: battingOrder(for: innings, in: match),
            deliveries: deliveries.map(DeliveryData.init),
            rules: rules(for: match, innings: innings),
            openers: openers(for: innings, in: match))
    }

    static func appearedBatters(for innings: Innings, in match: Match) -> Set<UUID> {
        ScoringEngine.appearedBatters(
            battingOrder: battingOrder(for: innings, in: match),
            deliveries: deliveryData(for: innings),
            openers: openers(for: innings, in: match))
    }

    /// Who can come in next (yet to bat first, then retired-hurt batters who may return).
    static func availableBatters(for innings: Innings, in match: Match) -> [UUID] {
        ScoringEngine.availableBatters(
            battingOrder: battingOrder(for: innings, in: match),
            deliveries: deliveryData(for: innings),
            state: state(for: innings, in: match),
            openers: openers(for: innings, in: match))
    }

    /// True when one batter is left batting on alone (last man stands).
    static func isBattingAlone(_ state: InningsState) -> Bool {
        state.strikerID != nil && state.nonStrikerID == nil
    }

    // MARK: - Bowler quota

    /// Overs bowled (distinct over indices) per bowler in this innings.
    static func oversBowled(for innings: Innings) -> [UUID: Int] {
        var overs: [UUID: Set<Int>] = [:]
        for d in innings.orderedDeliveries where !d.isRetirement {
            overs[d.bowlerID, default: []].insert(d.overNumber)
        }
        return overs.mapValues { $0.count }
    }

    /// Bowlers eligible to bowl the next over: on the bowling side, not the bowler who
    /// bowled the previous over, and with quota remaining (if a max is set).
    static func eligibleBowlers(for innings: Innings, in match: Match, excluding lastBowler: UUID?) -> [UUID] {
        bowlerChoice(for: innings, in: match, excluding: lastBowler).ids
    }

    /// Eligible bowlers plus a note explaining any restriction. Enforces "min bowlers":
    /// once every remaining over is needed to reach the minimum, only bowlers who haven't
    /// bowled yet are offered (falls back to everyone if that would leave nobody).
    static func bowlerChoice(for innings: Innings, in match: Match,
                             excluding lastBowler: UUID?) -> (ids: [UUID], note: String?) {
        let overs = oversBowled(for: innings)
        let maxOvers = match.maxOversPerBowler
        let base = bowlingOrder(for: innings, in: match).filter { id in
            if id == lastBowler { return false }
            if maxOvers > 0, (overs[id] ?? 0) >= maxOvers { return false }
            return true
        }
        let used = Set(overs.keys)
        let needNew = match.minBowlers - used.count
        let oversLeft = match.oversPerInnings - state(for: innings, in: match).oversCompleted
        guard needNew > 0, oversLeft > 0, needNew >= oversLeft else {
            let note = needNew > 0 && match.minBowlers > 2
                ? "At least \(match.minBowlers) bowlers must bowl: \(needNew) more needed in \(oversLeft) overs."
                : nil
            return (base, note)
        }
        let fresh = base.filter { !used.contains($0) }
        if fresh.isEmpty { return (base, nil) }
        return (fresh, "At least \(match.minBowlers) bowlers must bowl, so only bowlers who haven't bowled yet can bowl this over.")
    }

    // MARK: - Corrections

    /// "Wrong batter entered": swap a batter for a lineup player who hasn't batted, in
    /// every delivery of the innings (and the openers), so the record is as if the right
    /// player had been entered from the start.
    static func replaceBatter(_ wrong: UUID, with right: UUID, in innings: Innings) {
        func fix(_ id: UUID) -> UUID { id == wrong ? right : id }
        func fix(_ id: UUID?) -> UUID? { id.map { $0 == wrong ? right : $0 } }
        innings.openerStrikerID = fix(innings.openerStrikerID)
        innings.openerNonStrikerID = fix(innings.openerNonStrikerID)
        for d in innings.deliveries {
            d.strikerID = fix(d.strikerID)
            d.nonStrikerID = fix(d.nonStrikerID)
            d.strikerAfterID = fix(d.strikerAfterID)
            d.nonStrikerAfterID = fix(d.nonStrikerAfterID)
            d.newBatterID = fix(d.newBatterID)
            d.dismissedPlayerID = fix(d.dismissedPlayerID)
        }
    }

    /// The pad input that would have produced this delivery (for editing / commentary).
    static func ballInput(from d: Delivery) -> BallInput {
        var i = BallInput()
        i.extra = d.extraType
        switch d.extraType {
        case .none, .noBall: i.padRuns = d.runsOffBat
        case .wide:          i.padRuns = d.physicalRuns
        case .bye, .legBye:  i.padRuns = d.extraRuns
        }
        i.isWicket = d.isWicket
        i.dismissal = d.dismissalType
        i.dismissedPlayerID = d.dismissedPlayerID
        i.fielderID = d.fielderID
        i.newBatterID = d.newBatterID
        i.strikerAfterID = d.strikerAfterID
        i.nonStrikerAfterID = d.nonStrikerAfterID
        return i
    }

    /// Regenerate commentary text after edits (names / outcomes may have changed).
    static func refreshCommentary(_ innings: Innings, lookup: PlayerLookup) {
        for d in innings.deliveries where !d.isRetirement {
            let resolved = ResolvedDelivery(runsOffBat: d.runsOffBat, extraRuns: d.extraRuns,
                                            physicalRuns: d.physicalRuns, bowlerChargedRuns: d.bowlerChargedRuns,
                                            isLegal: d.isLegalDelivery, faced: d.facedByBatsman)
            d.commentary = ScoringEngine.commentary(
                bowler: lookup.name(d.bowlerID), striker: lookup.name(d.strikerID),
                input: ballInput(from: d), resolved: resolved,
                dismissedName: d.dismissedPlayerID.map { lookup.name($0) },
                fielderName: d.fielderID.map { lookup.name($0) })
        }
    }

    /// After a past ball is edited: re-number every delivery's over/ball and re-derive who
    /// was on strike from a replay. Explicit post-states (wickets, retirements, manual
    /// strike swaps) are kept as recorded.
    static func reflow(_ innings: Innings, in match: Match) {
        let ordered = innings.orderedDeliveries
        let pre = ScoringEngine.preStates(
            battingOrder: battingOrder(for: innings, in: match),
            deliveries: ordered.map(DeliveryData.init),
            rules: rules(for: match, innings: innings),
            openers: openers(for: innings, in: match))
        for (d, st) in zip(ordered, pre) {
            d.overNumber = st.nextOverNumber
            d.ballInOver = st.nextBallInOver
            if let striker = st.strikerID {
                d.strikerID = striker
                d.nonStrikerID = st.nonStrikerID ?? striker
            }
        }
    }

    // MARK: - Run rates

    static func currentRunRate(_ state: InningsState) -> Double {
        state.oversAsDouble == 0 ? 0 : Double(state.totalRuns) / state.oversAsDouble
    }

    static func requiredRunRate(_ state: InningsState, match: Match, target: Int?) -> Double? {
        guard let target else { return nil }
        let ballsBowled = state.oversCompleted * match.ballsPerOver + state.ballsThisOver
        let ballsRemaining = match.oversPerInnings * match.ballsPerOver - ballsBowled
        guard ballsRemaining > 0 else { return nil }
        let runsNeeded = max(0, target - state.totalRuns)
        return Double(runsNeeded) / (Double(ballsRemaining) / Double(match.ballsPerOver))
    }

    // MARK: - Team score summaries

    /// (runs, wickets, oversDisplay, hasBatted) for the given side.
    static func teamScore(isTeamA: Bool, in match: Match) -> (runs: Int, wickets: Int, overs: String, batted: Bool) {
        guard let innings = match.innings.first(where: { $0.battingTeamIsA == isTeamA }),
              !innings.deliveries.isEmpty else {
            return (0, 0, "0.0", false)
        }
        let s = state(for: innings, in: match)
        return (s.totalRuns, s.wickets, s.oversDisplay, true)
    }
}
