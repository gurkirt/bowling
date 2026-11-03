//
//  Stats.swift
//  CricReel
//
//  Derives per-player batting and bowling figures by aggregating deliveries.
//

import Foundation

struct BattingLine: Identifiable {
    var playerID: UUID
    var runs: Int = 0
    var ballsFaced: Int = 0
    var fours: Int = 0
    var sixes: Int = 0
    var isOut: Bool = false
    var dismissal: DismissalType? = nil
    /// Retired hurt and hasn't come back (yet).
    var retiredHurt: Bool = false

    var id: UUID { playerID }
    var strikeRate: Double {
        ballsFaced == 0 ? 0 : Double(runs) / Double(ballsFaced) * 100.0
    }
}

struct BowlingLine: Identifiable {
    var playerID: UUID
    var legalBalls: Int = 0
    var runsConceded: Int = 0
    var wickets: Int = 0
    var maidens: Int = 0
    var wides: Int = 0
    var noBalls: Int = 0

    var id: UUID { playerID }

    var oversDisplay: String { "\(legalBalls / 6).\(legalBalls % 6)" }
    var economy: Double {
        legalBalls == 0 ? 0 : Double(runsConceded) / (Double(legalBalls) / 6.0)
    }
}

private struct BowlerOver: Hashable { let bowler: UUID; let over: Int }

enum StatsBuilder {

    static func batting(from deliveries: [Delivery]) -> [UUID: BattingLine] {
        var lines: [UUID: BattingLine] = [:]
        func line(_ id: UUID) -> BattingLine { lines[id] ?? BattingLine(playerID: id) }

        for d in deliveries.sorted(by: { $0.sequence < $1.sequence }) {
            var l = line(d.strikerID)
            l.runs += d.runsOffBat
            if d.facedByBatsman { l.ballsFaced += 1 }
            if d.extraType == .none {
                if d.runsOffBat == 4 { l.fours += 1 }
                if d.runsOffBat == 6 { l.sixes += 1 }
            }
            lines[d.strikerID] = l

            if d.isWicket, let outID = d.dismissedPlayerID {
                var o = line(outID)
                o.isOut = true
                o.dismissal = d.dismissalType
                o.retiredHurt = false
                lines[outID] = o
            } else if d.dismissalType == .retiredHurt, let id = d.dismissedPlayerID {
                var o = line(id)
                o.retiredHurt = true
                lines[id] = o
            }
            // A retired-hurt batter who comes back in is batting again.
            if let back = d.newBatterID, lines[back]?.retiredHurt == true {
                lines[back]?.retiredHurt = false
            }
        }
        return lines
    }

    static func bowling(from deliveries: [Delivery]) -> [UUID: BowlingLine] {
        var lines: [UUID: BowlingLine] = [:]
        func line(_ id: UUID) -> BowlingLine { lines[id] ?? BowlingLine(playerID: id) }

        let deliveries = deliveries.filter { !$0.isRetirement }
        for d in deliveries {
            var l = line(d.bowlerID)
            if d.isLegalDelivery { l.legalBalls += 1 }
            l.runsConceded += d.bowlerChargedRuns
            if d.extraType == .wide { l.wides += 1 }
            if d.extraType == .noBall { l.noBalls += 1 }
            if d.isWicket, let type = d.dismissalType, type.creditedToBowler {
                l.wickets += 1
            }
            lines[d.bowlerID] = l
        }

        // Maidens: a completed over in which the bowler concedes 0 runs.
        let byBowlerOver = Dictionary(grouping: deliveries) { BowlerOver(bowler: $0.bowlerID, over: $0.overNumber) }
        for (key, balls) in byBowlerOver {
            let legal = balls.filter { $0.isLegalDelivery }.count
            let conceded = balls.reduce(0) { $0 + $1.bowlerChargedRuns }
            if legal >= 6 && conceded == 0 { lines[key.bowler]?.maidens += 1 }
        }
        return lines
    }
}

/// Compact figure strings for overlays, cards and filter summaries.
enum FiguresText {
    /// "28 (17)", with "*" when not out at the end of an innings summary.
    static func score(_ b: BattingLine, notOutStar: Bool = false) -> String {
        "\(b.runs)\(notOutStar && !b.isOut ? "*" : "") (\(b.ballsFaced))"
    }

    /// "3×4 · 1×6" (zero counts left out); "No boundaries" when neither.
    static func boundaries(_ b: BattingLine) -> String {
        let parts = [b.fours > 0 ? "\(b.fours)×4" : nil, b.sixes > 0 ? "\(b.sixes)×6" : nil].compactMap { $0 }
        return parts.isEmpty ? "No boundaries" : parts.joined(separator: " · ")
    }

    /// "4-0-22-2" — overs, maidens, runs, wickets.
    static func bowling(_ b: BowlingLine) -> String {
        "\(b.oversDisplay)-\(b.maidens)-\(b.runsConceded)-\(b.wickets)"
    }

    /// "Joys Rajan 32* (18) · 3×4 · 1×6 · SR 177.8"
    static func battingLine(_ b: BattingLine, name: String) -> String {
        var parts = ["\(name) \(score(b, notOutStar: true))"]
        if b.fours + b.sixes > 0 { parts.append(boundaries(b)) }
        if b.ballsFaced > 0 { parts.append(String(format: "SR %.1f", b.strikeRate)) }
        return parts.joined(separator: " · ")
    }

    /// "Anil Kumar 4-0-22-2 · Econ 5.50"
    static func bowlingLine(_ b: BowlingLine, name: String) -> String {
        var line = "\(name) \(bowling(b))"
        if b.legalBalls > 0 { line += String(format: " · Econ %.2f", b.economy) }
        return line
    }
}
