//
//  ClipOverlay.swift
//  CricReel
//
//  Single source of truth for the clip caption overlay: the content model + accent,
//  a SwiftUI view for in-app playback, and a share sheet. The exported (burned-in)
//  version is rendered from the same `OverlayInfo` in HighlightBuilder.
//

import SwiftUI
import UIKit

enum OverlayAccent {
    case four, six, wicket, neutral

    var color: Color {
        switch self {
        case .four:    return .green
        case .six:     return .purple
        case .wicket:  return .red
        case .neutral: return Color(.systemGray)
        }
    }
    var uiColor: UIColor {
        switch self {
        case .four:    return .systemGreen
        case .six:     return .systemPurple
        case .wicket:  return .systemRed
        case .neutral: return .systemGray
        }
    }
}

/// One white chip in the score strip; flips from `before` to `after` at the result reveal.
struct OverlayChip: Hashable {
    let before: String
    let after: String
    init(_ before: String, _ after: String? = nil) {
        self.before = before
        self.after = after ?? before
    }
    func text(revealed: Bool) -> String { revealed ? after : before }
}

/// One corner of the score strip: a bold title chip ("KW", "Joys") over smaller chips.
struct OverlaySide: Hashable {
    let title: String
    let chips: [OverlayChip]
    static let empty = OverlaySide(title: "", chips: [])
    var isEmpty: Bool { title.isEmpty && chips.isEmpty }
}

/// Everything needed to caption one delivery's clip. The score strip renders as white
/// chips: team over [score][overs] on the left, opponent on the right — or, when a reel
/// follows a player, that batter's / bowler's running figures instead.
struct OverlayInfo {
    let left: OverlaySide
    let right: OverlaySide
    /// "Bumrah → Kohli" — shown until the reveal.
    let delivery: String
    /// Big centre reveal: "4" / "6" / "•" / "Wd2" for runs, dismissal name for wickets.
    let result: String
    let accent: OverlayAccent
}

/// Which player(s) a clip's strip follows. Empty = the usual team scores.
struct OverlayFocus: Equatable {
    var batterID: UUID?
    var bowlerID: UUID?
    static let none = OverlayFocus()
    var isEmpty: Bool { batterID == nil && bowlerID == nil }
}

enum ClipOverlay {

    static func info(for d: Delivery, match: Match, lookup: PlayerLookup,
                     focus: OverlayFocus = .none) -> OverlayInfo {
        let left: OverlaySide, right: OverlaySide
        if focus.isEmpty {
            (left, right) = teamSides(for: d, match: match)
        } else {
            let sides = [focus.batterID.map { batterSide($0, at: d, lookup: lookup) },
                         focus.bowlerID.map { bowlerSide($0, at: d, lookup: lookup) }].compactMap { $0 }
            left = sides[0]
            right = sides.count > 1 ? sides[1] : .empty
        }
        return OverlayInfo(
            left: left, right: right,
            delivery: "\(lookup.reel(d.bowlerID)) → \(lookup.reel(d.strikerID))",
            result: d.isWicket ? DeliveryFormatting.outcome(d) : DeliveryFormatting.badge(d),
            accent: accent(for: d))
    }

    static func accent(for d: Delivery) -> OverlayAccent {
        if d.isWicket { return .wicket }
        if d.extraType == .none {
            if d.runsOffBat == 4 { return .four }
            if d.runsOffBat == 6 { return .six }
        }
        return .neutral
    }

    /// Balls of this innings up to `d` — before (excluding) and after (including) it.
    private static func inningsSoFar(_ d: Delivery) -> (before: [Delivery], after: [Delivery]) {
        let balls = d.innings?.orderedDeliveries ?? [d]
        return (balls.filter { $0.sequence < d.sequence }, balls.filter { $0.sequence <= d.sequence })
    }

    /// Batter's running score in this innings: "28 (17)" and "3×4 · 1×6".
    static func batterSide(_ id: UUID, at d: Delivery, lookup: PlayerLookup) -> OverlaySide {
        let so = inningsSoFar(d)
        let b = StatsBuilder.batting(from: so.before)[id] ?? BattingLine(playerID: id)
        let a = StatsBuilder.batting(from: so.after)[id] ?? BattingLine(playerID: id)
        var chips = [OverlayChip(FiguresText.score(b), FiguresText.score(a))]
        if a.fours + a.sixes > 0 { chips.append(OverlayChip(FiguresText.boundaries(b), FiguresText.boundaries(a))) }
        return OverlaySide(title: lookup.reel(id), chips: chips)
    }

    /// Bowler's running figures in this innings: "2-14" and "2.3 ov".
    static func bowlerSide(_ id: UUID, at d: Delivery, lookup: PlayerLookup) -> OverlaySide {
        let so = inningsSoFar(d)
        let b = StatsBuilder.bowling(from: so.before)[id] ?? BowlingLine(playerID: id)
        let a = StatsBuilder.bowling(from: so.after)[id] ?? BowlingLine(playerID: id)
        return OverlaySide(title: lookup.reel(id), chips: [
            OverlayChip("\(b.wickets)-\(b.runsConceded)", "\(a.wickets)-\(a.runsConceded)"),
            OverlayChip("\(b.oversDisplay) ov", "\(a.oversDisplay) ov"),
        ])
    }

    /// Team score strip: [team] over [score][overs] · [opponent] over [opponent total in a chase].
    static func teamSides(for d: Delivery, match: Match) -> (OverlaySide, OverlaySide) {
        let score = scoreParts(for: d, match: match)
        return (OverlaySide(title: score.team, chips: [OverlayChip(score.before, score.after),
                                                       OverlayChip(score.oversBefore, score.oversAfter)]),
                OverlaySide(title: score.opponent, chips: score.opponentScore.map { [OverlayChip($0)] } ?? []))
    }

    /// Chip contents for the score strip. Overs count only advances for legal
    /// deliveries (a wide/no-ball leaves "2.3/20" unchanged at the reveal).
    static func scoreParts(for d: Delivery, match: Match)
        -> (team: String, before: String, after: String,
            oversBefore: String, oversAfter: String,
            opponent: String, opponentScore: String?) {
        let limit = match.oversPerInnings
        guard let innings = d.innings else {
            let team = match.teamReelName(isTeamA: true)
            return (team, "0/0", "0/0", "0.0/\(limit)", "0.0/\(limit)",
                    match.teamReelName(isTeamA: false), nil)
        }
        let battingIsA = innings.battingTeamIsA
        var runsBefore = 0, wktsBefore = 0
        for x in innings.orderedDeliveries where x.sequence < d.sequence {
            runsBefore += x.totalRuns
            if x.isWicket { wktsBefore += 1 }
        }
        let runsAfter = runsBefore + d.totalRuns
        let wktsAfter = wktsBefore + (d.isWicket ? 1 : 0)

        // d.ballInOver is the (1-based) legal ball being bowled.
        let oversBefore = "\(d.overNumber).\(max(0, d.ballInOver - 1))/\(limit)"
        let oversAfter: String
        if !d.isLegalDelivery {
            oversAfter = oversBefore
        } else if d.ballInOver >= match.ballsPerOver {
            oversAfter = "\(d.overNumber + 1).0/\(limit)"
        } else {
            oversAfter = "\(d.overNumber).\(d.ballInOver)/\(limit)"
        }

        let opponentScore: String?
        if MatchScoring.target(for: innings, in: match) != nil {
            let other = MatchScoring.teamScore(isTeamA: !battingIsA, in: match)
            opponentScore = "\(other.runs)/\(other.wickets)"
        } else {
            opponentScore = nil
        }
        return (match.teamReelName(isTeamA: battingIsA),
                "\(runsBefore)/\(wktsBefore)", "\(runsAfter)/\(wktsAfter)",
                oversBefore, oversAfter,
                match.teamReelName(isTeamA: !battingIsA), opponentScore)
    }
}

/// In-app playback overlay — fills the video frame. White score chips along the top
/// (accent bar turns the result colour at the reveal), "Bowler → Batter" centred until
/// the reveal, then the result in big white letters. Same delayed-reveal style as the
/// burned-in reels, driven by the same setting.
struct ClipOverlayView: View {
    let info: OverlayInfo
    var revealDelay: Double = SettingsStore.shared.overlayRevealDelay

    @State private var revealed = false

    var body: some View {
        GeometryReader { geo in
            ZStack {
                VStack {
                    scoreStrip
                        .padding(.top, 12)
                    Spacer()
                }

                // Delivery / result sit 22% of the way down, clear of the action.
                Group {
                    if revealed {
                        Text(info.result)
                            .font(.system(size: 56, weight: .heavy))
                            .foregroundStyle(resultColor)
                            .shadow(color: .black.opacity(0.9), radius: 12, y: 3)
                            .lineLimit(1).minimumScaleFactor(0.35)
                            .padding(.horizontal, 24)
                            .transition(.scale(scale: 0.6).combined(with: .opacity))
                    } else {
                        Text(info.delivery)
                            .font(.system(size: 22, weight: .semibold))
                            .foregroundStyle(.white)
                            .shadow(color: .black.opacity(0.8), radius: 7, y: 2)
                            .lineLimit(1).minimumScaleFactor(0.5)
                            .padding(.horizontal, 24)
                    }
                }
                .position(x: geo.size.width / 2, y: geo.size.height * 0.22)
            }
        }
        .allowsHitTesting(false)
        .task {
            revealed = false
            try? await Task.sleep(nanoseconds: UInt64(max(0.2, revealDelay) * 1_000_000_000))
            withAnimation(.spring(response: 0.35, dampingFraction: 0.7)) { revealed = true }
        }
    }

    /// Reveal text takes the accent colour (white for plain runs/dots).
    private var resultColor: Color {
        info.accent == .neutral ? .white : info.accent.color
    }

    /// Two rows each side, inset toward the middle: title (bigger) on top, smaller
    /// chips beneath it; the right side mirrored.
    private var scoreStrip: some View {
        HStack(alignment: .top) {
            side(info.left, alignment: .leading)
            Spacer(minLength: 10)
            side(info.right, alignment: .trailing)
        }
        .padding(.horizontal, 28)
    }

    @ViewBuilder
    private func side(_ side: OverlaySide, alignment: HorizontalAlignment) -> some View {
        if !side.isEmpty {
            VStack(alignment: alignment, spacing: 5) {
                chip(side.title, font: .title3.weight(.bold))
                HStack(spacing: 5) {
                    ForEach(side.chips, id: \.self) { c in
                        chip(c.text(revealed: revealed), font: .callout.weight(.semibold))
                    }
                }
            }
        }
    }

    private func chip(_ text: String, font: Font) -> some View {
        Text(text)
            .font(font).monospacedDigit()
            .foregroundStyle(.black)
            .lineLimit(1)
            .padding(.horizontal, 10).padding(.vertical, 6)
            .background(.white, in: RoundedRectangle(cornerRadius: 7))
    }
}

/// UIActivityViewController wrapper for sharing a captioned clip URL.
struct ShareSheet: UIViewControllerRepresentable {
    let url: URL
    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: [url], applicationActivities: nil)
    }
    func updateUIViewController(_ vc: UIActivityViewController, context: Context) {}
}
