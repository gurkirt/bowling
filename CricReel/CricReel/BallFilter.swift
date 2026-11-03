//
//  BallFilter.swift
//  CricReel
//
//  Ball-by-ball filtering: innings (team), batter, bowler, clips-only, and outcome types
//  (4s, 6s, wickets, runs, dots, extras). The chip bar shows "who" as menus and "what"
//  as one-tap, colour-coded chips; the results bar plays or builds a reel from the match.
//

import SwiftUI

// MARK: - Model

enum BallOutcome: String, CaseIterable, Identifiable {
    case four, six, wicket, runs, dot, extra
    var id: String { rawValue }

    var label: String {
        switch self {
        case .four:   return "4s"
        case .six:    return "6s"
        case .wicket: return "Wickets"
        case .runs:   return "Runs"
        case .dot:    return "Dots"
        case .extra:  return "Extras"
        }
    }

    /// Word used in reel names / titles.
    var word: String {
        switch self {
        case .four:   return "fours"
        case .six:    return "sixes"
        case .wicket: return "wickets"
        case .runs:   return "runs"
        case .dot:    return "dots"
        case .extra:  return "extras"
        }
    }

    /// Same colours as the ball badges.
    var color: Color {
        switch self {
        case .four:   return DeliveryKind.four.color
        case .six:    return DeliveryKind.six.color
        case .wicket: return DeliveryKind.wicket.color
        case .runs:   return DeliveryKind.normal.color
        case .dot:    return DeliveryKind.dot.color
        case .extra:  return DeliveryKind.extra.color
        }
    }

    func matches(_ d: Delivery) -> Bool {
        if d.isRetirement { return false }
        switch self {
        case .four:   return d.extraType == .none && d.runsOffBat == 4 && !d.isWicket
        case .six:    return d.extraType == .none && d.runsOffBat == 6 && !d.isWicket
        case .wicket: return d.isWicket
        case .runs:   return d.extraType == .none && !d.isWicket && [1, 2, 3, 5].contains(d.runsOffBat)
        case .dot:    return d.extraType == .none && !d.isWicket && d.runsOffBat == 0
        case .extra:  return d.extraType != .none && !d.isWicket
        }
    }
}

struct BallFilter: Equatable {
    /// Innings order (1 / 2); nil = both innings.
    var inningsOrder: Int?
    var outcomes: Set<BallOutcome> = []
    var batterID: UUID?
    var bowlerID: UUID?
    var clipsOnly = false

    enum Facet { case innings, outcome, batter, bowler }

    var isActive: Bool {
        inningsOrder != nil || !outcomes.isEmpty || batterID != nil || bowlerID != nil || clipsOnly
    }

    /// Whether the delivery passes every facet except `ignoring` (for faceted counts).
    func matches(_ d: Delivery, ignoring: Facet? = nil) -> Bool {
        if ignoring != .innings, let order = inningsOrder, d.innings?.order != order { return false }
        if ignoring != .outcome, !outcomes.isEmpty, !outcomes.contains(where: { $0.matches(d) }) { return false }
        if ignoring != .batter, let b = batterID, d.strikerID != b { return false }
        if ignoring != .bowler, let b = bowlerID, d.bowlerID != b || d.isRetirement { return false }
        if clipsOnly, !ClipStore.clipExists(d.clipFilename) { return false }
        return true
    }

    /// Clip overlays follow the chosen batter / bowler instead of the team score.
    var focus: OverlayFocus { OverlayFocus(batterID: batterID, bowlerID: bowlerID) }

    /// The chosen innings' balls (or the whole match), regardless of the other facets.
    func inScope(_ deliveries: [Delivery]) -> [Delivery] {
        deliveries.filter { d in inningsOrder.map { d.innings?.order == $0 } ?? true }
    }

    /// Figure lines for the chosen players over the innings in scope, for reel cards.
    func figures(_ deliveries: [Delivery], lookup: PlayerLookup) -> [String] {
        let balls = inScope(deliveries)
        var lines: [String] = []
        if let b = batterID, let line = StatsBuilder.batting(from: balls)[b] {
            lines.append(FiguresText.battingLine(line, name: lookup.name(b)))
        }
        if let b = bowlerID, let line = StatsBuilder.bowling(from: balls)[b] {
            lines.append(FiguresText.bowlingLine(line, name: lookup.name(b)))
        }
        return lines
    }

    /// File-safe reel name, e.g. "KW_Joys_fours_sixes" or "Anil_bowling_wickets".
    func reelName(match: Match, lookup: PlayerLookup) -> String {
        var parts: [String] = []
        if let order = inningsOrder, let inn = match.innings.first(where: { $0.order == order }) {
            parts.append(match.teamReelName(isTeamA: inn.battingTeamIsA))
        }
        if let b = batterID { parts.append(lookup.reel(b)) }
        if let b = bowlerID { parts.append("\(lookup.reel(b))_bowling") }
        parts += BallOutcome.allCases.filter { outcomes.contains($0) }.map(\.word)
        let name = parts.isEmpty ? "match_selection" : (parts.count == 1 && outcomes.isEmpty ? parts[0] + "_balls" : parts.joined(separator: "_"))
        return name.replacingOccurrences(of: " ", with: "")
    }

    /// Human title for the reel's opening card, e.g. "Joys · fours & sixes".
    func reelTitle(match: Match, lookup: PlayerLookup) -> String {
        var who: [String] = []
        if let order = inningsOrder, let inn = match.innings.first(where: { $0.order == order }) {
            who.append(match.teamReelName(isTeamA: inn.battingTeamIsA))
        }
        if let b = batterID { who.append(lookup.name(b)) }
        if let b = bowlerID { who.append("\(lookup.name(b)) bowling") }
        let what = BallOutcome.allCases.filter { outcomes.contains($0) }.map(\.word)
        let whatText = what.isEmpty ? "highlights"
            : what.count == 1 ? what[0] : what.dropLast().joined(separator: ", ") + " & " + what.last!
        return who.isEmpty ? "Match \(whatText)" : who.joined(separator: " · ") + " — " + whatText
    }
}

// MARK: - Chip bar

/// Pinned under the navigation bar: "who" menus on the first row, outcome chips on the second.
struct BallFilterBar: View {
    @Binding var filter: BallFilter
    let match: Match
    let deliveries: [Delivery]
    let lookup: PlayerLookup

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    if filter.isActive {
                        Button { withAnimation(.snappy) { filter = BallFilter() } } label: {
                            Label("Clear", systemImage: "xmark")
                                .labelStyle(.titleAndIcon)
                        }
                        .buttonStyle(FilterChipStyle(active: false, tint: .secondary))
                    }
                    inningsMenu
                    playerMenu(title: "Batter", icon: "figure.cricket", selection: $filter.batterID, facet: .batter) { $0.strikerID }
                    playerMenu(title: "Bowler", icon: "cricket.ball", selection: $filter.bowlerID, facet: .bowler) { $0.isRetirement ? nil : $0.bowlerID }
                    Button { withAnimation(.snappy) { filter.clipsOnly.toggle() } } label: {
                        Label("Clips", systemImage: "film")
                    }
                    .buttonStyle(FilterChipStyle(active: filter.clipsOnly))
                }
                .padding(.horizontal)
            }
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(BallOutcome.allCases) { outcome in
                        let on = filter.outcomes.contains(outcome)
                        Button {
                            withAnimation(.snappy) {
                                if on { filter.outcomes.remove(outcome) } else { filter.outcomes.insert(outcome) }
                            }
                        } label: {
                            HStack(spacing: 6) {
                                Circle().fill(outcome.color).frame(width: 8, height: 8)
                                Text(outcome.label)
                                Text("\(count(outcome))").foregroundStyle(.secondary).monospacedDigit()
                            }
                        }
                        .buttonStyle(FilterChipStyle(active: on, tint: outcome.color))
                    }
                }
                .padding(.horizontal)
            }
        }
        .padding(.vertical, 8)
        .background(.bar)
        .overlay(alignment: .bottom) { Divider() }
    }

    // MARK: Menus

    private var inningsMenu: some View {
        let innings = match.innings.sorted { $0.order < $1.order }.filter { !$0.deliveries.isEmpty }
        let selected = innings.first { $0.order == filter.inningsOrder }
        return Menu {
            Picker("Innings", selection: $filter.inningsOrder) {
                Text("Both innings").tag(Int?.none)
                ForEach(innings) { inn in
                    Text("\(match.teamName(isTeamA: inn.battingTeamIsA)) batting").tag(Int?.some(inn.order))
                }
            }
        } label: {
            chipLabel(selected.map { match.teamReelName(isTeamA: $0.battingTeamIsA) + " batting" } ?? "Both innings",
                      icon: "person.2", active: selected != nil)
        }
        .onChange(of: filter.inningsOrder) { _, _ in
            // Drop player choices that no longer appear in the chosen innings.
            if let b = filter.batterID, !deliveries.contains(where: { $0.strikerID == b && filter.matches($0, ignoring: .batter) }) {
                filter.batterID = nil
            }
            if let b = filter.bowlerID, !deliveries.contains(where: { $0.bowlerID == b && filter.matches($0, ignoring: .bowler) }) {
                filter.bowlerID = nil
            }
        }
    }

    /// Players in scope (current innings choice) with how many balls match the other facets.
    private func playerMenu(title: String, icon: String, selection: Binding<UUID?>, facet: BallFilter.Facet,
                            id: @escaping (Delivery) -> UUID?) -> some View {
        let inScope = deliveries.filter { d in
            filter.inningsOrder.map { d.innings?.order == $0 } ?? true
        }
        var counts: [UUID: Int] = [:]
        var order: [UUID] = []
        for d in inScope {
            guard let pid = id(d) else { continue }
            if counts[pid] == nil { order.append(pid); counts[pid] = 0 }
            if filter.matches(d, ignoring: facet) { counts[pid, default: 0] += 1 }
        }
        let sorted = order.sorted { (counts[$0] ?? 0, lookup.name($1)) > (counts[$1] ?? 0, lookup.name($0)) }
        return Menu {
            Picker(title, selection: selection) {
                Text("Any \(title.lowercased())").tag(UUID?.none)
                ForEach(sorted, id: \.self) { pid in
                    Text("\(lookup.name(pid))  ·  \(counts[pid] ?? 0)").tag(UUID?.some(pid))
                }
            }
        } label: {
            chipLabel(selection.wrappedValue.map { lookup.reel($0) } ?? title, icon: icon,
                      active: selection.wrappedValue != nil)
        }
        .disabled(sorted.isEmpty)
    }

    /// Chip look for a menu: icon, current value, chevron. Tinted when a value is chosen
    /// (pick "Any …" in the menu, or Clear, to reset).
    private func chipLabel(_ text: String, icon: String, active: Bool) -> some View {
        HStack(spacing: 6) {
            Image(systemName: icon).font(.caption)
            Text(text).lineLimit(1)
            Image(systemName: "chevron.down").font(.caption2.weight(.bold)).opacity(0.6)
        }
        .modifier(FilterChipLook(active: active, tint: .accentColor))
    }

    /// Balls of this outcome matching every other facet (shown on the chip).
    private func count(_ outcome: BallOutcome) -> Int {
        deliveries.filter { outcome.matches($0) && filter.matches($0, ignoring: .outcome) }.count
    }
}

// MARK: - Player figures

/// Top of the filtered list when a batter / bowler is chosen: what they achieved over
/// the innings in scope, plus head-to-head when both are chosen.
struct PlayerFiguresSummary: View {
    let filter: BallFilter
    let deliveries: [Delivery]
    let lookup: PlayerLookup

    var body: some View {
        let balls = filter.inScope(deliveries)
        VStack(alignment: .leading, spacing: 14) {
            if let id = filter.batterID { batter(id, balls: balls) }
            if let id = filter.bowlerID { bowler(id, balls: balls) }
            if let bat = filter.batterID, let bowl = filter.bowlerID {
                headToHead(bat, bowl, balls: balls.filter { $0.strikerID == bat && $0.bowlerID == bowl && !$0.isRetirement })
            }
        }
        .padding(.vertical, 4)
    }

    private func batter(_ id: UUID, balls: [Delivery]) -> some View {
        let b = StatsBuilder.batting(from: balls)[id] ?? BattingLine(playerID: id)
        let dots = balls.filter { $0.strikerID == id && $0.facedByBatsman && $0.runsOffBat == 0 }.count
        return block(icon: "figure.cricket", name: lookup.name(id), role: "Batting",
                     headline: FiguresText.score(b, notOutStar: true),
                     note: b.isOut ? b.dismissal.map { "out · \($0.displayName.lowercased())" } ?? "out" : "not out",
                     stats: [("4s", "\(b.fours)", BallOutcome.four.color),
                             ("6s", "\(b.sixes)", BallOutcome.six.color),
                             ("SR", String(format: "%.1f", b.strikeRate), nil),
                             ("Dots", "\(dots)", nil)])
    }

    private func bowler(_ id: UUID, balls: [Delivery]) -> some View {
        let b = StatsBuilder.bowling(from: balls)[id] ?? BowlingLine(playerID: id)
        let dots = balls.filter { $0.bowlerID == id && $0.isLegalDelivery && !$0.isRetirement && $0.bowlerChargedRuns == 0 }.count
        return block(icon: "cricket.ball", name: lookup.name(id), role: "Bowling",
                     headline: "\(b.wickets)-\(b.runsConceded)",
                     note: "\(b.oversDisplay) overs",
                     stats: [("Econ", String(format: "%.2f", b.economy), nil),
                             ("Dots", "\(dots)", nil),
                             ("Mdns", "\(b.maidens)", nil),
                             ("Wd/Nb", "\(b.wides)/\(b.noBalls)", BallOutcome.extra.color)])
    }

    private func headToHead(_ bat: UUID, _ bowl: UUID, balls: [Delivery]) -> some View {
        let b = StatsBuilder.batting(from: balls)[bat] ?? BattingLine(playerID: bat)
        let outs = balls.filter { $0.isWicket && $0.dismissedPlayerID == bat }.count
        var parts = ["\(b.runs) off \(b.ballsFaced)"]
        if b.fours + b.sixes > 0 { parts.append(FiguresText.boundaries(b)) }
        parts.append(outs > 0 ? "dismissed" : "not dismissed")
        return HStack(spacing: 8) {
            Image(systemName: "arrow.left.arrow.right").font(.caption).foregroundStyle(.secondary)
            Text("\(lookup.reel(bat)) v \(lookup.reel(bowl))").font(.subheadline.weight(.semibold))
            Text(parts.joined(separator: " · ")).font(.subheadline).foregroundStyle(.secondary)
                .monospacedDigit()
        }
        .lineLimit(1).minimumScaleFactor(0.8)
    }

    private func block(icon: String, name: String, role: String, headline: String, note: String,
                       stats: [(String, String, Color?)]) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .firstTextBaseline) {
                Label {
                    VStack(alignment: .leading, spacing: 1) {
                        Text(name).font(.headline)
                        Text(role).font(.caption).foregroundStyle(.secondary)
                    }
                } icon: {
                    Image(systemName: icon).foregroundStyle(Color.accentColor)
                }
                Spacer()
                VStack(alignment: .trailing, spacing: 1) {
                    Text(headline).font(.title2.bold()).monospacedDigit()
                    Text(note).font(.caption).foregroundStyle(.secondary)
                }
            }
            HStack(spacing: 6) {
                ForEach(stats, id: \.0) { label, value, color in
                    VStack(spacing: 1) {
                        Text(value).font(.subheadline.weight(.semibold)).monospacedDigit()
                            .foregroundStyle(color ?? Color.primary)
                        Text(label).font(.caption2).foregroundStyle(.secondary)
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 6)
                    .background(Color.primary.opacity(0.05), in: RoundedRectangle(cornerRadius: 8))
                }
            }
        }
    }
}

// MARK: - Chip styling

private struct FilterChipLook: ViewModifier {
    let active: Bool
    var tint: Color = .accentColor

    func body(content: Content) -> some View {
        content
            .font(.subheadline.weight(.medium))
            .padding(.horizontal, 12).padding(.vertical, 7)
            .foregroundStyle(active ? tint : Color.primary)
            .background(active ? AnyShapeStyle(tint.opacity(0.15)) : AnyShapeStyle(.thinMaterial), in: Capsule())
            .overlay(Capsule().strokeBorder(active ? tint.opacity(0.5) : Color.primary.opacity(0.08)))
            .contentShape(Capsule())
    }
}

struct FilterChipStyle: ButtonStyle {
    let active: Bool
    var tint: Color = .accentColor

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .modifier(FilterChipLook(active: active, tint: tint))
            .scaleEffect(configuration.isPressed ? 0.96 : 1)
            .animation(.easeOut(duration: 0.12), value: configuration.isPressed)
    }
}
