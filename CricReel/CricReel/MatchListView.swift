//
//  MatchListView.swift
//  CricReel
//
//  Home list of matches + per-match hub (score, commentary, scorecard, highlights).
//

import SwiftUI
import SwiftData

struct MatchListView: View {
    @Environment(\.modelContext) private var context
    @Query(sort: \Match.date, order: .reverse) private var matches: [Match]
    @Query(sort: \NetSession.date, order: .reverse) private var netSessions: [NetSession]

    private enum HomeMode: String, CaseIterable { case matches = "Matches", nets = "Nets" }
    @State private var section: HomeMode = .matches
    @State private var showingSetup = false
    @State private var showingNetsSetup = false
    @State private var navPath = NavigationPath()

    var body: some View {
        NavigationStack(path: $navPath) {
            List {
                Picker("Mode", selection: $section) {
                    ForEach(HomeMode.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                }
                .pickerStyle(.segmented)
                .listRowBackground(Color.clear)
                .listRowInsets(EdgeInsets())

                switch section {
                case .matches: matchRows
                case .nets: netsRows
                }
            }
            .navigationTitle(section.rawValue)
            .toolbar {
                ToolbarItem(placement: .principal) {
                    Image("CricReelLogo")
                        .resizable().scaledToFit()
                        .frame(height: 30)
                        .accessibilityLabel("CricReel")
                }
                ToolbarItem(placement: .primaryAction) {
                    Button {
                        if section == .matches { showingSetup = true } else { showingNetsSetup = true }
                    } label: { Image(systemName: "plus") }
                }
            }
            .navigationDestination(for: Match.self) { match in
                MatchHomeView(match: match)
            }
            .navigationDestination(for: NetSession.self) { session in
                NetSessionView(session: session)
            }
            .navigationDestination(for: NetsCaptureRoute.self) { route in
                NetsCaptureView(session: route.session)
            }
            .sheet(isPresented: $showingSetup) {
                MatchSetupView { created in
                    navPath.append(created)
                }
            }
            .sheet(isPresented: $showingNetsSetup) {
                NetSessionSetupView { created in
                    // Open the session, then go straight into capture.
                    navPath.append(created)
                    navPath.append(NetsCaptureRoute(session: created))
                }
            }
        }
    }

    @ViewBuilder
    private var matchRows: some View {
        if matches.isEmpty {
            ContentUnavailableView {
                VStack(spacing: 12) {
                    Image("CricReelLogo")
                        .resizable().scaledToFit()
                        .frame(height: 120)
                        .clipShape(RoundedRectangle(cornerRadius: 20))
                    Text("No Matches").font(.title3.bold())
                }
            } description: {
                Text("Create a match to start scoring and capturing highlights.")
            } actions: {
                Button { showingSetup = true } label: {
                    Label("New Match", systemImage: "plus")
                }
                .buttonStyle(.borderedProminent)
            }
        }
        ForEach(matches) { match in
            NavigationLink(value: match) {
                MatchRow(match: match)
            }
        }
        .onDelete { offsets in
            for i in offsets {
                CloudSync.shared.matchDeleted(matches[i])   // its Drive folder goes to the trash
                context.delete(matches[i])
            }
        }
    }

    @ViewBuilder
    private var netsRows: some View {
        if netSessions.isEmpty {
            ContentUnavailableView {
                Label("No Nets Sessions", systemImage: "figure.cricket")
            } description: {
                Text("Record every delivery at nets, tagged by batter (and bowler if you like), then review them in slow motion.")
            } actions: {
                Button { showingNetsSetup = true } label: {
                    Label("New Nets Session", systemImage: "plus")
                }
                .buttonStyle(.borderedProminent)
            }
        }
        ForEach(netSessions) { session in
            NavigationLink(value: session) {
                NetSessionRow(session: session, title: session.title(among: netSessions))
            }
        }
        .onDelete { offsets in
            for i in offsets {
                netSessions[i].deleteClipFiles()   // phone and cloud
                context.delete(netSessions[i])
            }
        }
    }
}

private struct MatchRow: View {
    let match: Match
    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("\(match.teamAName) vs \(match.teamBName)").font(.headline)
            HStack(spacing: 8) {
                statusBadge
                Text(match.date, style: .date).font(.caption).foregroundStyle(.secondary)
                if !match.venue.isEmpty {
                    Text("• \(match.venue)").font(.caption).foregroundStyle(.secondary)
                }
            }
        }
    }

    private var statusBadge: some View {
        Text(match.status.rawValue.capitalized)
            .font(.caption2).bold()
            .padding(.horizontal, 6).padding(.vertical, 2)
            .background(color.opacity(0.2))
            .foregroundStyle(color)
            .clipShape(Capsule())
    }
    private var color: Color {
        switch match.status {
        case .setup: return .orange
        case .live: return .green
        case .completed: return .gray
        }
    }
}

struct MatchHomeView: View {
    @Bindable var match: Match
    @Query(sort: \Player.name) private var players: [Player]
    @State private var showingRematch = false
    @State private var rematch: Match?

    private var lookup: PlayerLookup { PlayerLookup(players) }

    var body: some View {
        List {
            Section { summaryCard }

            Section {
                if match.status != .completed {
                    NavigationLink {
                        ScoringView(match: match)
                    } label: {
                        Label("Score Live", systemImage: "dot.radiowaves.left.and.right")
                    }
                }
                NavigationLink {
                    CommentaryView(match: match)
                } label: {
                    Label("Ball-by-Ball", systemImage: "text.line.first.and.arrowtriangle.forward")
                }
                NavigationLink {
                    ScorecardView(match: match)
                } label: {
                    Label("Scorecard", systemImage: "tablecells")
                }
                NavigationLink {
                    HighlightsView(match: match)
                } label: {
                    Label("Highlights", systemImage: "film.stack")
                }
            }

            Section {
                Button { showingRematch = true } label: {
                    Label("Rematch", systemImage: "arrow.triangle.2.circlepath")
                }
            } footer: {
                Text("Same teams, playing XIs and format — just do the toss.")
            }

            if match.status != .completed {
                Section {
                    Button(role: .destructive) {
                        match.status = .completed
                    } label: {
                        Label("Mark Match Completed", systemImage: "flag.checkered")
                    }
                }
            }
        }
        .navigationTitle("\(match.teamAName) vs \(match.teamBName)")
        .navigationBarTitleDisplayMode(.inline)
        .sheet(isPresented: $showingRematch) {
            MatchSetupView(rematch: match) { rematch = $0 }
        }
        .navigationDestination(item: $rematch) { MatchHomeView(match: $0) }
    }

    // MARK: - Summary card

    @ViewBuilder private var summaryCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text(formatLine).font(.caption).foregroundStyle(.secondary)
                Spacer()
                Text(match.date, style: .date).font(.caption).foregroundStyle(.secondary)
            }
            if !match.venue.isEmpty {
                Text(match.venue).font(.caption).foregroundStyle(.secondary)
            }
            teamScoreRow(isTeamA: true)
            teamScoreRow(isTeamA: false)
            Divider()
            Text(statusLine).font(.subheadline).fontWeight(.semibold)
            if let info = infoLine {
                Text(info).font(.caption).foregroundStyle(.secondary).monospacedDigit()
            }
            if let cur = liveInnings { atCreaseView(cur) }
        }
        .padding(.vertical, 4)
    }

    private var formatLine: String {
        "\(match.oversPerInnings) overs · \(match.playersPerSide)-a-side"
    }

    private func teamScoreRow(isTeamA: Bool) -> some View {
        let s = MatchScoring.teamScore(isTeamA: isTeamA, in: match)
        let batting = currentInnings?.battingTeamIsA == isTeamA && match.status != .completed
        return HStack {
            HStack(spacing: 6) {
                Circle().fill(batting ? Color.green : Color.clear).frame(width: 7, height: 7)
                Text(match.teamName(isTeamA: isTeamA)).font(.headline)
            }
            Spacer()
            if s.batted {
                Text("\(s.runs)/\(s.wickets)").font(.headline).monospacedDigit()
                Text("(\(s.overs))").font(.caption).foregroundStyle(.secondary).monospacedDigit()
            } else {
                Text("yet to bat").font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    private func atCreaseView(_ innings: Innings) -> some View {
        let s = MatchScoring.state(for: innings, in: match)
        let batting = StatsBuilder.batting(from: innings.orderedDeliveries)
        let bowling = StatsBuilder.bowling(from: innings.orderedDeliveries)
        let bowlerID = innings.orderedDeliveries.last?.bowlerID
        return VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 14) {
                if let st = s.strikerID {
                    Text("\(lookup.name(st))* \(batText(batting[st]))").fontWeight(.medium)
                }
                if let ns = s.nonStrikerID {
                    Text("\(lookup.name(ns)) \(batText(batting[ns]))").foregroundStyle(.secondary)
                }
            }
            if let b = bowlerID {
                Text("Bowler: \(lookup.name(b)) \(bowlText(bowling[b]))").foregroundStyle(.secondary)
            }
        }
        .font(.caption).monospacedDigit()
    }

    private func batText(_ l: BattingLine?) -> String { "\(l?.runs ?? 0)(\(l?.ballsFaced ?? 0))" }
    private func bowlText(_ l: BowlingLine?) -> String {
        "\(l?.wickets ?? 0)-\(l?.runsConceded ?? 0) (\(l?.oversDisplay ?? "0.0"))"
    }

    // MARK: - Derived

    private var currentInnings: Innings? {
        let sorted = match.innings.sorted { $0.order < $1.order }
        return sorted.first(where: { !$0.isComplete }) ?? sorted.last
    }

    private var liveInnings: Innings? {
        guard match.status != .completed, let cur = currentInnings, !cur.deliveries.isEmpty else { return nil }
        return cur
    }

    private var statusLine: String {
        if let r = matchResult { return r }
        guard let cur = currentInnings else { return "—" }
        let name = match.teamName(isTeamA: cur.battingTeamIsA)
        if cur.deliveries.isEmpty {
            if cur.order == 1 {
                let winner = match.teamName(isTeamA: match.tossWinnerIsA)
                return "\(winner) won the toss, chose to \(match.tossDecision == .bat ? "bat" : "bowl")"
            }
            return "Innings break — \(name) to bat"
        }
        return cur.order == 2 ? "\(name) chasing" : "\(name) batting"
    }

    private var infoLine: String? {
        guard let cur = liveInnings else { return nil }
        let s = MatchScoring.state(for: cur, in: match)
        var parts = ["CRR \(fmt(MatchScoring.currentRunRate(s)))"]
        if cur.order == 2, let target = MatchScoring.target(for: cur, in: match) {
            let need = max(0, target - s.totalRuns)
            let ballsLeft = match.oversPerInnings * match.ballsPerOver
                - (s.oversCompleted * match.ballsPerOver + s.ballsThisOver)
            if ballsLeft > 0 {
                parts.append("Need \(need) off \(ballsLeft)")
                if let rrr = MatchScoring.requiredRunRate(s, match: match, target: target) {
                    parts.append("RRR \(fmt(rrr))")
                }
            }
        }
        return parts.joined(separator: " · ")
    }

    private func fmt(_ v: Double) -> String { String(format: "%.2f", v) }

    /// Human-readable result once both innings exist and the match is decided.
    private var matchResult: String? {
        MatchScoring.result(for: match)
    }
}
