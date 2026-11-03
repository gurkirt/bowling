//
//  MatchSetupView.swift
//  CricReel
//
//  Match creation: teams, format (overs, players-per-side, extras), playing XI with
//  squad validation, and toss.
//

import SwiftUI
import SwiftData

struct MatchSetupView: View {
    @Environment(\.modelContext) private var context
    @Environment(\.dismiss) private var dismiss
    @Query(sort: \Team.name) private var teams: [Team]

    var onCreated: (Match) -> Void
    private let isRematch: Bool

    @State private var teamA: Team?
    @State private var teamB: Team?
    @State private var venue = ""
    @State private var overs: Int
    @State private var playersPerSide: Int
    @State private var runsPerWide: Int
    @State private var runsPerNoBall: Int
    @State private var maxOversPerBowler: Int
    @State private var minBowlers: Int
    @State private var lastManStands: Bool
    @State private var lineupA: [Player] = []
    @State private var lineupB: [Player] = []
    @State private var tossWinnerIsA = true
    @State private var tossDecision: TossDecision = .bat

    /// New match with the last-used format; or, with `rematch`, a copy of that match's
    /// teams, playing XIs, venue and format (toss is decided again).
    init(rematch: Match? = nil, onCreated: @escaping (Match) -> Void) {
        self.onCreated = onCreated
        self.isRematch = rematch != nil
        let f = rematch.map(MatchFormat.init(match:)) ?? MatchFormat.lastUsed
        _overs = State(initialValue: f.overs)
        _playersPerSide = State(initialValue: f.playersPerSide)
        _runsPerWide = State(initialValue: f.runsPerWide)
        _runsPerNoBall = State(initialValue: f.runsPerNoBall)
        _maxOversPerBowler = State(initialValue: f.maxOversPerBowler)
        _minBowlers = State(initialValue: f.minBowlers)
        _lastManStands = State(initialValue: f.lastManStands)
        if let m = rematch {
            _teamA = State(initialValue: m.teamA)
            _teamB = State(initialValue: m.teamB)
            _venue = State(initialValue: m.venue)
            func lineup(_ ids: [UUID], _ team: Team?) -> [Player] {
                let squad = team?.players ?? []
                return ids.compactMap { id in squad.first { $0.id == id } }
            }
            _lineupA = State(initialValue: lineup(m.teamALineupIDs, m.teamA))
            _lineupB = State(initialValue: lineup(m.teamBLineupIDs, m.teamB))
        }
    }

    @FocusState private var venueFocused: Bool

    var body: some View {
        NavigationStack {
            Form {
                Section("Teams") {
                    Picker("Team A", selection: $teamA) {
                        Text("Select").tag(Team?.none)
                        ForEach(teams) { Text($0.name).tag(Team?.some($0)) }
                    }
                    Picker("Team B", selection: $teamB) {
                        Text("Select").tag(Team?.none)
                        ForEach(teams) { Text($0.name).tag(Team?.some($0)) }
                    }
                    if let a = teamA, let b = teamB, a.id == b.id {
                        Text("Team A and Team B must be different.")
                            .font(.caption).foregroundStyle(.red)
                    }
                    TextField("Venue (optional)", text: $venue)
                        .focused($venueFocused)
                        .submitLabel(.done)
                        .onSubmit { venueFocused = false }
                }

                Section("Format") {
                    Picker("Overs per innings", selection: $overs) {
                        ForEach(1...50, id: \.self) { Text("\($0)").tag($0) }
                    }
                    .pickerStyle(.menu)
                    .onChange(of: overs) { _, new in
                        if maxOversPerBowler > new { maxOversPerBowler = 0 }
                    }
                    Picker("Players per side", selection: $playersPerSide) {
                        ForEach(2...11, id: \.self) { Text("\($0)").tag($0) }
                    }
                    .pickerStyle(.menu)
                    .onChange(of: playersPerSide) { _, new in
                        if lineupA.count > new { lineupA = Array(lineupA.prefix(new)) }
                        if lineupB.count > new { lineupB = Array(lineupB.prefix(new)) }
                        if minBowlers > new { minBowlers = new }
                    }
                    Picker("Runs per wide", selection: $runsPerWide) {
                        ForEach(1...5, id: \.self) { Text("\($0)").tag($0) }
                    }
                    .pickerStyle(.menu)
                    Picker("Runs per no-ball", selection: $runsPerNoBall) {
                        ForEach(1...5, id: \.self) { Text("\($0)").tag($0) }
                    }
                    .pickerStyle(.menu)
                    Picker("Max overs per bowler", selection: $maxOversPerBowler) {
                        Text("No limit").tag(0)
                        ForEach(1...overs, id: \.self) { Text("\($0)").tag($0) }
                    }
                    .pickerStyle(.menu)
                    Picker("Min bowlers", selection: $minBowlers) {
                        ForEach(2...playersPerSide, id: \.self) { Text("\($0)").tag($0) }
                    }
                    .pickerStyle(.menu)
                    Toggle("Last man stands", isOn: $lastManStands)
                }

                if let a = teamA { lineupSection(team: a, lineup: $lineupA) }
                if let b = teamB { lineupSection(team: b, lineup: $lineupB) }

                Section("Toss") {
                    VStack(alignment: .leading, spacing: 6) {
                        Text("Won by").font(.subheadline).foregroundStyle(.secondary)
                        Picker("Won by", selection: $tossWinnerIsA) {
                            Text(teamA?.name ?? "Team A").tag(true)
                            Text(teamB?.name ?? "Team B").tag(false)
                        }
                        .pickerStyle(.segmented)
                    }
                    VStack(alignment: .leading, spacing: 6) {
                        Text("Elected to").font(.subheadline).foregroundStyle(.secondary)
                        Picker("Elected to", selection: $tossDecision) {
                            Text("Bat").tag(TossDecision.bat)
                            Text("Bowl").tag(TossDecision.bowl)
                        }
                        .pickerStyle(.segmented)
                    }
                }
            }
            .scrollDismissesKeyboard(.interactively)
            .navigationTitle(isRematch ? "Rematch" : "New Match")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) { Button("Create") { create() }.disabled(!canCreate) }
                ToolbarItemGroup(placement: .keyboard) {
                    Spacer()
                    Button("Done") { venueFocused = false }
                }
            }
        }
    }

    @ViewBuilder
    private func lineupSection(team: Team, lineup: Binding<[Player]>) -> some View {
        Section("\(team.name) — Playing XI (\(lineup.wrappedValue.count)/\(playersPerSide))") {
            if team.players.count < playersPerSide {
                VStack(alignment: .leading, spacing: 6) {
                    Label("Squad has \(team.players.count) players, need \(playersPerSide).",
                          systemImage: "exclamationmark.triangle")
                        .font(.caption).foregroundStyle(.orange)
                    NavigationLink {
                        TeamEditView(team: team)
                    } label: {
                        Label("Add players to \(team.name)", systemImage: "person.badge.plus")
                    }
                }
            }
            NavigationLink {
                LineupPicker(team: team, required: playersPerSide, lineup: lineup)
            } label: {
                HStack {
                    Text("Select players")
                    Spacer()
                    Text(lineup.wrappedValue.count == playersPerSide ? "Ready" : "\(lineup.wrappedValue.count)/\(playersPerSide)")
                        .foregroundStyle(lineup.wrappedValue.count == playersPerSide ? .green : .secondary)
                }
            }
        }
    }

    private var canCreate: Bool {
        guard let a = teamA, let b = teamB, a.id != b.id else { return false }
        return lineupA.count == playersPerSide && lineupB.count == playersPerSide
    }

    private func create() {
        guard let a = teamA, let b = teamB else { return }
        let match = Match(
            venue: venue,
            status: .live,
            oversPerInnings: overs,
            playersPerSide: playersPerSide,
            runsPerWide: runsPerWide,
            runsPerNoBall: runsPerNoBall,
            maxOversPerBowler: maxOversPerBowler,
            minBowlers: minBowlers,
            lastManStands: lastManStands,
            teamA: a, teamB: b,
            teamAName: a.name, teamBName: b.name,
            teamAReelName: a.effectiveReelName, teamBReelName: b.effectiveReelName,
            teamALineupIDs: lineupA.map(\.id),
            teamBLineupIDs: lineupB.map(\.id),
            tossWinnerIsA: tossWinnerIsA,
            tossDecision: tossDecision)
        MatchFormat(match: match).saveAsLastUsed()
        let first = Innings(order: 1, battingTeamIsA: match.battingFirstIsA)
        context.insert(match)
        first.match = match
        // Save before navigating: a new object's identity changes from temporary to
        // permanent on its first save, and if that happens after it's on the navigation
        // stack the screen is rebuilt (scoring restarts, calibration opens again).
        try? context.save()
        onCreated(match)
        dismiss()
    }
}

/// Select and order a team's playing XI (selection order = batting order).
struct LineupPicker: View {
    @Bindable var team: Team
    let required: Int
    @Binding var lineup: [Player]

    @Environment(\.modelContext) private var context
    @Query(sort: \Player.name) private var pool: [Player]
    @State private var newName = ""

    var body: some View {
        List {
            Section("Batting order (\(lineup.count)/\(required))") {
                if lineup.isEmpty {
                    Text("Tap players below to add them.").foregroundStyle(.secondary)
                }
                ForEach(Array(lineup.enumerated()), id: \.element.id) { index, player in
                    HStack {
                        Text("\(index + 1).").foregroundStyle(.secondary).monospacedDigit()
                        Text(player.name)
                    }
                }
                .onMove { lineup.move(fromOffsets: $0, toOffset: $1) }
                .onDelete { lineup.remove(atOffsets: $0) }
            }
            Section("Available") {
                HStack {
                    TextField("New player", text: $newName)
                        .autocorrectionDisabled()
                        .textInputAutocapitalization(.words)
                        .submitLabel(.done)
                        .onSubmit(addNewPlayer)
                    Button("Add", action: addNewPlayer)
                        .disabled(newName.trimmingCharacters(in: .whitespaces).isEmpty)
                }
                ForEach(available) { player in
                    Button {
                        if lineup.count < required { lineup.append(player) }
                    } label: {
                        HStack {
                            Text(player.name).foregroundStyle(lineup.count < required ? .primary : .secondary)
                            Spacer()
                            Image(systemName: "plus.circle").foregroundStyle(.blue)
                        }
                    }
                    .disabled(lineup.count >= required)
                }
            }
        }
        .environment(\.editMode, .constant(.active))
        .navigationTitle("\(team.name) XI")
        .navigationBarTitleDisplayMode(.inline)
    }

    /// Add a player to the squad (reusing a pool player of the same name) and, if there's
    /// room, straight into the batting order.
    private func addNewPlayer() {
        let name = newName.trimmingCharacters(in: .whitespaces)
        guard !name.isEmpty else { return }
        let p = Player.findOrCreate(named: name, in: pool, context: context)
        if !team.players.contains(where: { $0.id == p.id }) { team.players.append(p) }
        if lineup.count < required, !lineup.contains(where: { $0.id == p.id }) { lineup.append(p) }
        newName = ""
    }

    private var available: [Player] {
        team.players
            .filter { p in !lineup.contains { $0.id == p.id } }
            .sorted { $0.name < $1.name }
    }
}

/// Match format settings, remembered between matches (and copied for a rematch).
struct MatchFormat {
    var overs = 6
    var playersPerSide = 11
    var runsPerWide = 1
    var runsPerNoBall = 1
    var maxOversPerBowler = 0
    var minBowlers = 2
    var lastManStands = false

    init() {}

    init(match m: Match) {
        overs = m.oversPerInnings
        playersPerSide = m.playersPerSide
        runsPerWide = m.runsPerWide
        runsPerNoBall = m.runsPerNoBall
        maxOversPerBowler = m.maxOversPerBowler
        minBowlers = m.minBowlers
        lastManStands = m.lastManStands
    }

    private static let key = "lastMatchFormat"

    static var lastUsed: MatchFormat {
        var f = MatchFormat()
        guard let d = UserDefaults.standard.dictionary(forKey: key) else { return f }
        f.overs = d["overs"] as? Int ?? f.overs
        f.playersPerSide = d["players"] as? Int ?? f.playersPerSide
        f.runsPerWide = d["wide"] as? Int ?? f.runsPerWide
        f.runsPerNoBall = d["noBall"] as? Int ?? f.runsPerNoBall
        f.maxOversPerBowler = d["maxOvers"] as? Int ?? f.maxOversPerBowler
        f.minBowlers = d["minBowlers"] as? Int ?? f.minBowlers
        f.lastManStands = d["lms"] as? Bool ?? f.lastManStands
        return f
    }

    func saveAsLastUsed() {
        UserDefaults.standard.set([
            "overs": overs, "players": playersPerSide, "wide": runsPerWide, "noBall": runsPerNoBall,
            "maxOvers": maxOversPerBowler, "minBowlers": minBowlers, "lms": lastManStands,
        ], forKey: Self.key)
    }
}
