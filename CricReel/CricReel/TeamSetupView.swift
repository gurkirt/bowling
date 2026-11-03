//
//  TeamSetupView.swift
//  CricReel
//
//  Create/edit teams and pick their squad from the player pool.
//

import SwiftUI
import SwiftData

struct TeamListView: View {
    @Environment(\.modelContext) private var context
    @Query(sort: \Team.name) private var teams: [Team]

    @State private var showingNew = false

    var body: some View {
        NavigationStack {
            List {
                if teams.isEmpty {
                    ContentUnavailableView {
                        Label("No Teams Yet", systemImage: "person.3.sequence")
                    } description: {
                        Text("Create teams manually, or load the sample league to try things out.")
                    } actions: {
                        Button { seedSampleTeams() } label: {
                            Label("Add Sample Teams", systemImage: "square.stack.3d.up.fill")
                        }
                        .buttonStyle(.borderedProminent)
                        Button { showingNew = true } label: { Text("New Team") }
                    }
                }
                ForEach(teams) { team in
                    NavigationLink {
                        TeamEditView(team: team)
                    } label: {
                        VStack(alignment: .leading) {
                            Text(team.name).font(.headline)
                            Text("\(team.players.count) players · reel \(team.effectiveReelName)")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    }
                }
                .onDelete { offsets in
                    for i in offsets { context.delete(teams[i]) }
                }
            }
            .navigationTitle("Teams")
            .toolbar {
                ToolbarItem(placement: .primaryAction) {
                    Menu {
                        Button { showingNew = true } label: { Label("New Team", systemImage: "plus") }
                        Button { seedSampleTeams() } label: {
                            Label("Add Sample Teams", systemImage: "square.stack.3d.up.fill")
                        }
                    } label: { Image(systemName: "plus") }
                }
            }
            .sheet(isPresented: $showingNew) { NewTeamSheet() }
        }
    }

    // MARK: - Sample data

    /// (team name, reel name, ordered squad of full player names).
    private static let sampleTeams: [(name: String, reel: String, players: [String])] = [
        ("Kerala Warriors", "KW", [
            "Joys Rajan", "Deepu Stephen", "Jackson Kallickal", "Rajesh Pattupara",
            "Shanod Jacob", "Shijo Joseph", "Ajay Babu", "Jeethu Kalarickal",
            "Lynn Joe Abraham", "Ajay Babu"]),
        ("Zurich Mavericks Adliswil", "ZMA", [
            "Anil Kumar", "Brighton Thomas", "Suhash Venkatesh", "Aliullah",
            "Maqbool S", "Irfan Basha", "Vijay Gulati", "Karan K",
            "Vinit Pagaria", "Gurkirt Singh"]),
        ("Zurich Master Blasters", "ZMB", [
            "Rohit Ranjan", "Sreekanth", "Vineesh Vasudevan", "Amit Koul",
            "Mukesh Kukkerabettu", "Nitin Paricharak", "Vijesh", "Vishal Prakash",
            "Kasigopi", "Shivank Sharma"]),
        ("Glatt Gladiators", "GG", [
            "Ashish Pasrija", "Akhil Paul", "Deepak Moghadas Sathyaprakash", "Samsoor Safi",
            "Sunil S", "Abdulqahar Popalzai", "Malyar Stanikzai", "Feeda Khan",
            "Sandeep Chourasia", "Rahul Singh"])
    ]

    /// Insert the sample league. Skips any team whose name already exists so the
    /// button is safe to tap more than once.
    private func seedSampleTeams() {
        for t in Self.sampleTeams where !teams.contains(where: { $0.name == t.name }) {
            let team = Team(name: t.name, reelName: t.reel)
            context.insert(team)
            for rawName in t.players {
                let name = rawName.trimmingCharacters(in: .whitespaces)
                let player = Player(name: name, reelName: ReelNames.player(from: name))
                context.insert(player)
                team.players.append(player)
            }
        }
    }
}

struct NewTeamSheet: View {
    @Environment(\.modelContext) private var context
    @Environment(\.dismiss) private var dismiss
    @Query(sort: \Player.name) private var pool: [Player]
    @State private var name = ""
    @State private var reel = ""
    @State private var reelEdited = false
    @State private var squadText = ""
    @State private var column = 0
    /// Name/reel last filled in from a pasted header (so switching column can refresh them).
    @State private var headerFill: (name: String, reel: String)?

    private var parsed: SquadParser.Result { SquadPasteEditor.parse(squadText, column: column) }

    var body: some View {
        NavigationStack {
            Form {
                Section("Team") {
                    TextField("Team name", text: $name)
                        .autocorrectionDisabled()
                        .onChange(of: name) { _, v in if !reelEdited { reel = ReelNames.team(from: v) } }
                    TextField("Reel name (≤6, shown on scoreboard)", text: Binding(
                        get: { reel },
                        set: { reel = String($0.prefix(6)); reelEdited = true }))
                }
                SquadPasteEditor(text: $squadText, column: $column, pool: pool)
            }
            .navigationTitle("New Team")
            .navigationBarTitleDisplayMode(.inline)
            .onChange(of: squadText) { _, _ in adoptHeader() }
            .onChange(of: column) { _, _ in adoptHeader() }
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Create") { create() }
                        .disabled(name.trimmingCharacters(in: .whitespaces).isEmpty)
                }
            }
        }
    }

    /// A pasted header like "Kerala Warriors (KW)" fills an empty team name (and refreshes
    /// it when you switch column, unless you've typed your own).
    private func adoptHeader() {
        let untouched = name.trimmingCharacters(in: .whitespaces).isEmpty || name == headerFill?.name
        guard untouched, let team = parsed.teamName else { return }
        let r = String((parsed.teamReel ?? ReelNames.team(from: team)).prefix(6))
        name = team
        reel = r
        reelEdited = true
        headerFill = (team, r)
    }

    private func create() {
        let n = name.trimmingCharacters(in: .whitespaces)
        guard !n.isEmpty else { return }
        let team = Team(name: n, reelName: reel.trimmingCharacters(in: .whitespaces))
        context.insert(team)
        var pool = self.pool
        for playerName in parsed.names {
            let p = Player.findOrCreate(named: playerName, in: pool, context: context)
            if !pool.contains(where: { $0.id == p.id }) { pool.append(p) }
            if !team.players.contains(where: { $0.id == p.id }) { team.players.append(p) }
        }
        dismiss()
    }
}

/// Paste box for a squad list with a live preview of the names it will add. Detects two
/// teams pasted side by side (";"-separated) and lets you pick a column.
struct SquadPasteEditor: View {
    @Binding var text: String
    @Binding var column: Int
    let pool: [Player]

    static func parse(_ text: String, column: Int) -> SquadParser.Result {
        SquadParser.parse(text, column: SquadParser.columnCount(in: text) == 2 ? column : nil)
    }

    var body: some View {
        let twoColumns = SquadParser.columnCount(in: text) == 2
        let result = Self.parse(text, column: column)
        Section {
            TextEditor(text: $text)
                .autocorrectionDisabled()
                .frame(minHeight: 110)
                .font(.callout)
                .overlay(alignment: .topLeading) {
                    if text.isEmpty {
                        Text("Paste names — one per line or comma separated, e.g. from WhatsApp")
                            .font(.callout).foregroundStyle(.tertiary)
                            .padding(.top, 8).padding(.leading, 5)
                            .allowsHitTesting(false)
                    }
                }
            if twoColumns {
                Picker("Column", selection: $column) {
                    Text("Left team").tag(0)
                    Text("Right team").tag(1)
                }
                .pickerStyle(.segmented)
            }
            if !result.names.isEmpty {
                ForEach(result.names, id: \.self) { n in
                    HStack {
                        Text(n)
                        Spacer()
                        Text(existing(n) ? "in pool" : "new · \(ReelNames.player(from: n))")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
            }
        } header: {
            Text(result.names.isEmpty ? "Players (optional)" : "Players to add (\(result.names.count))")
        } footer: {
            Text("Players already in the pool with the same name are reused. Reel names default to the first name and can be edited in Players.")
        }
    }

    private func existing(_ name: String) -> Bool {
        pool.contains { $0.name.caseInsensitiveCompare(name) == .orderedSame }
    }
}

/// Paste a squad list into an existing team.
struct PasteSquadSheet: View {
    @Bindable var team: Team
    @Environment(\.modelContext) private var context
    @Environment(\.dismiss) private var dismiss
    @Query(sort: \Player.name) private var pool: [Player]
    @State private var text = ""
    @State private var column = 0

    var body: some View {
        NavigationStack {
            Form {
                SquadPasteEditor(text: $text, column: $column, pool: pool)
            }
            .navigationTitle("Paste Squad")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Add") { add() }
                        .disabled(SquadPasteEditor.parse(text, column: column).names.isEmpty)
                }
            }
        }
    }

    private func add() {
        var pool = self.pool
        for name in SquadPasteEditor.parse(text, column: column).names {
            let p = Player.findOrCreate(named: name, in: pool, context: context)
            if !pool.contains(where: { $0.id == p.id }) { pool.append(p) }
            if !team.players.contains(where: { $0.id == p.id }) { team.players.append(p) }
        }
        dismiss()
    }
}

struct TeamEditView: View {
    @Bindable var team: Team
    @Environment(\.modelContext) private var context
    @Query(sort: \Player.name) private var allPlayers: [Player]
    @State private var newPlayerName = ""
    @State private var showingPaste = false

    var body: some View {
        Form {
            Section("Name") {
                TextField("Team name", text: $team.name)
                TextField("Reel name (≤6)", text: $team.reelName)
                    .onChange(of: team.reelName) { _, v in if v.count > 6 { team.reelName = String(v.prefix(6)) } }
            }
            Section {
                HStack {
                    TextField("New player name", text: $newPlayerName)
                        .autocorrectionDisabled()
                        .textInputAutocapitalization(.words)
                        .submitLabel(.done)
                        .onSubmit(addNewPlayer)
                    Button("Add", action: addNewPlayer)
                        .disabled(newPlayerName.trimmingCharacters(in: .whitespaces).isEmpty)
                }
                Button { showingPaste = true } label: {
                    Label("Paste squad list", systemImage: "doc.on.clipboard")
                }
            } header: {
                Text("Add players")
            }
            Section("Squad (\(team.players.count))") {
                if team.players.isEmpty {
                    Text("No players yet.").foregroundStyle(.secondary)
                }
                ForEach(team.players.sorted { $0.name < $1.name }) { player in
                    memberRow(player, isMember: true)
                }
            }
            let others = allPlayers.filter { !isMember($0) }
            if !others.isEmpty {
                Section("Other players") {
                    ForEach(others) { player in memberRow(player, isMember: false) }
                }
            }
        }
        .navigationTitle(team.name.isEmpty ? "Team" : team.name)
        .navigationBarTitleDisplayMode(.inline)
        .sheet(isPresented: $showingPaste) { PasteSquadSheet(team: team) }
    }

    private func memberRow(_ player: Player, isMember: Bool) -> some View {
        Button {
            toggle(player)
        } label: {
            HStack {
                Text(player.name).foregroundStyle(Color.primary)
                Spacer()
                Image(systemName: isMember ? "checkmark.circle.fill" : "circle")
                    .foregroundStyle(isMember ? Color.blue : .secondary)
            }
        }
    }

    private func addNewPlayer() {
        let name = newPlayerName.trimmingCharacters(in: .whitespaces)
        guard !name.isEmpty else { return }
        let p = Player.findOrCreate(named: name, in: allPlayers, context: context)
        if !isMember(p) { team.players.append(p) }
        newPlayerName = ""
    }

    private func isMember(_ player: Player) -> Bool {
        team.players.contains { $0.id == player.id }
    }

    private func toggle(_ player: Player) {
        if let idx = team.players.firstIndex(where: { $0.id == player.id }) {
            team.players.remove(at: idx)
        } else {
            team.players.append(player)
        }
    }
}
