//
//  PlayerPoolView.swift
//  CricReel
//
//  Manage the local pool of players (no accounts in the local-only phase).
//

import SwiftUI
import SwiftData

struct PlayerPoolView: View {
    @Environment(\.modelContext) private var context
    @Query(sort: \Player.name) private var players: [Player]
    @Query(sort: \Team.name) private var teams: [Team]

    @State private var showingAdd = false
    @State private var newTeamIDs: Set<UUID> = []
    @State private var newName = ""
    @State private var newReel = ""
    @State private var newBatting = ""
    @State private var newBowling = ""
    @State private var reelEdited = false

    var body: some View {
        NavigationStack {
            List {
                if players.isEmpty {
                    ContentUnavailableView("No Players Yet",
                                           systemImage: "person.3",
                                           description: Text("Add players to build teams and matches."))
                }
                ForEach(players) { player in
                    NavigationLink {
                        PlayerEditView(player: player)
                    } label: {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(player.name).font(.headline)
                            let squads = teams.filter { $0.players.contains { $0.id == player.id } }
                                .map(\.effectiveReelName)
                            let sub = ([player.battingStyle, player.bowlingStyle].compactMap { $0 } + squads)
                                .filter { !$0.isEmpty }.joined(separator: " • ")
                            if !sub.isEmpty {
                                Text(sub).font(.caption).foregroundStyle(.secondary)
                            }
                        }
                    }
                }
                .onDelete(perform: delete)
            }
            .navigationTitle("Players")
            .toolbar {
                ToolbarItem(placement: .primaryAction) {
                    Button { showingAdd = true } label: { Image(systemName: "plus") }
                }
            }
            .sheet(isPresented: $showingAdd) {
                addSheet
            }
        }
    }

    private var addSheet: some View {
        NavigationStack {
            Form {
                Section("Player") {
                    TextField("Name", text: $newName)
                        .autocorrectionDisabled()
                        .textInputAutocapitalization(.words)
                        .onChange(of: newName) { _, v in if !reelEdited { newReel = ReelNames.player(from: v) } }
                    TextField("Reel name (≤12, shown on scoreboard)", text: Binding(
                        get: { newReel },
                        set: { newReel = String($0.prefix(12)); reelEdited = true }))
                    TextField("Batting style (optional)", text: $newBatting)
                    TextField("Bowling style (optional)", text: $newBowling)
                }
                if !teams.isEmpty {
                    Section("Squads") {
                        ForEach(teams) { team in
                            Toggle(team.name, isOn: Binding(
                                get: { newTeamIDs.contains(team.id) },
                                set: { if $0 { newTeamIDs.insert(team.id) } else { newTeamIDs.remove(team.id) } }))
                        }
                    }
                }
            }
            .navigationTitle("Add Player")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { resetAndClose() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Save") { save() }
                        .disabled(newName.trimmingCharacters(in: .whitespaces).isEmpty)
                }
            }
        }
    }

    private func save() {
        let trimmed = newName.trimmingCharacters(in: .whitespaces)
        let player = Player(
            name: trimmed,
            reelName: newReel.trimmingCharacters(in: .whitespaces),
            battingStyle: newBatting.isEmpty ? nil : newBatting,
            bowlingStyle: newBowling.isEmpty ? nil : newBowling)
        context.insert(player)
        for team in teams where newTeamIDs.contains(team.id) { team.players.append(player) }
        resetAndClose()
    }

    private func resetAndClose() {
        newName = ""; newReel = ""; newBatting = ""; newBowling = ""; reelEdited = false
        newTeamIDs = []
        showingAdd = false
    }

    private func delete(_ offsets: IndexSet) {
        for index in offsets { context.delete(players[index]) }
    }
}

/// Edit a player and choose which team squads they're in.
struct PlayerEditView: View {
    @Bindable var player: Player
    @Query(sort: \Team.name) private var teams: [Team]

    var body: some View {
        Form {
            Section("Player") {
                TextField("Name", text: $player.name)
                    .autocorrectionDisabled()
                    .textInputAutocapitalization(.words)
                TextField("Reel name (≤12)", text: $player.reelName)
                    .autocorrectionDisabled()
                    .onChange(of: player.reelName) { _, v in if v.count > 12 { player.reelName = String(v.prefix(12)) } }
                TextField("Batting style (optional)", text: Binding(
                    get: { player.battingStyle ?? "" },
                    set: { player.battingStyle = $0.isEmpty ? nil : $0 }))
                TextField("Bowling style (optional)", text: Binding(
                    get: { player.bowlingStyle ?? "" },
                    set: { player.bowlingStyle = $0.isEmpty ? nil : $0 }))
            }
            Section {
                if teams.isEmpty {
                    Text("Create teams in the Teams tab.").foregroundStyle(.secondary)
                }
                ForEach(teams) { team in
                    Toggle(team.name, isOn: Binding(
                        get: { team.players.contains { $0.id == player.id } },
                        set: { isIn in
                            if isIn {
                                if !team.players.contains(where: { $0.id == player.id }) { team.players.append(player) }
                            } else {
                                team.players.removeAll { $0.id == player.id }
                            }
                        }))
                }
            } header: {
                Text("Squads")
            } footer: {
                Text("A player can be in several squads. Lineups of existing matches aren't changed.")
            }
        }
        .navigationTitle(player.name.isEmpty ? "Player" : player.name)
        .navigationBarTitleDisplayMode(.inline)
    }
}
