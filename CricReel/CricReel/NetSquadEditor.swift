//
//  NetSquadEditor.swift
//  CricReel
//
//  Change who is at a nets session at any time — during capture or afterwards:
//  add a player, replace one (their clips move to the new player), remove one (their
//  clips become "No batter" / "No bowler"), and choose who bowls.
//

import SwiftUI
import SwiftData

struct NetSquadEditor: View {
    @Bindable var session: NetSession

    @Environment(\.modelContext) private var context
    @Environment(\.dismiss) private var dismiss
    @Query(sort: \Player.name) private var players: [Player]

    @State private var newName = ""
    @State private var replacing: UUID?
    @State private var removing: UUID?
    @State private var message: String?
    @State private var addingFromPool = false

    private var lookup: PlayerLookup { PlayerLookup(players) }
    private var notInSquad: [Player] { players.filter { !session.squadIDs.contains($0.id) } }

    var body: some View {
        NavigationStack {
            List {
                Section {
                    ForEach(session.squadIDs, id: \.self) { id in
                        memberRow(id)
                    }
                    if session.squadIDs.isEmpty {
                        Text("Nobody in the squad yet.").foregroundStyle(.secondary)
                    }
                } header: {
                    Text("Squad (\(session.squadIDs.count))")
                } footer: {
                    Text("Tap the ball to put a player in the bowling rotation. Swipe a player to replace or remove them.")
                }

                Section("Add") {
                    HStack {
                        TextField("New player name", text: $newName)
                            .textInputAutocapitalization(.words)
                            .onSubmit(addNew)
                        Button("Add", action: addNew)
                            .disabled(newName.trimmingCharacters(in: .whitespaces).isEmpty)
                    }
                    if !notInSquad.isEmpty {
                        Button { addingFromPool = true } label: {
                            Label("Add from players", systemImage: "person.badge.plus")
                        }
                    }
                }
            }
            .navigationTitle("Squad")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") {
                        try? context.save()
                        CloudSync.shared.requestSync()
                        dismiss()
                    }
                }
            }
            .sheet(item: Binding(get: { replacing.map(IdentifiedID.init) }, set: { replacing = $0?.id })) { item in
                replaceSheet(for: item.id)
            }
            .confirmationDialog(removeTitle, isPresented: Binding(get: { removing != nil },
                                                                 set: { if !$0 { removing = nil } }),
                                titleVisibility: .visible) {
                Button("Remove", role: .destructive) {
                    if let id = removing {
                        let n = session.removeFromSquad(id)
                        if n > 0 { message = "\(n) tag\(n == 1 ? "" : "s") set to none." }
                    }
                    removing = nil
                }
            } message: {
                Text(removeMessage)
            }
            .sheet(isPresented: $addingFromPool) {
                // Stays open so several players can be added; each disappears once added.
                PlayerPickerSheet(title: "Add to Squad", ids: notInSquad.map(\.id), lookup: lookup,
                                  staysOpen: true) { session.addToSquad($0) }
            }
            .alert("Squad", isPresented: Binding(get: { message != nil }, set: { if !$0 { message = nil } })) {
                Button("OK", role: .cancel) {}
            } message: { Text(message ?? "") }
        }
    }

    // MARK: Rows

    private func memberRow(_ id: UUID) -> some View {
        let bowls = session.bowlerIDs.contains(id)
        let counts = clipCounts(id)
        return HStack {
            VStack(alignment: .leading, spacing: 2) {
                Text(lookup.name(id))
                if counts.batted + counts.bowled > 0 {
                    Text("Batted \(counts.batted) · Bowled \(counts.bowled)")
                        .font(.caption).foregroundStyle(.secondary).monospacedDigit()
                }
            }
            Spacer()
            if id == session.currentBatterID {
                Text("Batting").font(.caption2.bold())
                    .padding(.horizontal, 6).padding(.vertical, 2)
                    .background(Color.accentColor.opacity(0.15), in: Capsule())
            }
            Button { session.setBowls(id, !bowls) } label: {
                Image(systemName: bowls ? "cricket.ball.fill" : "cricket.ball")
                    .font(.title3)
                    .foregroundStyle(bowls ? Color.accentColor : .secondary)
            }
            .buttonStyle(.borderless)
            .accessibilityLabel(bowls ? "Bowls" : "Doesn't bowl")
        }
        .swipeActions(edge: .trailing) {
            Button(role: .destructive) { removing = id } label: { Label("Remove", systemImage: "person.badge.minus") }
            Button { replacing = id } label: { Label("Replace", systemImage: "arrow.left.arrow.right") }
                .tint(.orange)
        }
        .contextMenu {
            Button { replacing = id } label: { Label("Replace…", systemImage: "arrow.left.arrow.right") }
            Button(role: .destructive) { removing = id } label: { Label("Remove", systemImage: "person.badge.minus") }
        }
    }

    private func clipCounts(_ id: UUID) -> (batted: Int, bowled: Int) {
        (session.deliveries.filter { $0.batterID == id }.count,
         session.deliveries.filter { $0.bowlerID == id }.count)
    }

    private var removeTitle: String {
        "Remove \(removing.map { lookup.name($0) } ?? "player")?"
    }

    private var removeMessage: String {
        guard let id = removing else { return "" }
        let c = clipCounts(id)
        guard c.batted + c.bowled > 0 else { return "They have no clips in this session." }
        var parts: [String] = []
        if c.batted > 0 { parts.append("\(c.batted) clip\(c.batted == 1 ? "" : "s") become No batter") }
        if c.bowled > 0 { parts.append("\(c.bowled) become No bowler") }
        return parts.joined(separator: ", ") + ". Use Replace instead to move them to someone else."
    }

    // MARK: Replace

    private func replaceSheet(for old: UUID) -> some View {
        NavigationStack {
            List {
                Section {
                    HStack {
                        TextField("New player name", text: $newName)
                            .textInputAutocapitalization(.words)
                        Button("Use") {
                            let name = newName.trimmingCharacters(in: .whitespaces)
                            guard !name.isEmpty else { return }
                            let p = Player.findOrCreate(named: name, in: players, context: context)
                            newName = ""
                            replace(old, with: p.id)
                        }
                        .disabled(newName.trimmingCharacters(in: .whitespaces).isEmpty)
                    }
                }
                Section("Players") {
                    ForEach(players.filter { $0.id != old }) { p in
                        Button { replace(old, with: p.id) } label: {
                            HStack {
                                Text(p.name).foregroundStyle(Color.primary)
                                Spacer()
                                if session.squadIDs.contains(p.id) {
                                    Text("in squad").font(.caption).foregroundStyle(.secondary)
                                }
                            }
                        }
                    }
                }
            }
            .navigationTitle("Replace \(lookup.name(old))")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel") { replacing = nil } }
            }
        }
    }

    private func replace(_ old: UUID, with new: UUID) {
        let n = session.replaceInSquad(old, with: new)
        replacing = nil
        if n > 0 { message = "\(n) tag\(n == 1 ? "" : "s") moved to \(lookup.name(new))." }
    }

    private func addNew() {
        let name = newName.trimmingCharacters(in: .whitespaces)
        guard !name.isEmpty else { return }
        let p = Player.findOrCreate(named: name, in: players, context: context)
        session.addToSquad(p.id)
        newName = ""
    }
}

/// Wraps a UUID for `.sheet(item:)`.
struct IdentifiedID: Identifiable {
    let id: UUID
}
