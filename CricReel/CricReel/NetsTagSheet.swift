//
//  NetsTagSheet.swift
//  CricReel
//
//  After-the-fact labelling of nets clips: change who batted and who bowled on one clip,
//  a selection, or every ball from one point on (the batter changed at the crease and
//  nobody tapped "Change"). Re-tagged clips are moved / renamed in the cloud on the next
//  sync.
//

import SwiftUI
import SwiftData

/// Which clips to re-tag; drives `.sheet(item:)`.
struct NetsTagRequest: Identifiable {
    let id = UUID()
    let deliveries: [NetDelivery]
    let title: String
}

struct NetsTagSheet: View {
    @Bindable var session: NetSession
    let deliveries: [NetDelivery]
    let title: String

    @Environment(\.modelContext) private var context
    @Environment(\.dismiss) private var dismiss
    @Query(sort: \Player.name) private var players: [Player]

    enum Choice: Hashable {
        /// Clips disagree; leave each as it is.
        case unchanged
        case none
        case player(UUID)
    }

    @State private var batter: Choice
    @State private var bowler: Choice
    @State private var showOthers = false
    @State private var newName = ""

    enum Role { case batter, bowler }

    init(session: NetSession, deliveries: [NetDelivery], title: String) {
        self.session = session
        self.deliveries = deliveries
        self.title = title
        _batter = State(initialValue: Self.common(deliveries.map(\.batterID)))
        _bowler = State(initialValue: Self.common(deliveries.map(\.bowlerID)))
    }

    private static func common(_ ids: [UUID?]) -> Choice {
        guard let first = ids.first, ids.allSatisfy({ $0 == first }) else { return .unchanged }
        return first.map { .player($0) } ?? .none
    }

    private var lookup: PlayerLookup { PlayerLookup(players) }
    private var isMixed: Bool { deliveries.count > 1 }

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    LabeledContent("Clips", value: rangeText)
                } footer: {
                    Text("Clips already in the cloud are moved to the new batter's folder and renamed on the next sync.")
                }

                Section("Batter") {
                    choices(for: $batter, role: .batter, noneLabel: "No batter")
                }
                Section("Bowler") {
                    choices(for: $bowler, role: .bowler, noneLabel: "No bowler")
                }

                Section {
                    Toggle("Show players not at this session", isOn: $showOthers)
                    HStack {
                        TextField("New player name", text: $newName)
                            .textInputAutocapitalization(.words)
                        Menu("Add") {
                            Button("Add as batter") { addPlayer(as: .batter) }
                            Button("Add as bowler") { addPlayer(as: .bowler) }
                        }
                        .disabled(newName.trimmingCharacters(in: .whitespaces).isEmpty)
                    }
                } footer: {
                    Text("A new player joins the player pool and this session's squad.")
                }
            }
            .navigationTitle(title)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Save") { save() }
                        .disabled(batter == .unchanged && bowler == .unchanged)
                }
            }
        }
    }

    // MARK: - Choices

    /// Squad first; everyone else behind the toggle. The current choice always shows.
    private var candidates: [UUID] {
        var ids = session.squadIDs
        if showOthers {
            ids += players.map(\.id).filter { !session.squadIDs.contains($0) }
        }
        for case .player(let id) in [batter, bowler] where !ids.contains(id) { ids.append(id) }
        return ids
    }

    @ViewBuilder
    private func choices(for selection: Binding<Choice>, role: Role, noneLabel: String) -> some View {
        if isMixed {
            row(selection, .unchanged, "Leave as is", detail: mixedSummary(role))
        }
        ForEach(candidates, id: \.self) { id in
            row(selection, .player(id), lookup.name(id))
        }
        row(selection, .none, noneLabel)
    }

    private func row(_ selection: Binding<Choice>, _ value: Choice, _ label: String, detail: String? = nil) -> some View {
        Button { selection.wrappedValue = value } label: {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text(label).foregroundStyle(value == .unchanged ? .secondary : .primary)
                    if let detail { Text(detail).font(.caption).foregroundStyle(.secondary) }
                }
                Spacer()
                if selection.wrappedValue == value {
                    Image(systemName: "checkmark").foregroundStyle(Color.accentColor)
                }
            }
        }
    }

    private func mixedSummary(_ role: Role) -> String {
        let ids = deliveries.map { role == .batter ? $0.batterID : $0.bowlerID }
        var seen = Set<UUID?>()
        let names = ids.filter { seen.insert($0).inserted }.map { $0.map { lookup.reel($0) } ?? "none" }
        return names.prefix(4).joined(separator: ", ") + (names.count > 4 ? "…" : "")
    }

    private var rangeText: String {
        let seqs = deliveries.map(\.sequence).sorted()
        guard let lo = seqs.first, let hi = seqs.last else { return "0" }
        if seqs.count == 1 { return "#\(lo + 1)" }
        let contiguous = hi - lo + 1 == seqs.count
        return contiguous ? "\(seqs.count) (#\(lo + 1)–#\(hi + 1))" : "\(seqs.count) selected"
    }

    // MARK: - Actions

    private func addPlayer(as role: Role) {
        let name = newName.trimmingCharacters(in: .whitespaces)
        guard !name.isEmpty else { return }
        let player = Player.findOrCreate(named: name, in: players, context: context)
        if !session.squadIDs.contains(player.id) { session.squadIDs.append(player.id) }
        switch role {
        case .batter: batter = .player(player.id)
        case .bowler: bowler = .player(player.id)
        }
        newName = ""
    }

    private func save() {
        for d in deliveries {
            switch batter {
            case .unchanged: break
            case .none: d.batterID = nil
            case .player(let id): d.batterID = id
            }
            switch bowler {
            case .unchanged: break
            case .none: d.bowlerID = nil
            case .player(let id): d.bowlerID = id
            }
        }
        // Keep review filters and the capture screen's pickers complete.
        for case .player(let id) in [batter, bowler] where !session.squadIDs.contains(id) {
            session.squadIDs.append(id)
        }
        try? context.save()
        CloudSync.shared.requestSync()
        dismiss()
    }
}
