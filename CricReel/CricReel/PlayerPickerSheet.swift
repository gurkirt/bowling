//
//  PlayerPickerSheet.swift
//  CricReel
//
//  A searchable, scrolling list for choosing a player. Used instead of drop-down menus,
//  which scroll poorly once the list is long (and inside a scrolling screen).
//

import SwiftUI

struct PlayerPickerSheet: View {
    struct Extra: Identifiable {
        let id = UUID()
        let label: String
        let systemImage: String
        let isSelected: Bool
        let action: () -> Void
    }

    let title: String
    let ids: [UUID]
    let lookup: PlayerLookup
    var selected: UUID?
    /// Rows above the players ("No batter (tag later)", "All batters").
    var extras: [Extra] = []
    /// Rows below the players ("Edit Squad…").
    var footerExtras: [Extra] = []
    /// Keep the sheet open after a pick (adding several players).
    var staysOpen = false
    let onPick: (UUID) -> Void

    @Environment(\.dismiss) private var dismiss
    @State private var search = ""

    private var shown: [UUID] {
        let q = search.trimmingCharacters(in: .whitespaces)
        guard !q.isEmpty else { return ids }
        return ids.filter { lookup.name($0).localizedCaseInsensitiveContains(q) }
    }

    var body: some View {
        NavigationStack {
            List {
                if !extras.isEmpty && search.isEmpty {
                    Section { ForEach(extras) { row($0) } }
                }
                Section {
                    ForEach(shown, id: \.self) { id in
                        Button {
                            onPick(id)
                            if !staysOpen { dismiss() }
                        } label: {
                            HStack {
                                Text(lookup.name(id)).foregroundStyle(Color.primary)
                                Spacer()
                                if id == selected {
                                    Image(systemName: "checkmark").foregroundStyle(Color.accentColor)
                                }
                            }
                        }
                    }
                    if shown.isEmpty {
                        Text(ids.isEmpty ? "No players." : "No match for \u{201C}\(search)\u{201D}.")
                            .foregroundStyle(.secondary)
                    }
                }
                if !footerExtras.isEmpty && search.isEmpty {
                    Section { ForEach(footerExtras) { row($0) } }
                }
            }
            .searchable(text: $search, placement: .navigationBarDrawer(displayMode: ids.count > 8 ? .always : .automatic))
            .navigationTitle(title)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } }
            }
        }
        .presentationDetents([.medium, .large])
    }

    private func row(_ extra: Extra) -> some View {
        Button {
            extra.action()
            dismiss()
        } label: {
            HStack {
                Label(extra.label, systemImage: extra.systemImage).foregroundStyle(Color.primary)
                Spacer()
                if extra.isSelected { Image(systemName: "checkmark").foregroundStyle(Color.accentColor) }
            }
        }
    }
}
