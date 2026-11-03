//
//  PlayerStatsView.swift
//  CricReel
//
//  Career journey for each player, aggregated across every match stored locally.
//

import SwiftUI
import SwiftData

struct PlayerStatsView: View {
    @Query(sort: \Player.name) private var players: [Player]
    @Query private var allDeliveries: [Delivery]

    private var lookup: PlayerLookup { PlayerLookup(players) }

    var body: some View {
        NavigationStack {
            List {
                if players.isEmpty {
                    ContentUnavailableView("No Players",
                                           systemImage: "chart.bar",
                                           description: Text("Career stats appear once matches are scored."))
                }
                let batting = StatsBuilder.batting(from: allDeliveries)
                let bowling = StatsBuilder.bowling(from: allDeliveries)
                ForEach(players) { player in
                    NavigationLink {
                        PlayerStatDetail(
                            player: player,
                            batting: batting[player.id],
                            bowling: bowling[player.id],
                            deliveries: allDeliveries,
                            lookup: lookup)
                    } label: {
                        HStack {
                            Text(player.name)
                            Spacer()
                            Text("\(batting[player.id]?.runs ?? 0) runs • \(bowling[player.id]?.wickets ?? 0) wkts")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    }
                }
            }
            .navigationTitle("Player Journeys")
        }
    }
}

private struct PlayerStatDetail: View {
    let player: Player
    let batting: BattingLine?
    let bowling: BowlingLine?
    let deliveries: [Delivery]
    let lookup: PlayerLookup

    @ObservedObject private var builder = HighlightBuilder.shared
    @State private var playing: PlayableURL?

    /// Clip-bearing deliveries in match order.
    private func clips(_ include: (Delivery) -> Bool) -> [Delivery] {
        deliveries
            .filter { include($0) && ClipStore.clipExists($0.clipFilename) && $0.innings?.match != nil }
            .sorted { ($0.innings?.match?.date ?? .distantPast, $0.sequence)
                    < ($1.innings?.match?.date ?? .distantPast, $1.sequence) }
    }

    private var boundaries: [Delivery] {
        clips { $0.strikerID == player.id && ($0.highlightTags.contains(.four) || $0.highlightTags.contains(.six)) }
    }

    private var wickets: [Delivery] {
        clips { $0.bowlerID == player.id && $0.isWicket && ($0.dismissalType?.creditedToBowler ?? false) }
    }

    var body: some View {
        List {
            Section {
                reelButton("Boundaries", systemImage: "flame", deliveries: boundaries, suffix: "boundaries",
                           focus: OverlayFocus(batterID: player.id),
                           figures: batting.map { [FiguresText.battingLine($0, name: player.name)] } ?? [])
                reelButton("Wickets", systemImage: "figure.cricket", deliveries: wickets, suffix: "wickets",
                           focus: OverlayFocus(bowlerID: player.id),
                           figures: bowling.map { [FiguresText.bowlingLine($0, name: player.name)] } ?? [])
                if let msg = builder.statusMessage, builder.isBuilding {
                    Text(msg).font(.caption).foregroundStyle(.secondary)
                }
            } header: {
                Text("Reels")
            } footer: {
                Text("Every captured boundary hit / wicket taken across all matches.")
            }
            Section("Batting") {
                if let b = batting {
                    statRow("Runs", "\(b.runs)")
                    statRow("Balls faced", "\(b.ballsFaced)")
                    statRow("Fours", "\(b.fours)")
                    statRow("Sixes", "\(b.sixes)")
                    statRow("Strike rate", String(format: "%.1f", b.strikeRate))
                } else {
                    Text("No batting data yet.").foregroundStyle(.secondary)
                }
            }
            Section("Bowling") {
                if let b = bowling {
                    statRow("Overs", b.oversDisplay)
                    statRow("Runs conceded", "\(b.runsConceded)")
                    statRow("Wickets", "\(b.wickets)")
                    statRow("Economy", String(format: "%.1f", b.economy))
                } else {
                    Text("No bowling data yet.").foregroundStyle(.secondary)
                }
            }
        }
        .navigationTitle(player.name)
        .navigationBarTitleDisplayMode(.inline)
        .sheet(item: $playing) { ReelPlayerView(url: $0.url) }
    }

    private func reelButton(_ title: String, systemImage: String,
                            deliveries: [Delivery], suffix: String,
                            focus: OverlayFocus, figures: [String]) -> some View {
        Button {
            Task {
                let reelClips = deliveries.compactMap { d -> ReelClip? in
                    guard let match = d.innings?.match else { return nil }
                    return builder.reelClips(from: [d], match: match, lookup: lookup, focus: focus).first
                }
                let name = "\(player.effectiveReelName)_\(suffix)".replacingOccurrences(of: " ", with: "")
                let cards = ReelCards(title: "\(player.name) — \(title.lowercased())",
                                      teams: "\(deliveries.count) clips",
                                      details: "CricReel journeys", scores: [], result: nil, figures: figures)
                if let url = await builder.buildReel(clips: reelClips, name: name, cards: cards) {
                    playing = PlayableURL(url: url)
                }
            }
        } label: {
            HStack {
                Label(title, systemImage: systemImage)
                Spacer()
                Text(deliveries.isEmpty ? "No clips" : "\(deliveries.count)")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
        .disabled(deliveries.isEmpty || builder.isBuilding)
    }

    private func statRow(_ label: String, _ value: String) -> some View {
        HStack {
            Text(label)
            Spacer()
            Text(value).monospacedDigit().foregroundStyle(.secondary)
        }
    }
}
