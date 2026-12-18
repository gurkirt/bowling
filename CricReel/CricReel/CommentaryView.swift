//
//  CommentaryView.swift
//  CricReel
//
//  Ball-by-ball commentary grouped by over, with an end-of-over summary (score, over
//  runs/wickets, CRR and — chasing — required runs & RRR). Colour-coded outcomes.
//

import SwiftUI
import SwiftData
import AVKit
import AVFoundation

struct CommentaryView: View {
    @Bindable var match: Match
    @Query(sort: \Player.name) private var players: [Player]

    @State private var playing: ClipItem?
    /// Innings / batter / bowler / outcome filter — drives the list, the swipe-through
    /// playlist and "Build Reel".
    @State private var filter = BallFilter()
    @State private var editing: Delivery?
    @State private var builtReel: PlayableURL?
    @ObservedObject private var builder = HighlightBuilder.shared

    private var lookup: PlayerLookup { PlayerLookup(players) }

    private func matchesFilter(_ ball: Delivery) -> Bool { filter.matches(ball) }

    /// Every delivery in match order.
    private var allDeliveries: [Delivery] {
        match.innings.sorted { $0.order < $1.order }.flatMap(\.orderedDeliveries)
    }

    var body: some View {
        let shownInnings = match.innings.sorted { $0.order > $1.order }
            .filter { filter.inningsOrder == nil || $0.order == filter.inningsOrder }
        let anyMatch = allDeliveries.contains(where: matchesFilter)
        List {
            if filter.isActive && !anyMatch {
                ContentUnavailableView {
                    Label("No balls match", systemImage: "line.3.horizontal.decrease.circle")
                } description: {
                    Text("Try removing a filter.")
                } actions: {
                    Button("Clear filters") { withAnimation(.snappy) { filter = BallFilter() } }
                        .buttonStyle(.bordered)
                }
                .listRowBackground(Color.clear)
            }
            if filter.batterID != nil || filter.bowlerID != nil {
                Section {
                    PlayerFiguresSummary(filter: filter, deliveries: allDeliveries, lookup: lookup)
                }
            }
            ForEach(shownInnings) { innings in
                let groups = overGroups(innings)
                let visible = groups.contains(where: { $0.balls.contains(where: matchesFilter) })
                if visible || (!filter.isActive && groups.isEmpty) {
                    Section(header: Text(inningsTitle(innings))) {
                        if groups.isEmpty {
                            Text("No balls yet.").foregroundStyle(.secondary)
                        }
                        ForEach(groups.reversed()) { group in
                            let balls = group.balls.filter(matchesFilter)
                            if !balls.isEmpty {
                                // Over summaries only make sense for the unfiltered feed.
                                if !filter.isActive { overSummary(group, innings: innings) }
                                ForEach(balls.reversed()) { ball in row(ball) }
                            }
                        }
                    }
                }
            }
        }
        .navigationTitle("Ball-by-Ball")
        .navigationBarTitleDisplayMode(.inline)
        .safeAreaInset(edge: .top, spacing: 0) {
            BallFilterBar(filter: $filter, match: match, deliveries: allDeliveries, lookup: lookup)
        }
        .safeAreaInset(edge: .bottom, spacing: 0) { resultsBar }
        .sheet(item: $builtReel) { ReelPlayerView(url: $0.url) }
        // Full-screen cover, not a sheet: a sheet's drag-to-dismiss would swallow
        // the vertical swipes used to move between clips.
        .sheet(item: $editing) { ball in
            EditBallSheet(delivery: ball, match: match, lookup: lookup)
        }
        .fullScreenCover(item: $playing) { item in
            let playlist = clipPlaylist
            ClipPlayerView(items: playlist,
                           startIndex: playlist.firstIndex(where: { $0.id == item.id }) ?? 0)
        }
    }

    /// Clip-bearing deliveries in match order, honouring the active filter —
    /// the swipe-through playlist.
    private var clipPlaylist: [ClipItem] {
        match.innings.sorted { $0.order < $1.order }.flatMap { innings in
            innings.orderedDeliveries.compactMap { ball -> ClipItem? in
                guard matchesFilter(ball),
                      let f = ball.clipFilename, ClipStore.clipExists(f) else { return nil }
                return ClipItem(filename: f,
                                info: ClipOverlay.info(for: ball, match: match, lookup: lookup, focus: filter.focus))
            }
        }
    }

    // MARK: - Results bar

    /// "12 balls · 7 clips" with Play (swipe through the filtered clips) and Build Reel.
    @ViewBuilder
    private var resultsBar: some View {
        let balls = allDeliveries.filter(matchesFilter)
        let clips = balls.filter { ClipStore.clipExists($0.clipFilename) }
        HStack(spacing: 10) {
            VStack(alignment: .leading, spacing: 1) {
                Text("\(balls.count) ball\(balls.count == 1 ? "" : "s")").font(.subheadline.weight(.semibold))
                Text(builder.isBuilding ? (builder.statusMessage ?? "Building…")
                     : "\(clips.count) clip\(clips.count == 1 ? "" : "s")")
                    .font(.caption).foregroundStyle(.secondary)
            }
            .monospacedDigit()
            Spacer()
            Button { playing = clipPlaylist.first } label: {
                Label("Play", systemImage: "play.fill")
            }
            .buttonStyle(.bordered)
            .disabled(clips.isEmpty)
            Button { buildReel(from: clips) } label: {
                if builder.isBuilding {
                    ProgressView().frame(minWidth: 70)
                } else {
                    Label("Build Reel", systemImage: "film.stack")
                }
            }
            .buttonStyle(.borderedProminent)
            .disabled(clips.isEmpty || builder.isBuilding)
        }
        .padding(.horizontal)
        .padding(.vertical, 10)
        .background(.bar)
        .overlay(alignment: .top) { Divider() }
    }

    private func buildReel(from deliveries: [Delivery]) {
        let clips = builder.reelClips(from: deliveries, match: match, lookup: lookup, focus: filter.focus)
        let name = filter.reelName(match: match, lookup: lookup)
        let cards = ReelCards.forMatch(match, title: filter.reelTitle(match: match, lookup: lookup),
                                       figures: filter.figures(allDeliveries, lookup: lookup))
        Task {
            if let url = await builder.buildReel(clips: clips, name: name, cards: cards) {
                builtReel = PlayableURL(url: url)
            }
        }
    }

    // MARK: - Over summary

    private func overSummary(_ group: OverGroup, innings: Innings) -> some View {
        let target = MatchScoring.target(for: innings, in: match)
        let totalBalls = match.oversPerInnings * match.ballsPerOver
        let ballsLeft = max(0, totalBalls - group.cumLegalBalls)
        let crr = group.cumLegalBalls == 0 ? 0 : Double(group.cumRuns) / (Double(group.cumLegalBalls) / 6.0)
        return VStack(alignment: .leading, spacing: 2) {
            HStack(alignment: .firstTextBaseline) {
                Text("End of Over \(group.overNumber + 1)")
                    .font(.caption).foregroundStyle(.secondary)
                Spacer()
                Text("\(group.cumRuns)/\(group.cumWkts)")
                    .font(.title3.bold()).monospacedDigit()
            }
            HStack {
                Text("Over: \(group.runsInOver) run\(group.runsInOver == 1 ? "" : "s")"
                     + (group.wktsInOver > 0 ? ", \(group.wktsInOver) wkt" : ""))
                Spacer()
                if let t = target, ballsLeft > 0 {
                    let need = max(0, t - group.cumRuns)
                    let rrr = Double(need) / (Double(ballsLeft) / 6.0)
                    Text("Need \(need) off \(ballsLeft) · RRR \(fmt(rrr))")
                } else {
                    Text("CRR \(fmt(crr))")
                }
            }
            .font(.caption).foregroundStyle(.secondary).monospacedDigit()
        }
        .padding(.vertical, 4)
        .listRowBackground(Color(.secondarySystemGroupedBackground).opacity(0.6))
    }

    // MARK: - Ball row

    private func row(_ ball: Delivery) -> some View {
        let kind = DeliveryFormatting.kind(ball)
        let hasClip = ClipStore.clipExists(ball.clipFilename)
        return HStack(spacing: 12) {
            Text(DeliveryFormatting.badge(ball))
                .font(.caption.bold()).monospacedDigit()
                .frame(width: 30, height: 30)
                .background(kind.color, in: Circle())
                .foregroundStyle(.white)
            VStack(alignment: .leading, spacing: 2) {
                Text("\(ball.overNumber).\(ball.ballInOver)")
                    .font(.caption2).foregroundStyle(.secondary).monospacedDigit()
                Text(DeliveryFormatting.description(ball, lookup: lookup))
                    .font(.subheadline)
            }
            Spacer()
            if hasClip {
                Button {
                    playing = ClipItem(filename: ball.clipFilename!,
                                       info: ClipOverlay.info(for: ball, match: match, lookup: lookup, focus: filter.focus))
                } label: {
                    Image(systemName: "play.circle.fill").font(.title2)
                }
                .buttonStyle(.plain)
            }
        }
        .padding(.vertical, 2)
        .swipeActions(edge: .leading) {
            if !ball.isRetirement {
                Button { editing = ball } label: { Label("Edit", systemImage: "pencil") }.tint(.orange)
            }
        }
        .contextMenu {
            if !ball.isRetirement {
                Button { editing = ball } label: { Label("Edit Ball", systemImage: "pencil") }
            }
        }
    }

    // MARK: - Grouping

    struct OverGroup: Identifiable {
        let overNumber: Int
        let balls: [Delivery]
        let runsInOver: Int
        let wktsInOver: Int
        let cumRuns: Int
        let cumWkts: Int
        let cumLegalBalls: Int
        var id: Int { overNumber }
    }

    private func overGroups(_ innings: Innings) -> [OverGroup] {
        let grouped = Dictionary(grouping: innings.orderedDeliveries, by: { $0.overNumber })
        var cumRuns = 0, cumWkts = 0, cumBalls = 0
        var result: [OverGroup] = []
        for overNo in grouped.keys.sorted() {
            let balls = grouped[overNo]!.sorted { $0.sequence < $1.sequence }
            let runsInOver = balls.reduce(0) { $0 + $1.totalRuns }
            let wktsInOver = balls.filter { $0.isWicket }.count
            cumRuns += runsInOver
            cumWkts += wktsInOver
            cumBalls += balls.filter { $0.isLegalDelivery }.count
            result.append(OverGroup(overNumber: overNo, balls: balls,
                                    runsInOver: runsInOver, wktsInOver: wktsInOver,
                                    cumRuns: cumRuns, cumWkts: cumWkts, cumLegalBalls: cumBalls))
        }
        return result
    }

    private func inningsTitle(_ innings: Innings) -> String {
        let name = innings.battingTeamIsA ? match.teamAName : match.teamBName
        return "Innings \(innings.order) — \(name)"
    }
    private func fmt(_ v: Double) -> String { String(format: "%.2f", v) }
}

struct ClipItem: Identifiable {
    let filename: String
    /// Match overlay (score chips + reveal); nil for nets clips.
    let info: OverlayInfo?
    /// Plain caption shown when there's no match overlay (nets: "#3  Kohli ← Bumrah").
    var caption: String? = nil
    /// View-only Drive link to the clip, once uploaded.
    var link: URL? = nil
    /// The session's pre-trigger length, for zooming clips recorded before it was saved
    /// with each clip.
    var preTrigger: Double? = nil
    var id: String { filename }
}

// LoopingPlayer and ClipPlayerView live in ClipPlayer.swift.
