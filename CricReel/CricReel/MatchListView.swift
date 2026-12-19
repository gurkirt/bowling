//
//  MatchListView.swift
//  CricReel
//
//  Home list of matches + per-match hub (score, commentary, scorecard, highlights).
//

import SwiftUI
import SwiftData
import AVFoundation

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
                    HStack(spacing: 7) {
                        Image("CricReelLogo")
                            .resizable().scaledToFit()
                            .frame(height: 26)
                            .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                        Text("CricReel").font(.system(.headline, design: .rounded, weight: .heavy))
                    }
                    .accessibilityElement(children: .ignore)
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
                        .clipShape(RoundedRectangle(cornerRadius: 27, style: .continuous))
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
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                MatchStatusPill(match: match)
                Text(subtitle).font(.caption).foregroundStyle(.secondary).lineLimit(1)
            }
            VStack(spacing: 4) {
                teamLine(isTeamA: true)
                teamLine(isTeamA: false)
            }
            if let result = MatchScoring.result(for: match) {
                Text(result).font(.caption.weight(.medium)).foregroundStyle(.secondary).lineLimit(1)
            }
        }
        .padding(.vertical, 4)
    }

    /// "Sat 13 Dec · Hardturm"
    private var subtitle: String {
        let when = match.date.formatted(.dateTime.weekday(.abbreviated).day().month(.abbreviated))
        return match.venue.isEmpty ? when : "\(when) · \(match.venue)"
    }

    private func teamLine(isTeamA: Bool) -> some View {
        let s = MatchScoring.teamScore(isTeamA: isTeamA, in: match)
        return HStack(spacing: 8) {
            TeamBadge(name: match.teamName(isTeamA: isTeamA), isTeamA: isTeamA, size: 22)
            Text(match.teamName(isTeamA: isTeamA)).font(.subheadline.weight(.semibold)).lineLimit(1)
            Spacer()
            if s.batted {
                Text("\(s.runs)/\(s.wickets)").font(.subheadline.weight(.bold)).monospacedDigit()
                Text("(\(s.overs))").font(.caption).foregroundStyle(.secondary).monospacedDigit()
            }
        }
    }
}

/// "LIVE" / "Result" / "Not started" capsule.
struct MatchStatusPill: View {
    let match: Match
    var body: some View {
        HStack(spacing: 4) {
            if match.status == .live { Circle().fill(.red).frame(width: 6, height: 6) }
            Text(text)
        }
        .font(.caption2.weight(.heavy))
        .padding(.horizontal, 7).padding(.vertical, 3)
        .foregroundStyle(color)
        .background(color.opacity(0.14), in: Capsule())
    }
    private var text: String {
        switch match.status {
        case .setup: return "NOT STARTED"
        case .live: return "LIVE"
        case .completed: return "RESULT"
        }
    }
    private var color: Color {
        switch match.status {
        case .setup: return .orange
        case .live: return .red
        case .completed: return .secondary
        }
    }
}

/// Round initials badge with a colour per side: "MC" for Mumbai Colts.
struct TeamBadge: View {
    let name: String
    let isTeamA: Bool
    var size: CGFloat = 34

    var body: some View {
        Text(initials)
            .font(.system(size: size * 0.38, weight: .bold, design: .rounded))
            .foregroundStyle(.white)
            .frame(width: size, height: size)
            .background((isTeamA ? Color.blue : Color.teal).gradient, in: Circle())
    }

    private var initials: String {
        let words = name.split(whereSeparator: { !$0.isLetter && !$0.isNumber })
        let letters = words.count >= 2 ? words.prefix(2).compactMap(\.first) : Array(name.prefix(2))
        return String(letters).uppercased()
    }
}

/// A match: live scoreboard, the main actions, and its key moments on video.
struct MatchHomeView: View {
    @Bindable var match: Match
    @Query(sort: \Player.name) private var players: [Player]
    @State private var showingRematch = false
    @State private var rematch: Match?
    @State private var confirmingComplete = false
    @State private var playing: ClipItem?
    @State private var thumbnails: [String: UIImage] = [:]

    private var lookup: PlayerLookup { PlayerLookup(players) }

    var body: some View {
        let lookup = self.lookup
        ScrollView {
            VStack(alignment: .leading, spacing: 22) {
                scoreboard(lookup)
                actionTiles
                momentsSection(lookup)
                rematchCard
            }
            .padding(.horizontal, 16)
            .padding(.top, 4)
            .padding(.bottom, 32)
        }
        .background(Color(.systemGroupedBackground))
        .navigationTitle("\(match.teamAName) v \(match.teamBName)")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .primaryAction) {
                Menu {
                    Button { showingRematch = true } label: {
                        Label("Rematch", systemImage: "arrow.triangle.2.circlepath")
                    }
                    if match.status != .completed {
                        Button(role: .destructive) { confirmingComplete = true } label: {
                            Label("Mark Completed", systemImage: "flag.checkered")
                        }
                    }
                } label: { Image(systemName: "ellipsis.circle") }
            }
        }
        .confirmationDialog("Mark this match completed?", isPresented: $confirmingComplete,
                            titleVisibility: .visible) {
            Button("Mark Completed", role: .destructive) { match.status = .completed }
        } message: {
            Text("Live scoring closes. Clips, scorecard and highlights stay.")
        }
        .sheet(isPresented: $showingRematch) {
            MatchSetupView(rematch: match) { rematch = $0 }
        }
        .navigationDestination(item: $rematch) { MatchHomeView(match: $0) }
        .fullScreenCover(item: $playing) { item in
            let items = momentItems(lookup)
            ClipPlayerView(items: items, startIndex: items.firstIndex(where: { $0.id == item.id }) ?? 0)
        }
    }

    // MARK: - Scoreboard

    private func scoreboard(_ lookup: PlayerLookup) -> some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 8) {
                MatchStatusPill(match: match)
                Text(formatLine).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                Spacer(minLength: 0)
            }
            VStack(spacing: 10) {
                teamScoreRow(isTeamA: true)
                teamScoreRow(isTeamA: false)
            }
            VStack(alignment: .leading, spacing: 3) {
                Text(statusLine).font(.subheadline.weight(.semibold))
                    .foregroundStyle(match.status == .completed ? AnyShapeStyle(Color.accentColor) : AnyShapeStyle(.primary))
                if let info = infoLine {
                    Text(info).font(.caption).foregroundStyle(.secondary).monospacedDigit()
                }
            }
            if let cur = liveInnings {
                Divider()
                atCreaseView(cur, lookup: lookup)
                thisOver(cur)
            }
        }
        .padding(16)
        .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 20, style: .continuous))
    }

    /// "20 overs · 11-a-side · Sat 13 Dec · Hardturm"
    private var formatLine: String {
        var parts = ["\(match.oversPerInnings) ov", "\(match.playersPerSide)-a-side",
                     match.date.formatted(.dateTime.day().month(.abbreviated))]
        if !match.venue.isEmpty { parts.append(match.venue) }
        return parts.joined(separator: " · ")
    }

    private func teamScoreRow(isTeamA: Bool) -> some View {
        let s = MatchScoring.teamScore(isTeamA: isTeamA, in: match)
        let batting = currentInnings?.battingTeamIsA == isTeamA && match.status == .live
        let won = winnerIsA == isTeamA
        let dimmed = !s.batted || (match.status != .completed && !batting && liveInnings != nil)
            || (winnerIsA != nil && !won)
        return HStack(spacing: 12) {
            TeamBadge(name: match.teamName(isTeamA: isTeamA), isTeamA: isTeamA)
            VStack(alignment: .leading, spacing: 1) {
                HStack(spacing: 6) {
                    Text(match.teamName(isTeamA: isTeamA)).font(.headline).lineLimit(1)
                    if won { Image(systemName: "trophy.fill").font(.caption).foregroundStyle(.yellow) }
                }
                if batting {
                    Text("Batting").font(.caption2.weight(.semibold)).foregroundStyle(.green)
                }
            }
            Spacer()
            if s.batted {
                HStack(alignment: .firstTextBaseline, spacing: 5) {
                    Text("\(s.runs)/\(s.wickets)")
                        .font(.system(.title2, design: .rounded, weight: .bold)).monospacedDigit()
                    Text("(\(s.overs))").font(.caption).foregroundStyle(.secondary).monospacedDigit()
                }
            } else {
                Text("Yet to bat").font(.caption).foregroundStyle(.tertiary)
            }
        }
        .opacity(dimmed ? 0.6 : 1)
    }

    private func atCreaseView(_ innings: Innings, lookup: PlayerLookup) -> some View {
        let s = MatchScoring.state(for: innings, in: match)
        let batting = StatsBuilder.batting(from: innings.orderedDeliveries)
        let bowling = StatsBuilder.bowling(from: innings.orderedDeliveries)
        let bowlerID = innings.orderedDeliveries.last?.bowlerID
        return VStack(spacing: 6) {
            if let st = s.strikerID {
                creaseRow(icon: "figure.cricket", name: lookup.name(st) + " *", figures: batText(batting[st]), strong: true)
            }
            if let ns = s.nonStrikerID {
                creaseRow(icon: nil, name: lookup.name(ns), figures: batText(batting[ns]), strong: false)
            }
            if let b = bowlerID {
                creaseRow(icon: "cricket.ball", name: lookup.name(b), figures: bowlText(bowling[b]), strong: false)
            }
        }
    }

    private func creaseRow(icon: String?, name: String, figures: String, strong: Bool) -> some View {
        HStack(spacing: 8) {
            Image(systemName: icon ?? "circle").font(.caption)
                .foregroundStyle(.secondary).opacity(icon == nil ? 0 : 1).frame(width: 16)
            Text(name).font(.subheadline.weight(strong ? .semibold : .regular)).lineLimit(1)
            Spacer()
            Text(figures).font(.subheadline).monospacedDigit().foregroundStyle(strong ? .primary : .secondary)
        }
    }

    /// The current over as coloured ball badges.
    @ViewBuilder
    private func thisOver(_ innings: Innings) -> some View {
        let balls = innings.orderedDeliveries
        if let last = balls.last {
            let over = balls.filter { $0.overNumber == last.overNumber }
            HStack(spacing: 6) {
                Text("This over").font(.caption).foregroundStyle(.secondary)
                Spacer(minLength: 4)
                ForEach(over) { ball in
                    let kind = DeliveryFormatting.kind(ball)
                    Text(DeliveryFormatting.badge(ball))
                        .font(.caption2.weight(.bold)).monospacedDigit()
                        .lineLimit(1).minimumScaleFactor(0.6)
                        .foregroundStyle(kind == .dot ? AnyShapeStyle(.primary) : AnyShapeStyle(.white))
                        .frame(width: 26, height: 26)
                        .background(kind.color, in: Circle())
                }
            }
        }
    }

    private func batText(_ l: BattingLine?) -> String { "\(l?.runs ?? 0) (\(l?.ballsFaced ?? 0))" }
    private func bowlText(_ l: BowlingLine?) -> String {
        "\(l?.wickets ?? 0)-\(l?.runsConceded ?? 0) (\(l?.oversDisplay ?? "0.0"))"
    }

    // MARK: - Actions

    private var actionTiles: some View {
        HStack(spacing: 10) {
            if match.status != .completed {
                NavigationLink { ScoringView(match: match) } label: {
                    ActionTile(systemImage: "dot.radiowaves.left.and.right",
                               title: match.status == .setup ? "Start" : "Score Live", prominent: true)
                }
                .buttonStyle(.plain)
            }
            NavigationLink { CommentaryView(match: match) } label: {
                ActionTile(systemImage: "text.line.first.and.arrowtriangle.forward", title: "Ball-by-Ball")
            }
            .buttonStyle(.plain)
            NavigationLink { ScorecardView(match: match) } label: {
                ActionTile(systemImage: "tablecells", title: "Scorecard")
            }
            .buttonStyle(.plain)
            NavigationLink { HighlightsView(match: match) } label: {
                ActionTile(systemImage: "film.stack", title: "Highlights")
            }
            .buttonStyle(.plain)
        }
    }

    // MARK: - Key moments

    private var allBalls: [Delivery] {
        match.innings.sorted { $0.order < $1.order }.flatMap(\.orderedDeliveries)
    }

    /// Boundaries and wickets with a clip, newest first; the latest clips if there are none.
    private var moments: [Delivery] {
        let clipped = allBalls.filter { ClipStore.clipExists($0.clipFilename) }
        let key = clipped.filter { [.four, .six, .wicket].contains(DeliveryFormatting.kind($0)) }
        return Array((key.isEmpty ? clipped : key).reversed().prefix(20))
    }

    private var showsKeyMoments: Bool {
        allBalls.contains { ClipStore.clipExists($0.clipFilename)
            && [.four, .six, .wicket].contains(DeliveryFormatting.kind($0)) }
    }

    private func momentItems(_ lookup: PlayerLookup) -> [ClipItem] {
        moments.compactMap { ball in
            guard let f = ball.clipFilename else { return nil }
            return ClipItem(filename: f, info: ClipOverlay.info(for: ball, match: match, lookup: lookup),
                            preTrigger: match.captureSettings?.preTrigger)
        }
    }

    @ViewBuilder
    private func momentsSection(_ lookup: PlayerLookup) -> some View {
        let balls = moments
        let clipCount = allBalls.filter { ClipStore.clipExists($0.clipFilename) }.count
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .firstTextBaseline) {
                Text(showsKeyMoments ? "Key moments" : "Clips").font(.title3.weight(.bold))
                if clipCount > 0 {
                    Text("\(clipCount) clips").font(.subheadline).foregroundStyle(.secondary)
                }
                Spacer()
                if clipCount > 0 {
                    NavigationLink("See all") { CommentaryView(match: match) }.font(.subheadline)
                }
            }
            if balls.isEmpty {
                HStack(spacing: 12) {
                    Image(systemName: "video.badge.plus").font(.title2).foregroundStyle(.secondary)
                    Text(match.status == .completed
                         ? "No clips were captured in this match."
                         : "Score live with the camera on the stumps: every ball is clipped, and fours, sixes and wickets show up here.")
                        .font(.subheadline).foregroundStyle(.secondary)
                }
                .padding(16)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
            } else {
                ScrollView(.horizontal, showsIndicators: false) {
                    LazyHStack(spacing: 8) {
                        ForEach(balls) { ball in momentCell(ball, lookup: lookup) }
                    }
                }
                .scrollClipDisabled()
            }
        }
    }

    private func momentCell(_ ball: Delivery, lookup: PlayerLookup) -> some View {
        let kind = DeliveryFormatting.kind(ball)
        let f = ball.clipFilename ?? ""
        return ZStack {
            if let img = thumbnails[f] {
                Image(uiImage: img).resizable().scaledToFill()
            } else {
                Rectangle().fill(Color(.tertiarySystemFill))
            }
            LinearGradient(colors: [.clear, .black.opacity(0.65)], startPoint: .center, endPoint: .bottom)
        }
        .frame(width: 112, height: 168)
        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
        .overlay(alignment: .topLeading) {
            Text(DeliveryFormatting.badge(ball))
                .font(.caption.weight(.heavy)).monospacedDigit()
                .foregroundStyle(.white)
                .padding(.horizontal, 8).padding(.vertical, 4)
                .background(kind.color, in: Capsule())
                .padding(7)
        }
        .overlay(alignment: .bottomLeading) {
            VStack(alignment: .leading, spacing: 1) {
                Text(lookup.reel(ball.strikerID)).font(.caption.weight(.bold)).lineLimit(1)
                Text("\(ball.overNumber).\(ball.ballInOver) · \(lookup.reel(ball.bowlerID))")
                    .font(.caption2).lineLimit(1).opacity(0.85)
            }
            .foregroundStyle(.white)
            .padding(8)
        }
        .contentShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
        .onTapGesture {
            playing = ClipItem(filename: f, info: nil)
        }
        .task(id: f) { await loadThumbnail(f) }
        .accessibilityElement(children: .combine)
        .accessibilityAddTraits(.isButton)
    }

    /// Frame at the release, cropped to the bowler (as on the nets page).
    private func loadThumbnail(_ f: String) async {
        guard thumbnails[f] == nil, ClipStore.clipExists(f) else { return }
        let url = ClipStore.url(forClip: f)
        let meta = ClipMeta.load(forClip: url, preTrigger: match.captureSettings?.preTrigger)
        let gen = AVAssetImageGenerator(asset: AVURLAsset(url: url))
        gen.appliesPreferredTrackTransform = true
        gen.maximumSize = CGSize(width: 540, height: 960)
        // A beat after release: the shot (or the wicket) is more telling than the run-up.
        let at = CMTime(seconds: meta.triggerTime + 0.6, preferredTimescale: 600)
        guard let (cg, _) = try? await gen.image(at: at) else { return }
        let r = ZoomPlan.batterRect(meta.stumpBox, aspect: CGFloat(cg.height) / CGFloat(max(cg.width, 1)),
                                    config: ZoomPlan.Config(batterZoom: 1.5))
        let w = CGFloat(cg.width), h = CGFloat(cg.height)
        let crop = cg.cropping(to: CGRect(x: r.minX * w, y: r.minY * h, width: r.width * w, height: r.height * h))
        thumbnails[f] = UIImage(cgImage: crop ?? cg)
    }

    // MARK: - Rematch

    private var rematchCard: some View {
        Button { showingRematch = true } label: {
            HStack(spacing: 12) {
                Image(systemName: "arrow.triangle.2.circlepath")
                    .font(.title3.weight(.semibold)).foregroundStyle(Color.accentColor)
                    .frame(width: 36, height: 36)
                    .background(Color.accentColor.opacity(0.12), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                VStack(alignment: .leading, spacing: 1) {
                    Text("Rematch").font(.subheadline.weight(.semibold))
                    Text("Same teams, XIs and format. Just do the toss.").font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                Image(systemName: "chevron.right").font(.caption.weight(.semibold)).foregroundStyle(.tertiary)
            }
            .padding(12)
            .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        }
        .buttonStyle(.plain)
    }

    // MARK: - Derived

    private var currentInnings: Innings? {
        let sorted = match.innings.sorted { $0.order < $1.order }
        return sorted.first(where: { !$0.isComplete }) ?? sorted.last
    }

    /// The winning side of a finished match (nil while live, for a tie, or if unplayed).
    private var winnerIsA: Bool? {
        guard match.status == .completed else { return nil }
        let a = MatchScoring.teamScore(isTeamA: true, in: match), b = MatchScoring.teamScore(isTeamA: false, in: match)
        guard a.batted, b.batted, a.runs != b.runs else { return nil }
        return a.runs > b.runs
    }

    private var liveInnings: Innings? {
        guard match.status != .completed, let cur = currentInnings, !cur.deliveries.isEmpty else { return nil }
        return cur
    }

    private var statusLine: String {
        if let r = matchResult { return r }
        guard let cur = currentInnings else { return "Toss and line-ups next" }
        let name = match.teamName(isTeamA: cur.battingTeamIsA)
        if cur.deliveries.isEmpty {
            if cur.order == 1 {
                let winner = match.teamName(isTeamA: match.tossWinnerIsA)
                return "\(winner) won the toss, chose to \(match.tossDecision == .bat ? "bat" : "bowl")"
            }
            return "Innings break: \(name) to bat"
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
