//
//  NetsReviewView.swift
//  CricReel
//
//  A nets session: resume capture, per-batter / per-bowler counts, and the clips —
//  filter by batter or bowler, swipe through them in slow motion, share, save to Photos
//  or delete (singly or in a multi-selection), and fix who batted / bowled after the fact
//  (one clip, a selection, or from one ball on). Shows each clip's cloud state.
//

import SwiftUI
import SwiftData
import AVFoundation

struct NetSessionView: View {
    @Bindable var session: NetSession

    @Environment(\.modelContext) private var context
    @Query(sort: \Player.name) private var players: [Player]
    @Query private var allSessions: [NetSession]

    @State private var batterFilter: PlayerFilter = .all
    @State private var bowlerFilter: PlayerFilter = .all
    @State private var playing: ClipItem?
    @State private var isSelecting = false
    @State private var selection: Set<UUID> = []
    @State private var thumbnails: [String: UIImage] = [:]
    @State private var photoMessage: String?
    @State private var tagging: NetsTagRequest?
    @State private var showingTagMode = false
    @State private var editingSquad = false
    @State private var showingInfo = false
    @State private var sessionLink: URL?
    /// Near-miss clips waiting for review ("possible missed balls").
    @State private var nearMisses = 0
    @State private var reviewingNearMisses = false
    @ObservedObject private var cloud = CloudSync.shared

    /// Chip filter: everyone, the untagged clips, or one player.
    enum PlayerFilter: Hashable {
        case all, none, player(UUID)
        func matches(_ id: UUID?) -> Bool {
            switch self {
            case .all: return true
            case .none: return id == nil
            case .player(let p): return id == p
            }
        }
    }

    private var lookup: PlayerLookup { PlayerLookup(players) }

    private var filtered: [NetDelivery] {
        session.orderedDeliveries.filter { batterFilter.matches($0.batterID) && bowlerFilter.matches($0.bowlerID) }
    }

    private let grid = [GridItem(.flexible(), spacing: 6), GridItem(.flexible(), spacing: 6),
                        GridItem(.flexible(), spacing: 6)]

    var body: some View {
        let lookup = self.lookup
        ScrollView {
            VStack(alignment: .leading, spacing: 22) {
                header(lookup)
                actionTiles
                if nearMisses > 0 { nearMissCard }
                if session.deliveries.isEmpty {
                    emptyState
                } else {
                    peopleSection(lookup)
                    clipsSection(lookup)
                }
            }
            .padding(.horizontal, 16)
            .padding(.top, 4)
            .padding(.bottom, 32)
        }
        .background(Color(.systemGroupedBackground))
        // Tap the title → Rename.
        .navigationTitle(Binding(get: { session.title(among: allSessions) }, set: rename))
        .toolbarTitleMenu { RenameButton() }
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .primaryAction) {
                Button { showingInfo = true } label: { Image(systemName: "info.circle") }
                    .accessibilityLabel("Session details")
            }
            ToolbarItem(placement: .primaryAction) {
                Button(isSelecting ? "Done" : "Select") {
                    withAnimation(.snappy) {
                        isSelecting.toggle()
                        selection.removeAll()
                    }
                }
                .disabled(session.deliveries.isEmpty)
            }
            if isSelecting {
                ToolbarItemGroup(placement: .bottomBar) {
                    ShareLink(items: selectedURLs) { Label("Share", systemImage: "square.and.arrow.up") }
                        .disabled(selection.isEmpty)
                    Spacer()
                    Button {
                        let picked = session.orderedDeliveries.filter { selection.contains($0.id) }
                        tagging = NetsTagRequest(deliveries: picked, title: "Tag \(picked.count) Clips")
                    } label: { Label("Tag", systemImage: "person.crop.circle.badge.checkmark") }
                    .disabled(selection.isEmpty)
                    Spacer()
                    Text(selection.isEmpty ? "Select clips" : "\(selection.count) selected")
                        .font(.footnote).foregroundStyle(.secondary)
                    Spacer()
                    Button { Task { await saveSelectedToPhotos() } } label: {
                        Label("Save", systemImage: "photo.on.rectangle.angled")
                    }
                    .disabled(selection.isEmpty)
                    Spacer()
                    Menu {
                        Button(role: .destructive) {
                            notBalls(session.deliveries.filter { selection.contains($0.id) })
                            selection.removeAll()
                        } label: { Label("Not Balls (keep for training)", systemImage: "xmark.circle") }
                        Button(role: .destructive) {
                            delete(session.deliveries.filter { selection.contains($0.id) })
                            selection.removeAll()
                        } label: { Label("Delete", systemImage: "trash") }
                    } label: { Label("Remove", systemImage: "trash") }
                    .disabled(selection.isEmpty)
                }
            }
        }
        .fullScreenCover(item: $playing) { item in
            let items = playlist
            ClipPlayerView(items: items, startIndex: items.firstIndex(where: { $0.id == item.id }) ?? 0)
        }
        .alert("Photos", isPresented: Binding(get: { photoMessage != nil },
                                              set: { if !$0 { photoMessage = nil } })) {
            Button("OK", role: .cancel) {}
        } message: { Text(photoMessage ?? "") }
        .sheet(item: $tagging, onDismiss: { selection.removeAll() }) { request in
            NetsTagSheet(session: session, deliveries: request.deliveries, title: request.title)
        }
        .fullScreenCover(isPresented: $showingTagMode) { NetsTagModeView(session: session) }
        .sheet(isPresented: $editingSquad) { NetSquadEditor(session: session) }
        .sheet(isPresented: $showingInfo) { NetSessionInfoSheet(session: session) }
        .fullScreenCover(isPresented: $reviewingNearMisses, onDismiss: refreshNearMisses) {
            NearMissReviewView(session: session)
        }
        .sensoryFeedback(.selection, trigger: selection)
        .onAppear {
            // Back from capture via "End & Tag Clips".
            if session.wantsTagging {
                session.wantsTagging = false
                if !session.deliveries.isEmpty { showingTagMode = true }
            }
        }
        .onAppear(perform: refreshNearMisses)
        .task(id: "\(cloud.isSignedIn)-\(cloud.isSyncing)") {
            // Only once something of this session is in Drive (don't create empty folders).
            guard cloud.isSignedIn, session.deliveries.contains(where: { $0.cloudFileID != nil }) else { return }
            sessionLink = await cloud.sessionFolderLink(for: session)
        }
    }

    // MARK: - Header

    private func header(_ lookup: PlayerLookup) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(subtitle)
                .font(.subheadline)
                .foregroundStyle(.secondary)
            HStack(spacing: 8) {
                Pill(systemImage: "film.stack", text: "\(session.deliveries.count) clips")
                Pill(systemImage: "person.2", text: "\(session.squadIDs.count) players")
                drivePill(lookup)
                Spacer(minLength: 0)
            }
        }
    }

    /// "Small-hall Adliswil · Fri 5 Dec, 14:32"
    private var subtitle: String {
        let when = session.date.formatted(.dateTime.weekday(.abbreviated).day().month(.abbreviated).hour().minute())
        let venue = session.venue.trimmingCharacters(in: .whitespaces)
        // The title already shows the venue when there's no name.
        return venue.isEmpty || session.name.trimmingCharacters(in: .whitespaces).isEmpty
            ? when : "\(venue) · \(when)"
    }

    @ViewBuilder
    private func drivePill(_ lookup: PlayerLookup) -> some View {
        if !cloud.isSignedIn {
            Button { Task { await cloud.signIn() } } label: {
                Pill(systemImage: "icloud.slash", text: "Drive off")
            }
            .buttonStyle(.plain)
            .disabled(!cloud.store.isConfigured)
        } else {
            let statuses = session.deliveries.map { cloud.status(of: $0, lookup: lookup) }
            let pending = statuses.filter { $0 == .pending }.count
            let failed = statuses.filter { if case .failed = $0 { return true } else { return false } }.count
            if failed > 0 {
                Button {
                    for d in session.deliveries { d.cloudError = nil }
                    cloud.requestSync(force: true)
                } label: {
                    Pill(systemImage: "exclamationmark.icloud", text: "\(failed) failed · retry", tint: .orange)
                }
                .buttonStyle(.plain)
            } else if pending > 0 {
                Button { cloud.requestSync(force: true) } label: {
                    Pill(systemImage: cloud.isSyncing ? "arrow.triangle.2.circlepath.icloud" : "icloud.and.arrow.up",
                         text: cloud.isSyncing ? "Uploading \(pending)" : "\(pending) to upload", tint: .blue)
                }
                .buttonStyle(.plain)
                .disabled(cloud.isSyncing)
            } else {
                Pill(systemImage: "checkmark.icloud", text: "In Drive", tint: .green)
            }
        }
    }

    // MARK: - Actions

    private var actionTiles: some View {
        HStack(spacing: 10) {
            if session.canResume {
                NavigationLink(value: NetsCaptureRoute(session: session)) {
                    ActionTile(systemImage: "video.fill",
                               title: session.deliveries.isEmpty ? "Capture" : "Capture More", prominent: true)
                }
                .buttonStyle(.plain)
            }
            if !session.deliveries.isEmpty {
                Button { showingTagMode = true } label: {
                    ActionTile(systemImage: "person.crop.rectangle.stack", title: "Tag")
                }
                .buttonStyle(.plain)
            }
            Button { editingSquad = true } label: {
                ActionTile(systemImage: "person.2", title: "Squad")
            }
            .buttonStyle(.plain)
            if let link = sessionLink {
                ShareLink(item: link) { ActionTile(systemImage: "link", title: "Share") }
                    .buttonStyle(.plain)
            } else if !session.deliveries.isEmpty {
                ActionTile(systemImage: "link", title: "Share").opacity(0.4)
                    .accessibilityLabel("Share: available once clips are in Google Drive")
            }
        }
    }

    private var emptyState: some View {
        ContentUnavailableView {
            Label("No clips yet", systemImage: "video.badge.plus")
        } description: {
            Text(session.canResume
                 ? "Tap Capture, set up the stumps, and every delivery is saved here."
                 : "This session has no clips.")
        }
        .padding(.top, 24)
    }

    // MARK: - People

    private func peopleSection(_ lookup: PlayerLookup) -> some View {
        VStack(alignment: .leading, spacing: 14) {
            chipRow(title: "Batting", ids: session.orderedDeliveries.map(\.batterID), filter: $batterFilter,
                    none: NetsFormatting.noBatter, highlightNone: true, lookup: lookup)
            // A batter-only session has no bowlers on purpose: not a tagging gap, so no orange.
            chipRow(title: "Bowling", ids: session.orderedDeliveries.map(\.bowlerID), filter: $bowlerFilter,
                    none: NetsFormatting.noBowler, highlightNone: session.tagsBowlers, lookup: lookup)
        }
    }

    /// "All 196 · Arihant 40 · Anil 32 · … · No batter 16"; tap to filter the clips.
    private func chipRow(title: String, ids: [UUID?], filter: Binding<PlayerFilter>, none: String,
                         highlightNone: Bool, lookup: PlayerLookup) -> some View {
        let counts = Dictionary(grouping: ids.compactMap { $0 }, by: { $0 }).mapValues(\.count)
            .sorted { ($0.value, lookup.name($1.key)) > ($1.value, lookup.name($0.key)) }
        let untagged = ids.filter { $0 == nil }.count
        return VStack(alignment: .leading, spacing: 8) {
            Text(title.uppercased())
                .font(.caption.weight(.semibold)).foregroundStyle(.secondary).tracking(0.6)
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    Chip(text: "All", count: ids.count, isOn: filter.wrappedValue == .all) {
                        filter.wrappedValue = .all
                    }
                    ForEach(counts, id: \.key) { id, n in
                        Chip(text: lookup.reel(id), count: n, isOn: filter.wrappedValue == .player(id)) {
                            filter.wrappedValue = filter.wrappedValue == .player(id) ? .all : .player(id)
                        }
                    }
                    if untagged > 0 {
                        Chip(text: none, count: untagged, isOn: filter.wrappedValue == .none,
                             tint: highlightNone ? .orange : nil) {
                            filter.wrappedValue = filter.wrappedValue == .none ? .all : .none
                        }
                    }
                }
                .padding(.vertical, 1)
            }
            .scrollClipDisabled()
        }
    }

    // MARK: - Clips

    private func clipsSection(_ lookup: PlayerLookup) -> some View {
        let clips = Array(filtered.reversed())
        return VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .firstTextBaseline) {
                Text("Clips").font(.title3.weight(.bold))
                Text("\(clips.count)").font(.title3).foregroundStyle(.secondary).monospacedDigit()
                Spacer()
                if batterFilter != .all || bowlerFilter != .all {
                    Button("Show all") {
                        withAnimation(.snappy) { batterFilter = .all; bowlerFilter = .all }
                    }
                    .font(.subheadline)
                }
            }
            if clips.isEmpty {
                Text("No clips match.").foregroundStyle(.secondary).padding(.vertical, 20)
            }
            LazyVGrid(columns: grid, spacing: 6) {
                ForEach(clips) { d in
                    clipCell(d, lookup: lookup)
                }
            }
        }
    }

    private func clipCell(_ d: NetDelivery, lookup: PlayerLookup) -> some View {
        let selected = selection.contains(d.id)
        let hasFile = ClipStore.clipExists(d.clipFilename)
        return ZStack {
            Color(.secondarySystemGroupedBackground)
            if let f = d.clipFilename, let img = thumbnails[f] {
                Image(uiImage: img).resizable().scaledToFill()
            } else {
                Image(systemName: hasFile ? "film" : "film.slash").font(.title2).foregroundStyle(.tertiary)
            }
        }
        .frame(maxWidth: .infinity)
        .aspectRatio(9.0 / 16.0, contentMode: .fit)
        .clipped()
        .overlay(alignment: .bottomLeading) { cellCaption(d, lookup: lookup) }
        .overlay(alignment: .topLeading) {
            Text("#\(d.sequence + 1)")
                .font(.caption2.weight(.bold)).monospacedDigit()
                .padding(.horizontal, 6).padding(.vertical, 3)
                .background(.ultraThinMaterial, in: Capsule())
                .padding(6)
        }
        .overlay(alignment: .topTrailing) {
            if isSelecting {
                Image(systemName: selected ? "checkmark.circle.fill" : "circle")
                    .font(.title3)
                    .symbolRenderingMode(.palette)
                    .foregroundStyle(.white, selected ? Color.accentColor : Color.black.opacity(0.25))
                    .padding(6)
            } else {
                cloudBadge(d, lookup: lookup).font(.caption).padding(7)
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(Color.accentColor, lineWidth: selected ? 3 : 0)
        }
        .scaleEffect(selected ? 0.96 : 1)
        .animation(.snappy(duration: 0.2), value: selected)
        .contentShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
        .onTapGesture {
            if isSelecting {
                if selected { selection.remove(d.id) } else { selection.insert(d.id) }
            } else if let f = d.clipFilename, hasFile {
                playing = clipItem(d, filename: f, lookup: lookup)
            }
        }
        .contextMenu { clipMenu(d) }
        .task(id: d.clipFilename) { await loadThumbnail(d) }
        .accessibilityElement(children: .combine)
        .accessibilityLabel("Clip \(d.sequence + 1), \(NetsFormatting.line(d, lookup: lookup))")
    }

    private func cellCaption(_ d: NetDelivery, lookup: PlayerLookup) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            Text(d.batterID.map { lookup.reel($0) } ?? NetsFormatting.noBatter)
                .font(.caption.weight(.bold))
            if let b = d.bowlerID {
                Text("← \(lookup.reel(b))").font(.caption2)
            }
        }
        .foregroundStyle(.white)
        .lineLimit(1)
        .shadow(color: .black.opacity(0.5), radius: 2)
        .padding(.horizontal, 7).padding(.bottom, 6).padding(.top, 18)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(LinearGradient(colors: [.clear, .black.opacity(0.65)], startPoint: .top, endPoint: .bottom))
    }

    @ViewBuilder
    private func clipMenu(_ d: NetDelivery) -> some View {
        Button { tag([d]) } label: { Label("Edit Batter / Bowler…", systemImage: "person.crop.circle.badge.checkmark") }
        Button {
            let rest = session.orderedDeliveries.filter { $0.sequence >= d.sequence }
            tagging = NetsTagRequest(deliveries: rest, title: "From #\(d.sequence + 1) On")
        } label: { Label("Retag From This Ball On…", systemImage: "arrow.down.to.line") }
        if let link = d.cloudLink.flatMap(URL.init(string:)) {
            ShareLink(item: link) { Label("Share Video Link", systemImage: "link") }
            Button { UIPasteboard.general.url = link } label: {
                Label("Copy Video Link", systemImage: "doc.on.doc")
            }
        }
        if let f = d.clipFilename, ClipStore.clipExists(f) {
            ShareLink(item: ClipStore.url(forClip: f)) { Label("Share Video", systemImage: "square.and.arrow.up") }
            Button { Task { await save([d]) } } label: {
                Label("Save to Photos", systemImage: "photo.on.rectangle.angled")
            }
        }
        Divider()
        Button(role: .destructive) { notBalls([d]) } label: {
            Label("Not a Ball (keep for training)", systemImage: "xmark.circle")
        }
        Button(role: .destructive) { delete([d]) } label: { Label("Delete", systemImage: "trash") }
    }

    /// Title → Rename. The title shows "name · venue", so take the venue back off; text left
    /// equal to the date default means "no name".
    private func rename(_ text: String) {
        var n = text.trimmingCharacters(in: .whitespaces)
        let venue = session.venue.trimmingCharacters(in: .whitespaces)
        if !venue.isEmpty, n.hasSuffix(" · \(venue)") { n = String(n.dropLast(venue.count + 3)) }
        let defaultTitle = NetSessionNaming.title(name: "", venue: "", date: session.date,
            number: NetSessionNaming.sameDayNumber(of: session.date, among: allSessions.map(\.date)))
        session.name = n == defaultTitle ? "" : n
    }

    // MARK: - Tagging & cloud

    private func tag(_ deliveries: [NetDelivery]) {
        guard let d = deliveries.first else { return }
        tagging = NetsTagRequest(deliveries: deliveries,
                                 title: deliveries.count == 1 ? "Clip #\(d.sequence + 1)" : "Tag \(deliveries.count) Clips")
    }

    @ViewBuilder
    private func cloudBadge(_ d: NetDelivery, lookup: PlayerLookup) -> some View {
        switch cloud.status(of: d, lookup: lookup) {
        case .off:
            EmptyView()
        case .pending:
            Image(systemName: "icloud.and.arrow.up").foregroundStyle(.white)
                .shadow(color: .black.opacity(0.6), radius: 2)
                .accessibilityLabel("Waiting to upload")
        case .synced:
            Image(systemName: "checkmark.icloud.fill").foregroundStyle(.white, .green)
                .symbolRenderingMode(.palette)
                .shadow(color: .black.opacity(0.4), radius: 2)
                .accessibilityLabel("In Google Drive")
        case .failed(let message):
            Image(systemName: "exclamationmark.icloud.fill").foregroundStyle(.orange)
                .shadow(color: .black.opacity(0.4), radius: 2)
                .accessibilityLabel("Upload failed: \(message)")
        }
    }

    // MARK: - Playback

    /// Newest first, like the grid.
    private var playlist: [ClipItem] {
        let lookup = self.lookup
        return filtered.reversed().compactMap { d in
            guard let f = d.clipFilename, ClipStore.clipExists(f) else { return nil }
            return clipItem(d, filename: f, lookup: lookup)
        }
    }

    private func clipItem(_ d: NetDelivery, filename: String, lookup: PlayerLookup) -> ClipItem {
        d.clipItem(filename: filename, session: session, lookup: lookup)
    }

    // MARK: - Actions

    private var selectedURLs: [URL] {
        session.orderedDeliveries
            .filter { selection.contains($0.id) }
            .compactMap { $0.clipFilename }
            .filter { ClipStore.clipExists($0) }
            .map { ClipStore.url(forClip: $0) }
    }

    /// False triggers: out of the session, kept as training examples.
    private func notBalls(_ deliveries: [NetDelivery]) {
        for d in deliveries {
            d.keepAsNotBall()
            session.deliveries.removeAll { $0.id == d.id }
            context.delete(d)
        }
    }

    private func refreshNearMisses() {
        nearMisses = TrainingClips.maybeClips(session: session.id).count
    }

    /// "3 possible missed balls · Review".
    private var nearMissCard: some View {
        Button { reviewingNearMisses = true } label: {
            HStack(spacing: 12) {
                Image(systemName: "questionmark.circle.fill").font(.title2).foregroundStyle(.orange)
                VStack(alignment: .leading, spacing: 2) {
                    Text(nearMisses == 1 ? "1 possible missed ball" : "\(nearMisses) possible missed balls")
                        .font(.subheadline.weight(.semibold))
                    Text("Detection came close. Real balls join the session.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                Text("Review").font(.subheadline.weight(.semibold)).foregroundStyle(.tint)
            }
            .padding(12)
            .background(.orange.opacity(0.1), in: RoundedRectangle(cornerRadius: 14))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    private func delete(_ deliveries: [NetDelivery]) {
        for d in deliveries {
            d.deleteClipFile()
            session.deliveries.removeAll { $0.id == d.id }
            context.delete(d)
        }
    }

    private func saveSelectedToPhotos() async {
        await save(session.deliveries.filter { selection.contains($0.id) })
    }

    private func save(_ deliveries: [NetDelivery]) async {
        let urls = deliveries.compactMap(\.clipFilename).filter { ClipStore.clipExists($0) }
            .map { ClipStore.url(forClip: $0) }
        let result = await PhotoSaver.save(urls)
        photoMessage = result.failed == 0
            ? "\(result.saved) clip\(result.saved == 1 ? "" : "s") saved to Photos."
            : "\(result.saved) saved, \(result.failed) failed. Check Photos permission in Settings."
    }

    /// Frame at the release (ClipMeta's trigger time) — the moment that tells clips apart.
    private func loadThumbnail(_ d: NetDelivery) async {
        guard let f = d.clipFilename, thumbnails[f] == nil, ClipStore.clipExists(f) else { return }
        let url = ClipStore.url(forClip: f)
        let at = ClipMeta.load(forClip: url, preTrigger: session.captureSettings?.preTrigger).triggerTime
        let gen = AVAssetImageGenerator(asset: AVURLAsset(url: url))
        gen.appliesPreferredTrackTransform = true
        gen.maximumSize = CGSize(width: 720, height: 1280)
        guard let (cg, _) = try? await gen.image(at: CMTime(seconds: at, preferredTimescale: 600)) else { return }
        // Crop to the bowler at release (the replay zoom's first window): far easier to tell
        // clips apart than a whole, mostly empty frame.
        let meta = ClipMeta.load(forClip: url, preTrigger: session.captureSettings?.preTrigger)
        let r = ZoomPlan.bowlerRect(meta.stumpBox, config: ZoomPlan.Config(bowlerZoom: 1.6))
        let w = CGFloat(cg.width), h = CGFloat(cg.height)
        let crop = cg.cropping(to: CGRect(x: r.minX * w, y: r.minY * h, width: r.width * w, height: r.height * h))
        thumbnails[f] = UIImage(cgImage: crop ?? cg)
    }
}

// MARK: - Building blocks

/// Small status capsule: "196 clips", "In Drive".
struct Pill: View {
    let systemImage: String
    let text: String
    var tint: Color? = nil

    var body: some View {
        Label(text, systemImage: systemImage)
            .font(.footnote.weight(.medium))
            .lineLimit(1)
            .padding(.horizontal, 10).padding(.vertical, 6)
            .foregroundStyle(tint ?? .secondary)
            .background((tint ?? Color.secondary).opacity(0.12), in: Capsule())
    }
}

/// Square-ish button with an icon over a short title. `prominent` = the main action.
struct ActionTile: View {
    let systemImage: String
    let title: String
    var prominent = false

    var body: some View {
        VStack(spacing: 6) {
            Image(systemName: systemImage).font(.title3.weight(.semibold))
                .frame(height: 24)
            Text(title).font(.caption.weight(.semibold)).lineLimit(1).minimumScaleFactor(0.8)
        }
        .frame(maxWidth: .infinity, minHeight: 68)
        .foregroundStyle(prominent ? AnyShapeStyle(.white) : AnyShapeStyle(Color.accentColor))
        .background(prominent ? AnyShapeStyle(Color.accentColor.gradient)
                              : AnyShapeStyle(Color(.secondarySystemGroupedBackground)),
                    in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        .contentShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
    }
}

/// Filter chip: "Arihant 40".
struct Chip: View {
    let text: String
    let count: Int
    let isOn: Bool
    var tint: Color? = nil
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 5) {
                Text(text).font(.subheadline.weight(.semibold))
                Text("\(count)").font(.subheadline).monospacedDigit()
                    .foregroundStyle(isOn ? AnyShapeStyle(.white.opacity(0.8)) : AnyShapeStyle(.secondary))
            }
            .padding(.horizontal, 12).padding(.vertical, 7)
            .foregroundStyle(isOn ? AnyShapeStyle(.white) : AnyShapeStyle(tint ?? .primary))
            .background(isOn ? AnyShapeStyle((tint ?? .accentColor).gradient)
                             : AnyShapeStyle(Color(.secondarySystemGroupedBackground)),
                        in: Capsule())
        }
        .buttonStyle(.plain)
        .sensoryFeedback(.selection, trigger: isOn)
    }
}

/// Session details: name, venue, when, and the recording settings it was captured with.
struct NetSessionInfoSheet: View {
    @Bindable var session: NetSession
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    TextField("Name (optional)", text: $session.name).textInputAutocapitalization(.words)
                    TextField("Venue (optional)", text: $session.venue).textInputAutocapitalization(.words)
                    LabeledContent("Started") {
                        Text(session.date, format: .dateTime.weekday(.wide).day().month().year().hour().minute())
                    }
                }
                Section {
                    if let c = session.captureSettings {
                        LabeledContent("Video", value: "\(c.resolution) · \(c.frameRate)"
                                       + (c.quality.map { " · \($0)" } ?? " · H.264"))
                        LabeledContent("Shutter", value: c.shutter ?? "Auto")
                        LabeledContent("Clip", value: String(format: "%.1f s before + %.1f s after",
                                                             c.preTrigger, c.postTrigger))
                        LabeledContent("Detection", value: String(format: "%.2f · %d of %d frames",
                                                                  c.scoreThreshold, c.requiredActionCount, c.windowSize))
                        LabeledContent("Cooldown", value: String(format: "%.0f s", c.cooldown))
                        LabeledContent("Sound", value: c.recordAudio ? "On" : "Off")
                        LabeledContent("Model", value: c.model)
                    } else {
                        Text("Not saved for this session. Assumed: \(CaptureSettings.assumed.summary).")
                            .foregroundStyle(.secondary)
                    }
                } header: {
                    Text("Recording")
                }
            }
            .navigationTitle("Session")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
        }
        .presentationDetents([.medium, .large])
    }
}

extension NetDelivery {
    /// This ball for the clip player.
    func clipItem(filename: String, session: NetSession, lookup: PlayerLookup) -> ClipItem {
        ClipItem(filename: filename, info: nil, caption: "#\(sequence + 1)  \(NetsFormatting.line(self, lookup: lookup))",
                 link: cloudLink.flatMap(URL.init(string:)),
                 preTrigger: session.captureSettings?.preTrigger)
    }
}
