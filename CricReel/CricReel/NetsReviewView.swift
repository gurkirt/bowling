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

    @State private var batterFilter: UUID?
    @State private var bowlerFilter: UUID?
    @State private var playing: ClipItem?
    @State private var editMode: EditMode = .inactive
    @State private var selection: Set<UUID> = []
    @State private var thumbnails: [String: UIImage] = [:]
    @State private var photoMessage: String?
    @State private var tagging: NetsTagRequest?
    @State private var showingTagMode = false
    @State private var editingSquad = false
    @State private var sessionLink: URL?
    @State private var pickingFilter: FilterRole?

    enum FilterRole: String, Identifiable { case batter, bowler; var id: String { rawValue } }
    @State private var copiedSessionLink = false
    @ObservedObject private var cloud = CloudSync.shared

    private var lookup: PlayerLookup { PlayerLookup(players) }

    private var filtered: [NetDelivery] {
        session.orderedDeliveries.filter {
            (batterFilter == nil || $0.batterID == batterFilter)
                && (bowlerFilter == nil || $0.bowlerID == bowlerFilter)
        }
    }

    var body: some View {
        List(selection: $selection) {
            Section {
                // A new session still needs a way in; afterwards capture lives in the toolbar.
                // Only on the session's own day: another day is a new session.
                if session.deliveries.isEmpty && session.canResume {
                    NavigationLink(value: NetsCaptureRoute(session: session)) {
                        Label("Start Capture", systemImage: "video.fill").font(.headline)
                    }
                } else {
                    Button { showingTagMode = true } label: {
                        Label("Tag Clips", systemImage: "person.crop.rectangle.stack")
                            .font(.headline)
                    }
                }
                Button { editingSquad = true } label: {
                    Label("Edit Squad (\(session.squadIDs.count))", systemImage: "person.2")
                }
                summaryRows
                if cloud.isSignedIn {
                    cloudRow
                    sessionLinkRow
                } else if !session.deliveries.isEmpty {
                    Button { Task { await cloud.signIn() } } label: {
                        Label("Connect Google Drive to upload and share", systemImage: "icloud.slash")
                            .font(.subheadline)
                    }
                    .disabled(!cloud.store.isConfigured)
                }
            }

            Section {
                filterBar
                if filtered.isEmpty {
                    Text(session.deliveries.isEmpty ? "No deliveries captured yet." : "No clips match the filter.")
                        .foregroundStyle(.secondary)
                }
                ForEach(filtered.reversed()) { d in
                    row(d).tag(d.id)
                }
                .onDelete { offsets in
                    let shown = Array(filtered.reversed())
                    delete(offsets.map { shown[$0] })
                }
            } header: {
                Text("Clips (\(filtered.count))")
            }
        }
        .environment(\.editMode, $editMode)
        // Tap the title → Rename.
        .navigationTitle(Binding(get: { session.title(among: allSessions) }, set: rename))
        .toolbarTitleMenu { RenameButton() }
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            if !session.deliveries.isEmpty && session.canResume && !editMode.isEditing {
                ToolbarItem(placement: .primaryAction) {
                    NavigationLink(value: NetsCaptureRoute(session: session)) {
                        Image(systemName: "video.fill")
                    }
                    .accessibilityLabel("Capture more")
                }
            }
            ToolbarItem(placement: .primaryAction) {
                Button(editMode.isEditing ? "Done" : "Select") {
                    withAnimation {
                        editMode = editMode.isEditing ? .inactive : .active
                        selection.removeAll()
                    }
                }
                .disabled(session.deliveries.isEmpty)
            }
            if editMode.isEditing {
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
                    Button { Task { await saveSelectedToPhotos() } } label: {
                        Label("Save", systemImage: "photo.on.rectangle.angled")
                    }
                    .disabled(selection.isEmpty)
                    Spacer()
                    Button(role: .destructive) {
                        delete(session.deliveries.filter { selection.contains($0.id) })
                        selection.removeAll()
                    } label: { Label("Delete", systemImage: "trash") }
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
        .onAppear {
            // Back from capture via "End & Tag Clips".
            if session.wantsTagging {
                session.wantsTagging = false
                if !session.deliveries.isEmpty { showingTagMode = true }
            }
        }
        .task(id: session.deliveries.count) { await loadThumbnails() }
        .task(id: "\(cloud.isSignedIn)-\(cloud.isSyncing)") {
            // Only once something of this session is in Drive (don't create empty folders).
            guard cloud.isSignedIn, session.deliveries.contains(where: { $0.cloudFileID != nil }) else { return }
            sessionLink = await cloud.sessionFolderLink(for: session)
        }
    }

    // MARK: - Summary

    @ViewBuilder
    private var summaryRows: some View {
        LabeledContent("Venue") {
            TextField("Add venue", text: $session.venue)
                .multilineTextAlignment(.trailing)
                .textInputAutocapitalization(.words)
        }
        LabeledContent("Date") { Text(session.date, format: .dateTime.day().month().year().hour().minute()) }
        LabeledContent("Deliveries", value: "\(session.deliveries.count)")
        VStack(alignment: .leading, spacing: 2) {
            Text("Recording").font(.caption).foregroundStyle(.secondary)
            if let c = session.captureSettings {
                Text(c.summary).font(.subheadline).monospacedDigit()
                Text(c.detail).font(.caption).foregroundStyle(.secondary).monospacedDigit()
            } else {
                Text("Not saved for this session (assumed \(CaptureSettings.assumed.summary))")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
        if !session.deliveries.isEmpty {
            countsRow("Batters", session.deliveries.map(\.batterID), none: NetsFormatting.noBatter,
                      highlightNone: true)
            // A batter-only session has no bowlers on purpose: not a tagging gap, so no orange.
            countsRow("Bowlers", session.deliveries.map(\.bowlerID), none: NetsFormatting.noBowler,
                      highlightNone: session.tagsBowlers)
        }
    }

    /// "Amit 120 · Jayant 98 · No batter 64": players by count, then the untagged ones.
    private func countsRow(_ title: String, _ ids: [UUID?], none: String, highlightNone: Bool) -> some View {
        let counts = Dictionary(grouping: ids.compactMap { $0 }, by: { $0 }).mapValues(\.count)
        let untagged = ids.filter { $0 == nil }.count
        return VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.caption).foregroundStyle(.secondary)
            (Text(counts.sorted { $0.value > $1.value }
                    .map { "\(lookup.reel($0.key)) \($0.value)" }
                    .joined(separator: " · "))
             + Text(untagged > 0 ? (counts.isEmpty ? "" : " · ") : "")
             + Text(untagged > 0 ? "\(none) \(untagged)" : "")
                .foregroundStyle(highlightNone ? Color.orange : Color.secondary))
                .font(.subheadline).monospacedDigit()
        }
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

    // MARK: - Filters

    private var filterBar: some View {
        let batters = orderedUnique(session.orderedDeliveries.compactMap(\.batterID))
        let bowlers = orderedUnique(session.orderedDeliveries.compactMap(\.bowlerID))
        return HStack {
            filterButton(.batter, selection: batterFilter)
            if !bowlers.isEmpty { filterButton(.bowler, selection: bowlerFilter) }
            Spacer()
        }
        .sheet(item: $pickingFilter) { role in
            let isBatter = role == .batter
            PlayerPickerSheet(
                title: isBatter ? "Filter by Batter" : "Filter by Bowler",
                ids: isBatter ? batters : bowlers, lookup: lookup,
                selected: isBatter ? batterFilter : bowlerFilter,
                extras: [.init(label: isBatter ? "All batters" : "All bowlers", systemImage: "person.3",
                               isSelected: (isBatter ? batterFilter : bowlerFilter) == nil) {
                    if isBatter { batterFilter = nil } else { bowlerFilter = nil }
                }]
            ) { id in
                if isBatter { batterFilter = id } else { bowlerFilter = id }
            }
        }
    }

    private func filterButton(_ role: FilterRole, selection: UUID?) -> some View {
        Button { pickingFilter = role } label: {
            Label(selection.map { lookup.reel($0) } ?? (role == .batter ? "All batters" : "All bowlers"),
                  systemImage: "line.3.horizontal.decrease.circle")
                .font(.subheadline)
        }
        .buttonStyle(.bordered)
    }

    private func orderedUnique(_ ids: [UUID]) -> [UUID] {
        var seen = Set<UUID>()
        return ids.filter { seen.insert($0).inserted }
    }

    // MARK: - Rows

    private func row(_ d: NetDelivery) -> some View {
        HStack(spacing: 12) {
            Group {
                if let f = d.clipFilename, let img = thumbnails[f] {
                    Image(uiImage: img).resizable().scaledToFill()
                } else {
                    Color(.systemGray5).overlay(Image(systemName: "film").foregroundStyle(.secondary))
                }
            }
            .frame(width: 46, height: 64)
            .clipShape(RoundedRectangle(cornerRadius: 6))
            VStack(alignment: .leading, spacing: 2) {
                Text(NetsFormatting.line(d, lookup: lookup)).font(.subheadline.weight(.semibold))
                Text("#\(d.sequence + 1) · \(d.timestamp.formatted(date: .omitted, time: .standard))")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            cloudBadge(d)
            if !editMode.isEditing, ClipStore.clipExists(d.clipFilename) {
                Image(systemName: "play.circle.fill").font(.title2).foregroundStyle(Color.accentColor)
            }
        }
        .contentShape(Rectangle())
        .onTapGesture {
            guard !editMode.isEditing, let f = d.clipFilename, ClipStore.clipExists(f) else { return }
            playing = clipItem(d, filename: f)
        }
        .swipeActions(edge: .leading) {
            Button { tag([d]) } label: { Label("Tag", systemImage: "person.crop.circle.badge.checkmark") }
                .tint(.indigo)
            if let link = d.cloudLink.flatMap(URL.init(string:)) {
                ShareLink(item: link) { Label("Link", systemImage: "link") }
                    .tint(.blue)
            }
        }
        .swipeActions(edge: .trailing) {
            Button(role: .destructive) { delete([d]) } label: { Label("Delete", systemImage: "trash") }
        }
        .contextMenu {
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
                ShareLink(item: ClipStore.url(forClip: f)) { Label("Share", systemImage: "square.and.arrow.up") }
                Button { Task { await save([d]) } } label: {
                    Label("Save to Photos", systemImage: "photo.on.rectangle.angled")
                }
            }
            Button(role: .destructive) { delete([d]) } label: { Label("Delete", systemImage: "trash") }
        }
    }

    // MARK: - Tagging & cloud

    private func tag(_ deliveries: [NetDelivery]) {
        guard let d = deliveries.first else { return }
        tagging = NetsTagRequest(deliveries: deliveries,
                                 title: deliveries.count == 1 ? "Clip #\(d.sequence + 1)" : "Tag \(deliveries.count) Clips")
    }

    @ViewBuilder
    private func cloudBadge(_ d: NetDelivery) -> some View {
        switch cloud.status(of: d, lookup: lookup) {
        case .off:
            EmptyView()
        case .pending:
            Image(systemName: "icloud.and.arrow.up").foregroundStyle(.secondary)
                .accessibilityLabel("Waiting to sync")
        case .synced:
            Image(systemName: "checkmark.icloud").foregroundStyle(.green)
                .accessibilityLabel("In the cloud")
        case .failed(let message):
            Image(systemName: "exclamationmark.icloud").foregroundStyle(.orange)
                .accessibilityLabel("Sync failed: \(message)")
        }
    }

    private var cloudRow: some View {
        let pending = session.deliveries.filter {
            if case .pending = cloud.status(of: $0, lookup: lookup) { return true } else { return false }
        }.count
        let failed = session.deliveries.filter {
            if case .failed = cloud.status(of: $0, lookup: lookup) { return true } else { return false }
        }.count
        return HStack {
            Label {
                if cloud.isSyncing && pending > 0 {
                    // This session's own count, not the whole app's.
                    Text("Uploading… \(pending) to go")
                } else if pending + failed == 0 {
                    Text("All clips in \(cloud.store.providerName)")
                } else {
                    Text([pending > 0 ? "\(pending) to sync" : nil, failed > 0 ? "\(failed) failed" : nil]
                        .compactMap { $0 }.joined(separator: " · "))
                }
            } icon: { Image(systemName: "icloud") }
            .font(.subheadline)
            Spacer()
            if !cloud.isSyncing && pending + failed > 0 {
                Button("Sync Now") {
                    for d in session.deliveries { d.cloudError = nil }
                    cloud.requestSync(force: true)
                }
                .font(.subheadline)
            }
        }
    }

    /// Share the Drive folder with this session's clips (view-only for whoever gets it).
    @ViewBuilder
    private var sessionLinkRow: some View {
        if let link = sessionLink {
            HStack {
                ShareLink(item: link) { Label("Share Session Link", systemImage: "link") }
                Spacer()
                Button(copiedSessionLink ? "Copied" : "Copy") {
                    UIPasteboard.general.url = link
                    copiedSessionLink = true
                }
                .font(.subheadline)
                .buttonStyle(.borderless)
            }
        } else if !session.deliveries.isEmpty {
            Label("Session link appears once clips are in Drive", systemImage: "link")
                .font(.subheadline).foregroundStyle(.secondary)
        }
    }

    // MARK: - Playback

    private var playlist: [ClipItem] {
        filtered.compactMap { d in
            guard let f = d.clipFilename, ClipStore.clipExists(f) else { return nil }
            return clipItem(d, filename: f)
        }
    }

    private func clipItem(_ d: NetDelivery, filename: String) -> ClipItem {
        ClipItem(filename: filename, info: nil, caption: "#\(d.sequence + 1)  \(NetsFormatting.line(d, lookup: lookup))",
                 link: d.cloudLink.flatMap(URL.init(string:)),
                 preTrigger: session.captureSettings?.preTrigger)
    }

    // MARK: - Actions

    private var selectedURLs: [URL] {
        session.orderedDeliveries
            .filter { selection.contains($0.id) }
            .compactMap { $0.clipFilename }
            .filter { ClipStore.clipExists($0) }
            .map { ClipStore.url(forClip: $0) }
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

    private func loadThumbnails() async {
        for d in session.deliveries {
            guard let f = d.clipFilename, thumbnails[f] == nil, ClipStore.clipExists(f) else { continue }
            let gen = AVAssetImageGenerator(asset: AVURLAsset(url: ClipStore.url(forClip: f)))
            gen.appliesPreferredTrackTransform = true
            gen.maximumSize = CGSize(width: 160, height: 160)
            if let (cg, _) = try? await gen.image(at: CMTime(seconds: 0.5, preferredTimescale: 600)) {
                thumbnails[f] = UIImage(cgImage: cg)
            }
        }
    }
}
