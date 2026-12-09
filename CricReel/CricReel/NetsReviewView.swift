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

    @State private var batterFilter: UUID?
    @State private var bowlerFilter: UUID?
    @State private var playing: ClipItem?
    @State private var editMode: EditMode = .inactive
    @State private var selection: Set<UUID> = []
    @State private var thumbnails: [String: UIImage] = [:]
    @State private var photoMessage: String?
    @State private var tagging: NetsTagRequest?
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
                NavigationLink(value: NetsCaptureRoute(session: session)) {
                    Label(session.deliveries.isEmpty ? "Start Capture" : "Resume Capture",
                          systemImage: "video.fill")
                        .font(.headline)
                }
                summaryRows
                if cloud.isSignedIn { cloudRow }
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
        .navigationTitle(session.venue.isEmpty ? "Nets" : session.venue)
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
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
        .task(id: session.deliveries.count) { await loadThumbnails() }
    }

    // MARK: - Summary

    @ViewBuilder
    private var summaryRows: some View {
        let byBatter = Dictionary(grouping: session.deliveries.compactMap(\.batterID), by: { $0 }).mapValues(\.count)
        let byBowler = Dictionary(grouping: session.deliveries.compactMap(\.bowlerID), by: { $0 }).mapValues(\.count)
        LabeledContent("Date") { Text(session.date, format: .dateTime.day().month().year().hour().minute()) }
        LabeledContent("Deliveries", value: "\(session.deliveries.count)")
        if !byBatter.isEmpty {
            countsRow("Batters", byBatter)
        }
        if !byBowler.isEmpty {
            countsRow("Bowlers", byBowler)
        }
    }

    private func countsRow(_ title: String, _ counts: [UUID: Int]) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.caption).foregroundStyle(.secondary)
            Text(counts.sorted { $0.value > $1.value }
                    .map { "\(lookup.reel($0.key)) \($0.value)" }
                    .joined(separator: " · "))
                .font(.subheadline).monospacedDigit()
        }
    }

    // MARK: - Filters

    private var filterBar: some View {
        let batters = orderedUnique(session.orderedDeliveries.compactMap(\.batterID))
        let bowlers = orderedUnique(session.orderedDeliveries.compactMap(\.bowlerID))
        return HStack {
            filterMenu("Batter", ids: batters, selection: $batterFilter)
            if !bowlers.isEmpty { filterMenu("Bowler", ids: bowlers, selection: $bowlerFilter) }
            Spacer()
        }
    }

    private func filterMenu(_ title: String, ids: [UUID], selection: Binding<UUID?>) -> some View {
        Menu {
            Button("All") { selection.wrappedValue = nil }
            ForEach(ids, id: \.self) { id in
                Button(lookup.name(id)) { selection.wrappedValue = id }
            }
        } label: {
            Label(selection.wrappedValue.map { lookup.reel($0) } ?? "All \(title.lowercased())s",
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
                Button { UIPasteboard.general.url = link } label: {
                    Label("Copy Cloud Link", systemImage: "link")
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
                if cloud.isSyncing, let p = cloud.progress {
                    Text("Syncing \(p.done)/\(p.total)…")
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

    // MARK: - Playback

    private var playlist: [ClipItem] {
        filtered.compactMap { d in
            guard let f = d.clipFilename, ClipStore.clipExists(f) else { return nil }
            return clipItem(d, filename: f)
        }
    }

    private func clipItem(_ d: NetDelivery, filename: String) -> ClipItem {
        ClipItem(filename: filename, info: nil, caption: "#\(d.sequence + 1)  \(NetsFormatting.line(d, lookup: lookup))")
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
