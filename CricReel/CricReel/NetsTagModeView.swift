//
//  NetsTagModeView.swift
//  CricReel
//
//  Tag mode for a nets session: batters on the left, the clip in the middle, bowlers on
//  the right. Tap a name to tag the clip on screen; swipe up / down in the middle for the
//  next / previous clip. Each side ends with "No batter" / "No bowler". The squad can be
//  edited from here. "Not a ball" removes a false trigger (kept for training).
//

import SwiftUI
import SwiftData
import AVFoundation

struct NetsTagModeView: View {
    @Bindable var session: NetSession

    @Environment(\.modelContext) private var context
    @Environment(\.dismiss) private var dismiss
    @Query(sort: \Player.name) private var players: [Player]

    @StateObject private var controller = LoopingPlayer()
    /// Clips being stepped through, fixed when tag mode opens or the filter changes, so
    /// tagging a clip doesn't make the list jump.
    @State private var order: [UUID] = []
    @State private var index = 0
    @State private var untaggedOnly = false
    @State private var autoNext = false
    @State private var editingSquad = false
    @State private var loadedClip: String?

    private let speeds: [Float] = [1.0, 0.5, 0.25]
    private var lookup: PlayerLookup { PlayerLookup(players) }

    private var current: NetDelivery? {
        guard order.indices.contains(index) else { return nil }
        return session.deliveries.first { $0.id == order[index] }
    }

    /// Bowlers in rotation first, then the rest of the squad (anyone can be tagged).
    private var bowlerColumn: [UUID] {
        session.bowlerIDs + session.squadIDs.filter { !session.bowlerIDs.contains($0) }
    }

    var body: some View {
        NavigationStack {
            Group {
                if order.isEmpty {
                    ContentUnavailableView(untaggedOnly ? "Everything is tagged" : "No clips",
                                           systemImage: untaggedOnly ? "checkmark.circle" : "film",
                                           description: Text(untaggedOnly ? "Turn off \u{201C}Untagged only\u{201D} to see every clip." : ""))
                } else {
                    content
                }
            }
            .navigationTitle(title)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { toolbar }
            .sheet(isPresented: $editingSquad) { NetSquadEditor(session: session) }
            .onAppear { rebuildOrder(keepCurrent: false) }
            .onDisappear {
                controller.stop()
                try? context.save()
                CloudSync.shared.requestSync()
            }
            .onChange(of: untaggedOnly) { _, _ in rebuildOrder(keepCurrent: true) }
            .onChange(of: index) { _, _ in loadCurrent() }
            .onChange(of: order) { _, _ in loadCurrent() }
        }
    }

    // MARK: Layout

    private var content: some View {
        HStack(alignment: .top, spacing: 8) {
            column(title: "Batter", ids: session.squadIDs, selected: current?.batterID,
                   noneLabel: NetsFormatting.noBatter) { tagBatter($0) }
            player
            column(title: "Bowler", ids: bowlerColumn, selected: current?.bowlerID,
                   noneLabel: NetsFormatting.noBowler) { tagBowler($0) }
        }
        .padding(.horizontal, 8)
        .padding(.bottom, 8)
    }

    private var player: some View {
        VStack(spacing: 8) {
            ZStack {
                Color.black
                if let d = current, ClipStore.clipExists(d.clipFilename) {
                    PlayerLayerView(player: controller.player)
                } else {
                    Label("Clip file missing", systemImage: "film").foregroundStyle(.white.opacity(0.7))
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 12))
            .overlay(alignment: .top) { caption }
            .contentShape(Rectangle())
            // Swipe up → next clip, down → previous.
            .gesture(
                DragGesture(minimumDistance: 25)
                    .onEnded { v in
                        guard abs(v.translation.height) > abs(v.translation.width),
                              abs(v.translation.height) > 50 else { return }
                        step(v.translation.height < 0 ? 1 : -1)
                    }
            )
            stepper
            Button(role: .destructive) { notABall() } label: {
                Label("Not a ball", systemImage: "xmark.circle")
                    .font(.footnote.weight(.semibold))
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.bordered)
            .disabled(current == nil)
        }
        .frame(maxWidth: .infinity)
    }

    @ViewBuilder
    private var caption: some View {
        if let d = current {
            Text(NetsFormatting.line(d, lookup: lookup))
                .font(.subheadline.weight(.semibold)).foregroundStyle(.white)
                .lineLimit(2).multilineTextAlignment(.center)
                .padding(.horizontal, 10).padding(.vertical, 6)
                .background(.black.opacity(0.55), in: Capsule())
                .padding(8)
        }
    }

    private var stepper: some View {
        HStack {
            Button { step(-1) } label: { Image(systemName: "chevron.down").frame(width: 44, height: 36) }
                .disabled(index == 0)
            Spacer()
            VStack(spacing: 0) {
                Text("\(index + 1) / \(order.count)").font(.footnote.weight(.semibold)).monospacedDigit()
                if let d = current {
                    Text("#\(d.sequence + 1) · \(d.timestamp.formatted(date: .omitted, time: .shortened))")
                        .font(.caption2).foregroundStyle(.secondary)
                }
            }
            Spacer()
            Button { step(1) } label: { Image(systemName: "chevron.up").frame(width: 44, height: 36) }
                .disabled(index + 1 >= order.count)
        }
        .buttonStyle(.bordered)
    }

    private func column(title: String, ids: [UUID], selected: UUID?, noneLabel: String,
                        onTap: @escaping (UUID?) -> Void) -> some View {
        VStack(spacing: 6) {
            Text(title).font(.caption.weight(.semibold)).foregroundStyle(.secondary)
            ScrollView(showsIndicators: false) {
                VStack(spacing: 6) {
                    ForEach(ids, id: \.self) { id in
                        chip(lookup.reel(id), isOn: current != nil && selected == id) { onTap(id) }
                    }
                    chip(noneLabel, isOn: current != nil && selected == nil, muted: true) { onTap(nil) }
                    Button { editingSquad = true } label: {
                        Image(systemName: "person.2.badge.gearshape").frame(maxWidth: .infinity, minHeight: 36)
                    }
                    .buttonStyle(.bordered)
                    .accessibilityLabel("Edit squad")
                }
            }
        }
        .frame(width: 92)
        .disabled(current == nil)
    }

    private func chip(_ label: String, isOn: Bool, muted: Bool = false, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(label)
                .font(.subheadline.weight(isOn ? .bold : .medium))
                .lineLimit(2).minimumScaleFactor(0.8).multilineTextAlignment(.center)
                .frame(maxWidth: .infinity, minHeight: 44)
                .padding(.horizontal, 4)
                .background(isOn ? AnyShapeStyle(Color.accentColor) : AnyShapeStyle(.quaternary),
                            in: RoundedRectangle(cornerRadius: 10))
                .foregroundStyle(isOn ? AnyShapeStyle(.white) : (muted ? AnyShapeStyle(.secondary) : AnyShapeStyle(.primary)))
        }
        .buttonStyle(.plain)
    }

    @ToolbarContentBuilder
    private var toolbar: some ToolbarContent {
        ToolbarItem(placement: .topBarLeading) { Button("Done") { dismiss() } }
        ToolbarItem(placement: .topBarTrailing) {
            Menu {
                Toggle("Untagged only", isOn: $untaggedOnly)
                Toggle("Next clip after tagging", isOn: $autoNext)
                Toggle("Follow the ball (zoom)", isOn: Binding(
                    get: { SettingsStore.shared.followBallZoom },
                    set: { SettingsStore.shared.followBallZoom = $0; loadedClip = nil; loadCurrent() }))
                Section("Speed") {
                    Picker("Speed", selection: Binding(get: { controller.rate }, set: { controller.setRate($0) })) {
                        ForEach(speeds, id: \.self) { Text(speedLabel($0)).tag($0) }
                    }
                }
                Button { editingSquad = true } label: { Label("Edit Squad", systemImage: "person.2") }
            } label: {
                Image(systemName: "slider.horizontal.3")
            }
        }
    }

    private var title: String {
        let left = session.untaggedCount
        return left == 0 ? "Tag Clips" : "Tag Clips · \(left) left"
    }

    // MARK: Actions

    private func tagBatter(_ id: UUID?) {
        guard let d = current else { return }
        d.batterID = id
        // Batter-only session: the batter is the whole tag.
        if autoNext && !session.tagsBowlers { advanceAfterTag() }
    }

    private func tagBowler(_ id: UUID?) {
        guard let d = current else { return }
        d.bowlerID = id
        if autoNext { advanceAfterTag() }
    }

    /// A false trigger: out of the session (kept as a training example); the next clip
    /// takes its place.
    private func notABall() {
        guard let d = current else { return }
        d.keepAsNotBall()
        session.deliveries.removeAll { $0.id == d.id }
        context.delete(d)
        loadedClip = nil
        rebuildOrder(keepCurrent: true)
    }

    private func advanceAfterTag() {
        Task {
            try? await Task.sleep(for: .milliseconds(250))  // let the highlight show
            step(1)
        }
    }

    private func step(_ delta: Int) {
        let next = index + delta
        guard order.indices.contains(next) else { return }
        withAnimation(.easeInOut(duration: 0.15)) { index = next }
    }

    private func rebuildOrder(keepCurrent: Bool) {
        let keep = keepCurrent ? current?.id : nil
        order = session.orderedDeliveries
            .filter { !untaggedOnly || $0.batterID == nil || (session.tagsBowlers && $0.bowlerID == nil) }
            .map(\.id)
        if let keep, let i = order.firstIndex(of: keep) {
            index = i
        } else if !keepCurrent, let firstUntagged = session.orderedDeliveries.first(where: {
            $0.batterID == nil || (session.tagsBowlers && $0.bowlerID == nil)
        }), let i = order.firstIndex(of: firstUntagged.id) {
            // Open on the first clip that still needs a tag.
            index = i
        } else {
            index = min(index, max(0, order.count - 1))
        }
        loadCurrent()
    }

    private func loadCurrent() {
        guard let f = current?.clipFilename, ClipStore.clipExists(f) else {
            controller.stop()
            loadedClip = nil
            return
        }
        guard f != loadedClip else { return }
        loadedClip = f
        controller.start(url: ClipStore.url(forClip: f), preTrigger: session.captureSettings?.preTrigger)
    }

    private func speedLabel(_ sp: Float) -> String {
        sp == 1.0 ? "1×" : (sp == 0.5 ? "0.5×" : "0.25×")
    }
}

/// Plain video surface with no playback controls, so swipes and taps reach the screen.
struct PlayerLayerView: UIViewRepresentable {
    let player: AVPlayer

    final class LayerView: UIView {
        override class var layerClass: AnyClass { AVPlayerLayer.self }
        var playerLayer: AVPlayerLayer { layer as! AVPlayerLayer }
    }

    func makeUIView(context: Context) -> LayerView {
        let v = LayerView()
        v.playerLayer.player = player
        v.playerLayer.videoGravity = .resizeAspect
        return v
    }

    func updateUIView(_ uiView: LayerView, context: Context) {
        uiView.playerLayer.player = player
    }
}
