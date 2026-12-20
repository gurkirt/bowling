//
//  NearMissReviewView.swift
//  CricReel
//
//  Review a nets session's near-misses: clips where detection came one frame short of a
//  trigger. "It's a ball" adds it to the session (tagged with whoever was batting and
//  bowling then) and keeps a copy as a missed-ball training example; "Not a ball" keeps it
//  as a near-miss training example only (TrainingClips).
//

import SwiftUI
import SwiftData

struct NearMissReviewView: View {
    @Bindable var session: NetSession

    @Environment(\.modelContext) private var context
    @Environment(\.dismiss) private var dismiss
    @Query(sort: \Player.name) private var players: [Player]

    @StateObject private var controller = LoopingPlayer()
    @State private var clips: [MaybeClip] = []
    @State private var reviewed = 0
    @State private var added = 0
    @State private var slow = false

    private var lookup: PlayerLookup { PlayerLookup(players) }
    private var current: MaybeClip? { clips.first }

    var body: some View {
        NavigationStack {
            Group {
                if let clip = current {
                    review(clip)
                } else {
                    ContentUnavailableView {
                        Label("All reviewed", systemImage: "checkmark.circle")
                    } description: {
                        Text(added == 0 ? "No missed balls." : added == 1 ? "1 ball added to the session."
                             : "\(added) balls added to the session.")
                    } actions: {
                        Button("Done") { dismiss() }.buttonStyle(.borderedProminent)
                    }
                }
            }
            .navigationTitle("Possible Missed Balls")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) { Button("Done") { dismiss() } }
                ToolbarItem(placement: .topBarTrailing) {
                    Button(slow ? "½×" : "1×") {
                        slow.toggle()
                        controller.setRate(slow ? 0.5 : 1)
                    }
                    .monospacedDigit()
                }
            }
            .onAppear {
                clips = TrainingClips.maybeClips(session: session.id)
                load()
            }
            .onDisappear {
                controller.stop()
                try? context.save()
            }
        }
    }

    private func review(_ clip: MaybeClip) -> some View {
        VStack(spacing: 14) {
            ZStack {
                Color.black
                PlayerLayerView(player: controller.player)
            }
            .clipShape(RoundedRectangle(cornerRadius: 14))
            .overlay(alignment: .top) {
                Text(caption(clip))
                    .font(.subheadline.weight(.semibold)).foregroundStyle(.white)
                    .padding(.horizontal, 10).padding(.vertical, 6)
                    .background(.black.opacity(0.55), in: Capsule())
                    .padding(8)
            }

            Text("\(reviewed + 1) of \(reviewed + clips.count) · Was this a delivery?")
                .font(.footnote).foregroundStyle(.secondary).monospacedDigit()

            HStack(spacing: 12) {
                Button { reject(clip) } label: {
                    Label("Not a ball", systemImage: "xmark")
                        .font(.headline).frame(maxWidth: .infinity, minHeight: 50)
                }
                .buttonStyle(.bordered)
                Button { accept(clip) } label: {
                    Label("It's a ball", systemImage: "checkmark")
                        .font(.headline).frame(maxWidth: .infinity, minHeight: 50)
                }
                .buttonStyle(.borderedProminent)
                .tint(.green)
            }
        }
        .padding()
    }

    private func caption(_ clip: MaybeClip) -> String {
        var parts = [clip.info.recordedAt.formatted(date: .omitted, time: .shortened)]
        parts.append(clip.info.batterID.map { lookup.name($0) } ?? NetsFormatting.noBatter)
        if session.tagsBowlers {
            parts.append(clip.info.bowlerID.map { lookup.name($0) } ?? NetsFormatting.noBowler)
        }
        return parts.joined(separator: " · ")
    }

    // MARK: Actions

    private func load() {
        guard let clip = current else { controller.stop(); return }
        controller.start(url: clip.url, zoom: false)
        if slow { controller.setRate(0.5) }
    }

    /// A delivery the model missed: into the session, in time order, plus a training copy.
    private func accept(_ clip: MaybeClip) {
        let fm = FileManager.default
        TrainingClips.keep(clip.url, as: .missedBall, move: false)
        let base = clip.url.deletingPathExtension().lastPathComponent
        var name = base, n = 2
        while fm.fileExists(atPath: ClipStore.url(forClip: name + ".mp4").path) {
            name = "\(base)_\(n)"; n += 1
        }
        let dst = ClipStore.url(forClip: name + ".mp4")
        do {
            try fm.moveItem(at: clip.url, to: dst)
        } catch {
            Telemetry.shared.event("near_miss_accept_failed", error.localizedDescription)
            next(); return
        }
        try? fm.moveItem(at: ClipMeta.url(forClip: clip.url), to: ClipMeta.url(forClip: dst))
        try? fm.removeItem(at: MaybeInfo.url(forClip: clip.url))

        let delivery = NetDelivery(timestamp: clip.info.recordedAt, sequence: 0,
                                   batterID: clip.info.batterID, bowlerID: clip.info.bowlerID,
                                   clipFilename: dst.lastPathComponent)
        context.insert(delivery)
        session.deliveries.append(delivery)
        // Ball numbers follow the time they were bowled.
        for (i, d) in session.deliveries.sorted(by: { $0.timestamp < $1.timestamp }).enumerated() {
            d.sequence = i
        }
        added += 1
        CloudSync.shared.requestSync()
        next()
    }

    private func reject(_ clip: MaybeClip) {
        TrainingClips.keep(clip.url, as: .nearMiss, move: true)
        next()
    }

    private func next() {
        reviewed += 1
        clips = TrainingClips.maybeClips(session: session.id)
        if clips.isEmpty { TrainingClips.deleteMaybeClips(session: session.id) }
        load()
    }
}
