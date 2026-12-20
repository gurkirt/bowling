//
//  NetsViews.swift
//  CricReel
//
//  Nets mode (replaces the separate CriClips app): pick the players at nets, set who is
//  batting, optionally tag bowlers in rotation, and every detected delivery is saved as a
//  clip tagged with them. No scoring — review clips per batter / bowler afterwards.
//

import SwiftUI
import SwiftData

/// Navigation value that opens live capture for a session.
struct NetsCaptureRoute: Hashable {
    let session: NetSession
}

// MARK: - List row

struct NetSessionRow: View {
    let session: NetSession
    /// From `session.title(among:)`, so same-day sessions get their number.
    let title: String

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.headline)
            HStack(spacing: 8) {
                Text(session.isFinished ? "Done" : "Open")
                    .font(.caption2).bold()
                    .padding(.horizontal, 6).padding(.vertical, 2)
                    .background((session.isFinished ? Color.gray : Color.green).opacity(0.2))
                    .foregroundStyle(session.isFinished ? Color.gray : Color.green)
                    .clipShape(Capsule())
                Text(session.date, style: .date).font(.caption).foregroundStyle(.secondary)
                Text("· \(session.deliveries.count) balls · \(session.squadIDs.count) players")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
    }
}

// MARK: - Setup

struct NetSessionSetupView: View {
    @Environment(\.modelContext) private var context
    @Environment(\.dismiss) private var dismiss
    @Query(sort: \Player.name) private var players: [Player]
    @Query(sort: \Team.name) private var teams: [Team]

    var onCreated: (NetSession) -> Void

    @State private var venue = ""
    @State private var name = ""
    @State private var squad: [UUID] = []
    @State private var tagsBowlers = false
    @State private var bowlers: [UUID] = []
    @State private var autoAdvance = true
    @State private var batter: UUID?

    private var lookup: PlayerLookup { PlayerLookup(players) }

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    TextField("Name (optional)", text: $name)
                        .textInputAutocapitalization(.words)
                    TextField("Venue (optional)", text: $venue)
                        .textInputAutocapitalization(.words)
                } footer: {
                    Text("Without a name the session is called by its date (\u{201C}11 Dec #2\u{201D} if there are several that day). Tap the title in the session to rename it.")
                }

                Section {
                    if players.isEmpty {
                        Text("Add players in the Players tab, or load a team's squad.")
                            .foregroundStyle(.secondary)
                    }
                    ForEach(players) { p in
                        Button { toggle(p.id, in: &squad) } label: {
                            HStack {
                                Text(p.name).foregroundStyle(Color.primary)
                                Spacer()
                                Image(systemName: squad.contains(p.id) ? "checkmark.circle.fill" : "circle")
                                    .foregroundStyle(squad.contains(p.id) ? Color.accentColor : .secondary)
                            }
                        }
                    }
                } header: {
                    HStack {
                        Text("Net squad (\(squad.count))")
                        Spacer()
                        if !teams.isEmpty {
                            Menu("Load team") {
                                ForEach(teams) { team in
                                    Button(team.name) { loadSquad(of: team) }
                                }
                            }
                            .font(.caption).textCase(nil)
                        }
                    }
                }

                Section {
                    Picker("First batter", selection: $batter) {
                        Text("Choose later").tag(UUID?.none)
                        ForEach(squad, id: \.self) { Text(lookup.name($0)).tag(UUID?.some($0)) }
                    }
                    .pickerStyle(.navigationLink)   // a scrolling list, not a long drop-down
                } header: {
                    Text("Batting")
                }

                Section {
                    Toggle("Tag bowlers", isOn: $tagsBowlers)
                    if tagsBowlers {
                        ForEach(squad.filter { $0 != batter }, id: \.self) { id in
                            Button { toggle(id, in: &bowlers) } label: {
                                HStack {
                                    Text(lookup.name(id)).foregroundStyle(Color.primary)
                                    Spacer()
                                    if let i = bowlers.firstIndex(of: id) {
                                        Text("\(i + 1)")
                                            .font(.caption.bold()).monospacedDigit()
                                            .frame(width: 24, height: 24)
                                            .background(Color.accentColor, in: Circle())
                                            .foregroundStyle(.white)
                                    } else {
                                        Image(systemName: "circle").foregroundStyle(.secondary)
                                    }
                                }
                            }
                        }
                        Toggle("Rotate bowlers automatically", isOn: $autoAdvance)
                    }
                } header: {
                    Text("Bowling")
                } footer: {
                    Text(tagsBowlers
                         ? "Tap bowlers in their bowling order. With rotation on, the next bowler is selected after each delivery; you can always tap to correct it."
                         : "Batter only: clips are tagged with the batter. Turn on to also tag who bowled each ball.")
                }
            }
            .navigationTitle("New Nets Session")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Start") { create() }.disabled(squad.isEmpty)
                }
            }
            .onChange(of: squad) { _, new in
                bowlers.removeAll { !new.contains($0) }
                if let b = batter, !new.contains(b) { batter = nil }
            }
        }
    }

    private func toggle(_ id: UUID, in list: inout [UUID]) {
        if let i = list.firstIndex(of: id) { list.remove(at: i) } else { list.append(id) }
    }

    private func loadSquad(of team: Team) {
        for p in team.players.sorted(by: { $0.name < $1.name }) where !squad.contains(p.id) {
            squad.append(p.id)
        }
    }

    private func create() {
        let session = NetSession(venue: venue.trimmingCharacters(in: .whitespaces),
                                 name: name.trimmingCharacters(in: .whitespaces),
                                 squadIDs: squad,
                                 tagsBowlers: tagsBowlers && !bowlers.isEmpty,
                                 bowlerIDs: tagsBowlers ? bowlers : [],
                                 autoAdvanceBowler: autoAdvance,
                                 currentBatterID: batter ?? squad.first,
                                 currentBowlerID: tagsBowlers ? bowlers.first : nil)
        context.insert(session)
        // Save before navigating (see MatchSetupView.create): otherwise the identity change
        // on the first auto-save can rebuild the capture screen mid-calibration.
        try? context.save()
        onCreated(session)
        dismiss()
    }
}

// MARK: - Live capture

struct NetsCaptureView: View {
    @Bindable var session: NetSession

    @Environment(\.modelContext) private var context
    @Environment(\.dismiss) private var dismiss
    @Query(sort: \Player.name) private var players: [Player]

    @StateObject private var rig = CaptureRig()
    @State private var isPaused = false
    @State private var showingCalibration = false
    /// Calibrated in the last few hours (e.g. before stepping out to watch clips): keep it.
    @State private var calibrated = StumpBox.calibratedRecently
    @State private var stumpBox = StumpBox.load()
    @State private var showingSettings = false
    @State private var editingSquad = false
    @State private var pickingBatter = false
    /// A ball being watched from the Recent list; detection pauses meanwhile.
    @State private var playing: ClipItem?
    /// Near-miss clips waiting for review in this session.
    @State private var nearMisses = 0

    private var lookup: PlayerLookup { PlayerLookup(players) }

    var body: some View {
        Group {
            // Calibration is shown inline, not as a sheet: this screen often appears while
            // the setup sheet is still closing, and iOS drops a sheet requested then.
            if showingCalibration {
                calibrationView
            } else {
                captureView
            }
        }
        .background(Color(.systemGroupedBackground))
        .navigationTitle(showingCalibration ? "Calibrate" : "Nets")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .primaryAction) {
                Menu {
                    Button { showingSettings = true } label: { Label("Recording Settings", systemImage: "gearshape") }
                    Button { showingCalibration = true } label: { Label("Calibrate Stumps", systemImage: "viewfinder") }
                    Button { editingSquad = true } label: { Label("Edit Squad", systemImage: "person.2") }
                    Divider()
                    Button {
                        session.isFinished = true
                        session.wantsTagging = true
                        dismiss()
                    } label: { Label("End & Tag Clips", systemImage: "person.crop.rectangle.stack") }
                    Button(role: .destructive) {
                        session.isFinished = true
                        dismiss()
                    } label: { Label("End Session", systemImage: "flag.checkered") }
                } label: { Image(systemName: "ellipsis.circle") }
            }
        }
        .onAppear {
            rig.begin(telemetryKind: "nets", label: session.displayName)
            nearMisses = TrainingClips.maybeClips(session: session.id).count
            rig.nearMissDestination = { [session] in
                TrainingClips.newMaybeURL(session: session.id, info: MaybeInfo(
                    recordedAt: .now, batterID: session.currentBatterID,
                    bowlerID: session.tagsBowlers ? session.currentBowlerID : nil))
            }
            session.captureSettings = .current
            session.isFinished = false
            if !calibrated { showingCalibration = true }
            applyCaptureState()
        }
        .onDisappear { rig.end() }
        .onReceive(NotificationCenter.default.publisher(for: .newClipSaved)) { handleClipSaved($0) }
        .onReceive(NotificationCenter.default.publisher(for: .nearMissClipSaved)) { _ in
            nearMisses = TrainingClips.maybeClips(session: session.id).count
        }
        .onChange(of: isPaused) { _, _ in applyCaptureState() }
        .onChange(of: rig.writer.isCoolingDown) { _, _ in applyCaptureState() }
        .onChange(of: session.currentBatterID) { _, _ in applyCaptureState() }
        .onChange(of: session.capturesWithoutBatter) { _, _ in applyCaptureState() }
        .onChange(of: showingCalibration) { _, _ in applyCaptureState() }
        .onChange(of: playing?.id) { _, _ in applyCaptureState() }
        .onChange(of: showingSettings) { _, open in
            if !open {
                rig.applySettings()
                session.captureSettings = .current
            }
        }
        .sheet(isPresented: $showingSettings) { RecordingSettingsSheet() }
        .sheet(isPresented: $editingSquad) { NetSquadEditor(session: session) }
        .sheet(isPresented: $pickingBatter) { batterPicker }
        // A sheet, not a full-screen cover: the capture screen stays put underneath (a
        // cover would tear down the camera and telemetry session).
        .sheet(item: $playing) { item in
            let items = recentItems
            ClipPlayerView(items: items, startIndex: items.firstIndex(where: { $0.id == item.id }) ?? 0)
                .interactiveDismissDisabled()   // vertical swipes change clips
        }
    }

    private var calibrationView: some View {
        CaptureCalibrationPanel(rig: rig, stumpBox: $stumpBox) {
            calibrated = true
            showingCalibration = false
        }
    }

    private var captureView: some View {
        ScrollView {
            VStack(spacing: 14) {
                batterBar
                if session.tagsBowlers { bowlerBar }
                HStack(alignment: .top, spacing: 12) {
                    CapturePreview(rig: rig, stumpBox: stumpBox,
                                   status: rig.status(paused: isPaused, waitingFor: waitingFor),
                                   maxHeight: 440,
                                   onTap: { showingCalibration = true })
                    VStack(spacing: 10) {
                        CapturePauseButton(isPaused: $isPaused)
                        discardButton
                        Spacer(minLength: 0)
                        countBadge
                    }
                    .frame(width: 92)
                }
                .padding(12)
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16))
                recentStrip
            }
            .padding()
        }
    }

    // MARK: Batter / bowler selection

    private var batterBar: some View {
        HStack(spacing: 10) {
            Image(systemName: "figure.cricket").font(.title3).foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 1) {
                Text("Batting").font(.caption).foregroundStyle(.secondary)
                Text(session.currentBatterID.map { lookup.name($0) }
                     ?? (session.capturesWithoutBatter ? "No batter (tag later)" : "Choose batter"))
                    .font(.title3.bold())
                    .foregroundStyle(session.currentBatterID == nil ? .secondary : .primary)
            }
            Spacer()
            Button { pickingBatter = true } label: {
                Label("Change", systemImage: "arrow.triangle.2.circlepath")
                    .font(.subheadline.weight(.semibold))
            }
            .buttonStyle(.bordered)
        }
        .padding(12)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14))
    }

    private var batterPicker: some View {
        PlayerPickerSheet(
            title: "Batting", ids: session.squadIDs, lookup: lookup, selected: session.currentBatterID,
            extras: [.init(label: "No batter (tag later)", systemImage: "person.fill.questionmark",
                           isSelected: session.currentBatterID == nil && session.capturesWithoutBatter) {
                session.currentBatterID = nil
                session.capturesWithoutBatter = true
                Telemetry.shared.event("batter", "none")
            }],
            footerExtras: [.init(label: "Edit Squad…", systemImage: "person.2", isSelected: false) {
                // Open after this sheet has gone.
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.4) { editingSquad = true }
            }]
        ) { id in
            session.currentBatterID = id
            session.capturesWithoutBatter = false
            Telemetry.shared.event("batter", lookup.name(id))
        }
    }

    private var bowlerBar: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Bowling").font(.caption).foregroundStyle(.secondary)
                Spacer()
                Toggle(isOn: $session.autoAdvanceBowler) {
                    Text("Rotate").font(.caption)
                }
                .toggleStyle(.button).controlSize(.mini)
            }
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(session.bowlerIDs, id: \.self) { id in
                        let current = id == session.currentBowlerID
                        Button { session.currentBowlerID = id } label: {
                            Text(lookup.reel(id))
                                .font(.subheadline.weight(.semibold))
                                .padding(.horizontal, 12).padding(.vertical, 8)
                                .background(current ? AnyShapeStyle(Color.accentColor) : AnyShapeStyle(.quaternary),
                                            in: Capsule())
                                .foregroundStyle(current ? AnyShapeStyle(.white) : AnyShapeStyle(.primary))
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
        }
        .padding(12)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14))
    }

    // MARK: Side rail

    private var discardButton: some View {
        Button(role: .destructive) { discardLast() } label: {
            VStack(spacing: 4) {
                Image(systemName: "xmark.circle")
                Text("Last wasn't a ball").font(.caption2.weight(.semibold)).multilineTextAlignment(.center)
            }
            .frame(maxWidth: .infinity, minHeight: 44)
        }
        .buttonStyle(.plain)
        .background(.quaternary, in: RoundedRectangle(cornerRadius: 8))
        .disabled(session.deliveries.isEmpty)
        .opacity(session.deliveries.isEmpty ? 0.4 : 1)
    }

    private var countBadge: some View {
        VStack(spacing: 2) {
            Text("\(session.deliveries.count)").font(.title2.bold()).monospacedDigit()
            Text("balls").font(.caption2).foregroundStyle(.secondary)
            if nearMisses > 0 {
                Text("\(nearMisses) maybe").font(.caption2.weight(.semibold)).foregroundStyle(.orange)
            }
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 6)
        .background(.quaternary, in: RoundedRectangle(cornerRadius: 8))
    }

    /// This session's balls with a clip, newest first, for the player.
    private var recentItems: [ClipItem] {
        let lookup = self.lookup
        return session.orderedDeliveries.reversed().compactMap { d in
            guard let f = d.clipFilename, ClipStore.clipExists(f) else { return nil }
            return d.clipItem(filename: f, session: session, lookup: lookup)
        }
    }

    private var recentStrip: some View {
        let recent = Array(session.orderedDeliveries.suffix(6).reversed())
        return VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Recent").font(.caption).foregroundStyle(.secondary)
                Spacer()
                if !recent.isEmpty {
                    Text("Tap to watch · detection pauses").font(.caption2).foregroundStyle(.tertiary)
                }
            }
            if recent.isEmpty {
                Text("Captured deliveries appear here.").font(.subheadline).foregroundStyle(.tertiary)
            }
            ForEach(recent) { d in
                Button {
                    if let f = d.clipFilename, ClipStore.clipExists(f) {
                        playing = d.clipItem(filename: f, session: session, lookup: lookup)
                    }
                } label: {
                    HStack {
                        Text("#\(d.sequence + 1)").font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                        Text(NetsFormatting.line(d, lookup: lookup)).font(.subheadline)
                        Spacer()
                        Text(d.timestamp, style: .time).font(.caption2).foregroundStyle(.tertiary)
                        Image(systemName: "play.circle.fill").foregroundStyle(.tint)
                    }
                    .padding(.vertical, 4)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14))
    }

    // MARK: Capture logic

    private var waitingFor: String? {
        session.currentBatterID == nil && !session.capturesWithoutBatter
            ? "Choose the batter\nto start detection" : nil
    }

    private func applyCaptureState() {
        let watching = playing != nil
        let capture = waitingFor == nil && !isPaused && !watching && !rig.writer.isCoolingDown
        let reason = isPaused ? "paused"
            : watching ? "watching-clip"
            : waitingFor != nil ? "no-batter"
            : rig.writer.isCoolingDown ? "cooldown" : "watching"
        // Through the cooldown the preview stays live; only detection waits.
        let live = waitingFor == nil && !isPaused && !watching
        rig.apply(capture: capture, calibrating: showingCalibration, live: live, reason: reason)
    }

    private func handleClipSaved(_ note: Notification) {
        guard let url = note.object as? URL, waitingFor == nil else { return }
        let delivery = NetDelivery(sequence: (session.deliveries.map(\.sequence).max() ?? -1) + 1,
                                   batterID: session.currentBatterID,
                                   bowlerID: session.tagsBowlers ? session.currentBowlerID : nil,
                                   clipFilename: url.lastPathComponent)
        context.insert(delivery)
        session.deliveries.append(delivery)
        rig.playCaptureFeedback()
        if session.tagsBowlers && session.autoAdvanceBowler {
            session.currentBowlerID = session.nextBowler(after: session.currentBowlerID)
        }
        // Queued; uploads start once the capture screen closes.
        CloudSync.shared.requestSync()
    }

    /// Remove the most recent delivery (a false trigger), keeping its clip as a training
    /// example; step the bowler rotation back so the next ball is tagged correctly.
    private func discardLast() {
        guard let last = session.orderedDeliveries.last else { return }
        last.keepAsNotBall()
        if session.tagsBowlers && session.autoAdvanceBowler, let b = last.bowlerID {
            session.currentBowlerID = b
        }
        session.deliveries.removeAll { $0.id == last.id }
        context.delete(last)
        Telemetry.shared.count(.clipDiscarded)
        Telemetry.shared.event("clip_discarded", "nets")
    }
}

enum NetsFormatting {
    static let noBatter = "No batter"
    static let noBowler = "No bowler"

    /// "Kohli ← Bumrah" or just "Kohli" in batter-only sessions.
    static func line(_ d: NetDelivery, lookup: PlayerLookup) -> String {
        let batter = d.batterID.map { lookup.name($0) } ?? noBatter
        guard let b = d.bowlerID else { return batter }
        return "\(batter) ← \(lookup.name(b))"
    }
}
