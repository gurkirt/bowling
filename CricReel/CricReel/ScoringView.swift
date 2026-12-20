//
//  ScoringView.swift
//  CricReel
//
//  Main scoring screen. Drives the full innings lifecycle:
//  select openers → select bowler → score → (over ends → next bowler) → innings over
//  (finish/undo) → innings break → next innings. Detection + recording pause while the
//  ball-entry sheet is open or scoring is done.
//

import SwiftUI
import SwiftData
import UIKit

enum ScoringMode: String, CaseIterable {
    case auto = "Auto"
    case manual = "Manual"
}

struct ScoringView: View {
    @Bindable var match: Match

    @Environment(\.modelContext) private var context
    @Environment(\.dismiss) private var dismiss
    @Query(sort: \Player.name) private var players: [Player]
    @ObservedObject private var settings = SettingsStore.shared

    @StateObject private var rig = CaptureRig()

    @State private var activeInningsID: UUID?
    @State private var mode: ScoringMode = .auto
    @State private var selectedBowlerID: UUID?
    @State private var pendingClipFilename: String?
    @State private var showingEntry = false
    @State private var showingBowlerPicker = false
    @State private var showingSettings = false
    /// User-initiated pause: keeps the screen awake but fully stops camera + CNN.
    @State private var isManuallyPaused = false
    @State private var showingCommentary = false
    @State private var showingRetire = false
    @State private var showingCorrectBatter = false
    /// Stump calibration: shown once when scoring opens, and from the menu or preview.
    @State private var showingCalibration = false
    @State private var calibrated = StumpBox.calibratedRecently
    @State private var stumpBox = StumpBox.load()

    private var lookup: PlayerLookup { PlayerLookup(players) }

    // Active innings (first incomplete, or the one the user advanced to).
    private var innings: Innings? {
        let sorted = match.innings.sorted { $0.order < $1.order }
        if let id = activeInningsID, let m = sorted.first(where: { $0.id == id }) { return m }
        return sorted.first(where: { !$0.isComplete }) ?? sorted.last
    }

    var body: some View {
        Group {
            // Calibration is inline rather than a sheet, so it can't be dropped by iOS
            // when requested while another presentation is in flight.
            if showingCalibration {
                CaptureCalibrationPanel(rig: rig, stumpBox: $stumpBox) {
                    calibrated = true
                    showingCalibration = false
                }
            } else if let innings {
                content(for: innings)
            } else {
                ContentUnavailableView("No innings", systemImage: "exclamationmark.triangle")
            }
        }
        .background(Color(.systemGroupedBackground))
        .navigationTitle(showingCalibration ? "Calibrate" : "Scoring")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .primaryAction) {
                Menu {
                    Button { showingSettings = true } label: { Label("Recording Settings", systemImage: "gearshape") }
                    Button { showingCalibration = true } label: { Label("Calibrate Stumps", systemImage: "viewfinder") }
                    if canEditBatters {
                        Button { showingRetire = true } label: { Label("Retire Batter…", systemImage: "cross.case") }
                        Button { showingCorrectBatter = true } label: {
                            Label("Correct Batter…", systemImage: "person.crop.circle.badge.exclamationmark")
                        }
                    }
                    Button(role: .destructive) { finishInnings() } label: { Label("End Innings", systemImage: "flag") }
                    Button(role: .destructive) { endMatch() } label: { Label("End Match", systemImage: "flag.checkered") }
                } label: { Image(systemName: "ellipsis.circle") }
            }
        }
        .onAppear(perform: setup)
        .onDisappear { rig.end() }
        .onReceive(NotificationCenter.default.publisher(for: .newClipSaved)) { handleClipSaved($0) }
        .onChange(of: mode) { _, _ in applyCaptureState() }
        .onChange(of: selectedBowlerID) { _, _ in applyCaptureState() }
        .onChange(of: showingEntry) { _, _ in applyCaptureState() }
        .onChange(of: rig.writer.isCoolingDown) { _, _ in applyCaptureState() }
        .onChange(of: isManuallyPaused) { _, _ in applyCaptureState() }
        .onChange(of: showingCalibration) { _, _ in applyCaptureState() }
        .onChange(of: showingSettings) { _, open in
            if !open {
                rig.applySettings()
                match.captureSettings = .current
            }
        }
        .sheet(isPresented: $showingSettings) { RecordingSettingsSheet() }
        .sheet(isPresented: $showingBowlerPicker) { bowlerPickerSheet }
        .sheet(isPresented: $showingRetire) { retireSheet }
        .sheet(isPresented: $showingCorrectBatter) { correctBatterSheet }
        .sheet(isPresented: $showingEntry) { entrySheet }
        .navigationDestination(isPresented: $showingCommentary) { CommentaryView(match: match) }
    }

    // MARK: - Content per phase

    @ViewBuilder
    private func content(for innings: Innings) -> some View {
        let state = MatchScoring.state(for: innings, in: match)
        ScrollView {
            VStack(spacing: 14) {
                miniScoreboard(innings, state: state)
                switch phase(innings, state) {
                case .selectOpeners:
                    OpenerSelectionView(order: MatchScoring.battingOrder(for: innings, in: match),
                                        lookup: lookup) { striker, nonStriker in
                        innings.openerStrikerID = striker
                        innings.openerNonStrikerID = nonStriker
                        presentBowlerPicker(innings)
                    }
                case .selectBowler:
                    bowlerPrompt(innings, state: state)
                case .scoring:
                    previewStrip
                    scoringControls(innings, state: state)
                case .inningsOver:
                    inningsOverPanel(innings)
                case .inningsBreak:
                    inningsBreakPanel(innings)
                case .matchOver:
                    matchOverPanel(innings, state: state)
                }
            }
            .padding()
        }
    }

    private enum Phase { case selectOpeners, selectBowler, scoring, inningsOver, inningsBreak, matchOver }

    private func phase(_ innings: Innings, _ state: InningsState) -> Phase {
        if innings.isComplete { return innings.order == 1 ? .inningsBreak : .matchOver }
        if state.isInningsComplete { return .inningsOver }
        if MatchScoring.needsOpeners(innings) { return .selectOpeners }
        if selectedBowlerID == nil { return .selectBowler }
        return .scoring
    }

    // MARK: - Mini scoreboard

    private func miniScoreboard(_ innings: Innings, state: InningsState) -> some View {
        MiniScoreboard(match: match, innings: innings, state: state,
                       target: MatchScoring.target(for: innings, in: match),
                       selectedBowlerID: selectedBowlerID, lastBowlerID: lastBowlerID(innings),
                       battingLines: StatsBuilder.batting(from: innings.orderedDeliveries),
                       bowlingLines: StatsBuilder.bowling(from: innings.orderedDeliveries),
                       lookup: lookup)
    }

    // MARK: - Preview strip (auto shows camera, manual shows only the switch)

    private var previewStrip: some View {
        Group {
            if mode == .manual {
                HStack(alignment: .top, spacing: 12) {
                    verticalModeSwitch.frame(width: 92)
                    Label("Manual scoring — tap Add Ball for each delivery.", systemImage: "hand.tap")
                        .font(.caption).foregroundStyle(.secondary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(.top, 6)
                }
            } else {
                // The CNN input preview is the main feature: give it the full remaining
                // width, with the live status text overlaid ON it so what's happening
                // (Watching / Recording / Cooldown / Paused / Starting) is unmistakable.
                HStack(alignment: .top, spacing: 12) {
                    CapturePreview(rig: rig, stumpBox: stumpBox,
                                   status: rig.status(paused: isManuallyPaused,
                                                      waitingFor: selectedBowlerID == nil
                                                        ? "Select a bowler\nto start detection" : nil),
                                   onTap: { showingCalibration = true })

                    VStack(spacing: 10) {
                        verticalModeSwitch
                        CapturePauseButton(isPaused: $isManuallyPaused)
                        Spacer(minLength: 0)
                        if pendingClipFilename != nil {
                            VStack(spacing: 4) {
                                Image(systemName: "film.fill").foregroundStyle(.green)
                                Text("Clip ready").font(.caption2).bold()
                                Button { deletePendingClip() } label: {
                                    Image(systemName: "xmark.circle.fill")
                                        .font(.caption).foregroundStyle(.secondary)
                                }
                            }
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 6)
                            .background(.green.opacity(0.12), in: RoundedRectangle(cornerRadius: 8))
                        }
                    }
                    .frame(width: 92)
                }
            }
        }
        .padding(12)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16))
    }

    /// Auto/Manual as stacked vertical segments so the preview keeps the width.
    private var verticalModeSwitch: some View {
        VStack(spacing: 6) {
            ForEach(ScoringMode.allCases, id: \.self) { m in
                Button { mode = m } label: {
                    Text(m.rawValue)
                        .font(.caption.weight(.semibold))
                        .frame(maxWidth: .infinity, minHeight: 32)
                }
                .buttonStyle(.plain)
                .background(mode == m ? AnyShapeStyle(Color.accentColor) : AnyShapeStyle(.quaternary),
                            in: RoundedRectangle(cornerRadius: 8))
                .foregroundStyle(mode == m ? AnyShapeStyle(.white) : AnyShapeStyle(.primary))
            }
        }
    }

    // MARK: - Scoring controls (Add Ball + equal buttons + this-over strip)

    private func scoringControls(_ innings: Innings, state: InningsState) -> some View {
        VStack(spacing: 12) {
            Button {
                // A ball added by hand is a delivery the camera missed (when it was watching).
                Telemetry.shared.event("manual_ball", captureReason)
                pendingClipFilename = nil
                showingEntry = true
            } label: {
                Label("Add Ball", systemImage: "plus.circle.fill")
                    .font(.title3.bold()).frame(maxWidth: .infinity, minHeight: 54)
            }
            .buttonStyle(.borderedProminent)

            HStack(spacing: 10) {
                equalButton("Undo", systemImage: "arrow.uturn.backward", role: .destructive) { undoLast(innings) }
                    .disabled(innings.deliveries.isEmpty)
                equalButton("Strike", systemImage: "arrow.left.arrow.right") { swapStrike(innings) }
                    .disabled(innings.deliveries.isEmpty || MatchScoring.isBattingAlone(state))
                equalButton("Bowler", systemImage: "cricket.ball") { showingBowlerPicker = true }
            }

            thisOverStrip(innings, state: state)
        }
    }

    private func equalButton(_ title: String, systemImage: String,
                             role: ButtonRole? = nil, action: @escaping () -> Void) -> some View {
        Button(role: role, action: action) {
            VStack(spacing: 3) {
                Image(systemName: systemImage).font(.body)
                Text(title).font(.caption)
            }
            .frame(maxWidth: .infinity, minHeight: 48)
        }
        .buttonStyle(.bordered)
    }

    private func thisOverStrip(_ innings: Innings, state: InningsState) -> some View {
        let overNo = state.nextOverNumber
        let balls = innings.orderedDeliveries.filter { $0.overNumber == overNo }
        return Button { showingCommentary = true } label: {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text("This Over \(overNo + 1)").font(.caption).foregroundStyle(.secondary)
                    Spacer(minLength: 0)
                    Image(systemName: "list.bullet").font(.caption2).foregroundStyle(.tertiary)
                }
                if balls.isEmpty {
                    Text("—").font(.headline).foregroundStyle(.tertiary)
                } else {
                    FlowLayout(spacing: 8) {
                        ForEach(balls) { ball in
                            Text(DeliveryFormatting.badge(ball))
                                .font(.headline.bold()).monospacedDigit()
                                .frame(minWidth: 38, minHeight: 38)
                                .background(DeliveryFormatting.kind(ball).color, in: Circle())
                                .foregroundStyle(.white)
                        }
                    }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(12)
            .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14))
        }
        .buttonStyle(.plain)
    }

    // MARK: - Phase panels

    private func bowlerPrompt(_ innings: Innings, state: InningsState) -> some View {
        VStack(spacing: 12) {
            Text(state.oversCompleted == 0 && state.ballsThisOver == 0
                 ? "Select the opening bowler."
                 : "Over complete. Select the next bowler.")
                .multilineTextAlignment(.center).foregroundStyle(.secondary)
            Button { showingBowlerPicker = true } label: {
                Label("Select Bowler", systemImage: "cricket.ball").frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent).controlSize(.large)
            if !innings.deliveries.isEmpty {
                Button(role: .destructive) { undoLast(innings) } label: {
                    Label("Undo Last Ball", systemImage: "arrow.uturn.backward").frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
            }
        }
        .padding().frame(maxWidth: .infinity)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16))
    }

    private func inningsOverPanel(_ innings: Innings) -> some View {
        VStack(spacing: 12) {
            Image(systemName: "flag.checkered").font(.largeTitle)
            Text(innings.order == 1 ? "Innings complete." : "Chase complete.")
                .font(.headline)
            HStack(spacing: 12) {
                Button(role: .destructive) { undoLast(innings) } label: {
                    Label("Undo", systemImage: "arrow.uturn.backward").frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                Button { finishInnings() } label: {
                    Label("Finish", systemImage: "checkmark").frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
            }
        }
        .padding().frame(maxWidth: .infinity)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16))
    }

    private func inningsBreakPanel(_ innings: Innings) -> some View {
        VStack(spacing: 12) {
            Text("Innings Break").font(.headline)
            Text("First innings done. Start the chase when ready.")
                .font(.caption).foregroundStyle(.secondary).multilineTextAlignment(.center)
            Button { startNextInnings() } label: {
                Label("Start Next Innings", systemImage: "play.fill").frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent).controlSize(.large)
        }
        .padding().frame(maxWidth: .infinity)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16))
    }

    private func matchOverPanel(_ innings: Innings, state: InningsState) -> some View {
        VStack(spacing: 12) {
            Image(systemName: "trophy.fill").font(.largeTitle).foregroundStyle(.orange)
            Text("Match complete.").font(.headline)
            Button("Done") { dismiss() }.buttonStyle(.borderedProminent)
        }
        .padding().frame(maxWidth: .infinity)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16))
    }

    // MARK: - Sheets

    private var bowlerPickerSheet: some View {
        let current = innings
        let choice = current.map { MatchScoring.bowlerChoice(for: $0, in: match, excluding: lastBowlerID($0)) }
        let canUndo = current?.deliveries.isEmpty == false
        return BowlerPickerSheet(
            bowlerIDs: choice?.ids ?? [], lookup: lookup, current: selectedBowlerID, note: choice?.note,
            onSelect: { selectedBowlerID = $0 },
            onUndo: canUndo ? { if let i = current { undoLast(i) } } : nil)
    }

    @ViewBuilder
    private var entrySheet: some View {
        if let innings {
            let state = MatchScoring.state(for: innings, in: match)
            let order = MatchScoring.battingOrder(for: innings, in: match)
            let available = MatchScoring.availableBatters(for: innings, in: match)
            let lastBall = state.ballsThisOver == match.ballsPerOver - 1
            let alone = MatchScoring.isBattingAlone(state)
            ScoringEntryView(
                pendingClipFilename: pendingClipFilename,
                bowlerName: lookup.name(selectedBowlerID),
                strikerID: state.strikerID ?? order.first ?? UUID(),
                nonStrikerID: state.nonStrikerID ?? state.strikerID ?? UUID(),
                strikerName: lookup.name(state.strikerID),
                nonStrikerName: alone ? "—" : lookup.name(state.nonStrikerID),
                fieldingSideIDs: MatchScoring.bowlingOrder(for: innings, in: match),
                availableBatters: available,
                isLastBallOfOver: lastBall,
                lookup: lookup,
                lastManStands: match.lastManStands,
                battingAlone: alone,
                onCommit: { input in commit(input, into: innings) },
                onDiscardClip: { deletePendingClip() })
        }
    }

    /// Batters can be retired / corrected once the innings has openers and is still live.
    private var canEditBatters: Bool {
        guard let innings, !innings.isComplete, !MatchScoring.needsOpeners(innings) else { return false }
        return !MatchScoring.state(for: innings, in: match).isInningsComplete
    }

    @ViewBuilder
    private var retireSheet: some View {
        if let innings, let striker = MatchScoring.state(for: innings, in: match).strikerID {
            let state = MatchScoring.state(for: innings, in: match)
            RetireBatterSheet(strikerID: striker, nonStrikerID: state.nonStrikerID,
                              availableBatters: MatchScoring.availableBatters(for: innings, in: match),
                              lastManStands: match.lastManStands, lookup: lookup) { input in
                commitRetirement(input, into: innings)
            }
        }
    }

    @ViewBuilder
    private var correctBatterSheet: some View {
        if let innings, let striker = MatchScoring.state(for: innings, in: match).strikerID {
            let state = MatchScoring.state(for: innings, in: match)
            let appeared = MatchScoring.appearedBatters(for: innings, in: match)
            CorrectBatterSheet(strikerID: striker, nonStrikerID: state.nonStrikerID,
                               candidates: MatchScoring.battingOrder(for: innings, in: match)
                                   .filter { !appeared.contains($0) },
                               lookup: lookup) { wrong, right in
                MatchScoring.replaceBatter(wrong, with: right, in: innings)
                MatchScoring.refreshCommentary(innings, lookup: lookup)
            }
        }
    }

    // MARK: - Lifecycle

    private func setup() {
        rig.begin(telemetryKind: "match", label: "\(match.teamAName) v \(match.teamBName)")
        match.captureSettings = .current
        if let innings {
            let s = MatchScoring.state(for: innings, in: match)
            if s.ballsThisOver > 0 { selectedBowlerID = currentOverBowlerID(innings) }
        }
        if !calibrated { showingCalibration = true }
        applyCaptureState()
    }

    /// Whether we should actively capture: only in auto mode, with a bowler chosen, the
    /// innings live, no ball-entry sheet up, not in cooldown, and not manually paused.
    private var captureReason: String {
        let live = innings.map { !MatchScoring.state(for: $0, in: match).isInningsComplete } ?? false
        if !live { return "innings-over" }
        if mode != .auto { return "manual-mode" }
        if isManuallyPaused { return "paused" }
        if selectedBowlerID == nil { return "no-bowler" }
        if showingEntry { return "entry-sheet" }
        if rig.writer.isCoolingDown { return "cooldown" }
        return "watching"
    }

    /// Camera + model run only while watching for a delivery (see CaptureRig.apply).
    private func applyCaptureState() {
        let reason = captureReason
        // Through the cooldown the preview stays live; only detection waits.
        rig.apply(capture: reason == "watching", calibrating: showingCalibration,
                  live: reason == "cooldown", reason: reason)
    }

    private func presentBowlerPicker(_ innings: Innings) {
        selectedBowlerID = nil
        if !MatchScoring.eligibleBowlers(for: innings, in: match, excluding: lastBowlerID(innings)).isEmpty {
            showingBowlerPicker = true
        }
    }

    // MARK: - Clip handling

    private func handleClipSaved(_ note: Notification) {
        let live = innings.map { !MatchScoring.state(for: $0, in: match).isInningsComplete } ?? false
        guard mode == .auto, selectedBowlerID != nil, live, !showingEntry else { return }
        guard let url = note.object as? URL else { return }
        pendingClipFilename = url.lastPathComponent
        showingEntry = true
    }

    private func deletePendingClip() {
        guard let name = pendingClipFilename else { return }
        // Not a delivery: kept as a training example rather than deleted.
        TrainingClips.keep(ClipStore.url(forClip: name), as: .notBall, move: true)
        pendingClipFilename = nil
        Telemetry.shared.count(.clipDiscarded)
        Telemetry.shared.event("clip_discarded", "match")
    }

    // MARK: - Commit / undo / swap

    private func commit(_ input: BallInput, into innings: Innings) {
        guard let bowlerID = selectedBowlerID else { return }
        let s = MatchScoring.state(for: innings, in: match)
        guard let strikerID = s.strikerID else { return }
        // Batting alone (last man stands): the striker stands in as the non-striker.
        let nonStrikerID = s.nonStrikerID ?? strikerID
        let rules = MatchScoring.rules(for: match, innings: innings)
        let r = ScoringEngine.resolve(extra: input.extra, padRuns: input.padRuns, rules: rules)
        let commentary = ScoringEngine.commentary(
            bowler: lookup.name(bowlerID), striker: lookup.name(strikerID),
            input: input, resolved: r,
            dismissedName: input.dismissedPlayerID.map { lookup.name($0) },
            fielderName: input.fielderID.map { lookup.name($0) })

        let delivery = Delivery(
            sequence: innings.deliveries.count,
            overNumber: s.nextOverNumber, ballInOver: s.nextBallInOver,
            strikerID: strikerID, nonStrikerID: nonStrikerID, bowlerID: bowlerID,
            runsOffBat: r.runsOffBat, extraType: input.extra, extraRuns: r.extraRuns,
            physicalRuns: r.physicalRuns, bowlerChargedRuns: r.bowlerChargedRuns,
            isLegalDelivery: r.isLegal, facedByBatsman: r.faced,
            isWicket: input.isWicket, dismissalType: input.dismissal,
            dismissedPlayerID: input.dismissedPlayerID, fielderID: input.fielderID,
            newBatterID: input.newBatterID,
            strikerAfterID: input.strikerAfterID, nonStrikerAfterID: input.nonStrikerAfterID,
            clipFilename: pendingClipFilename, commentary: commentary,
            highlightTags: ScoringEngine.highlightTags(for: input))
        context.insert(delivery)
        innings.deliveries.append(delivery)
        pendingClipFilename = nil

        let newState = MatchScoring.state(for: innings, in: match)
        if newState.justCompletedOver && !newState.isInningsComplete {
            HighlightBuilder.shared.buildInningsReel(match: match, innings: innings, lookup: lookup)
            presentBowlerPicker(innings)
        }
        applyCaptureState()
    }

    /// A retirement is recorded as a non-bowled delivery so it replays (and undoes) like
    /// any other event; it's excluded from bowling figures and over quotas.
    private func commitRetirement(_ input: RetirementInput, into innings: Innings) {
        let s = MatchScoring.state(for: innings, in: match)
        guard let strikerID = s.strikerID else { return }
        let bowler = selectedBowlerID ?? lastBowlerID(innings)
            ?? MatchScoring.bowlingOrder(for: innings, in: match).first ?? UUID()
        let delivery = Delivery(
            sequence: innings.deliveries.count,
            overNumber: s.nextOverNumber, ballInOver: s.nextBallInOver,
            strikerID: strikerID, nonStrikerID: s.nonStrikerID ?? strikerID, bowlerID: bowler,
            isLegalDelivery: false, facedByBatsman: false,
            isWicket: input.kind == .retiredOut, dismissalType: input.kind,
            dismissedPlayerID: input.batterID, newBatterID: input.replacementID,
            strikerAfterID: input.strikerAfterID, nonStrikerAfterID: input.nonStrikerAfterID,
            commentary: "\(lookup.name(input.batterID)) \(input.kind.displayName.lowercased())"
                + (input.replacementID.map { ", \(lookup.name($0)) comes in." } ?? "."))
        context.insert(delivery)
        innings.deliveries.append(delivery)
        applyCaptureState()
    }

    private func undoLast(_ innings: Innings) {
        guard let last = innings.orderedDeliveries.last else { return }
        if let clip = last.clipFilename {
            try? FileManager.default.removeItem(at: ClipStore.url(forClip: clip))
        }
        context.delete(last)
        // Recompute from the explicit remaining list — context.delete isn't reflected on the
        // relationship synchronously.
        let remaining = innings.orderedDeliveries.filter { $0.id != last.id }
        let s = MatchScoring.state(for: innings, in: match, deliveries: remaining)
        if s.ballsThisOver > 0, let prev = remaining.last(where: { !$0.isRetirement }) {
            // Mid-over: keep bowling with the current over's bowler.
            selectedBowlerID = prev.bowlerID
            showingBowlerPicker = false
        } else {
            // Over boundary (or innings start): a new bowler is needed. Pop the list when an
            // over remains, keeping the undo chain reachable from the sheet.
            selectedBowlerID = nil
            showingBowlerPicker = !remaining.isEmpty
        }
        applyCaptureState()
    }

    private func swapStrike(_ innings: Innings) {
        guard let last = innings.orderedDeliveries.last else { return }
        let s = MatchScoring.state(for: innings, in: match)
        guard s.nonStrikerID != nil else { return }   // batting alone: nothing to swap
        last.strikerAfterID = s.nonStrikerID
        last.nonStrikerAfterID = s.strikerID
    }

    // MARK: - Innings / match completion

    private func finishInnings() {
        guard let innings else { return }
        innings.isComplete = true
        activeInningsID = innings.id   // stay on this innings for the break / result panel
        if innings.order == 1 { ensureSecondInnings() } else { match.status = .completed }
        applyCaptureState()
    }

    private func startNextInnings() {
        ensureSecondInnings()
        if let second = match.innings.first(where: { $0.order == 2 }) {
            activeInningsID = second.id
            selectedBowlerID = nil
            pendingClipFilename = nil
            isManuallyPaused = false
            applyCaptureState()
        }
    }

    private func endMatch() {
        if let innings { innings.isComplete = true; activeInningsID = innings.id }
        match.status = .completed
        applyCaptureState()
    }

    private func ensureSecondInnings() {
        guard !match.innings.contains(where: { $0.order == 2 }), let innings else { return }
        let second = Innings(order: 2, battingTeamIsA: !innings.battingTeamIsA)
        context.insert(second)
        second.match = match
    }

    // MARK: - Derived bowlers

    private func currentOverBowlerID(_ innings: Innings) -> UUID? {
        let over = MatchScoring.state(for: innings, in: match).nextOverNumber
        return innings.orderedDeliveries.last(where: { $0.overNumber == over && !$0.isRetirement })?.bowlerID
    }

    private func lastBowlerID(_ innings: Innings) -> UUID? {
        let over = MatchScoring.state(for: innings, in: match).nextOverNumber
        return innings.orderedDeliveries.last(where: { $0.overNumber < over && !$0.isRetirement })?.bowlerID
    }
}

// MARK: - Opener selection

private struct OpenerSelectionView: View {
    let order: [UUID]
    let lookup: PlayerLookup
    var onConfirm: (_ striker: UUID, _ nonStriker: UUID) -> Void

    @State private var striker: UUID?
    @State private var nonStriker: UUID?

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Opening Batters").font(.headline)
            picker("On strike", selection: $striker, exclude: nonStriker)
            picker("Non-striker", selection: $nonStriker, exclude: striker)
            Button {
                if let s = striker, let n = nonStriker { onConfirm(s, n) }
            } label: {
                Label("Confirm & Select Bowler", systemImage: "arrow.right").frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent).controlSize(.large)
            .disabled(striker == nil || nonStriker == nil || striker == nonStriker)
        }
        .padding().frame(maxWidth: .infinity, alignment: .leading)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16))
        .onAppear {
            if striker == nil { striker = order.first }
            if nonStriker == nil { nonStriker = order.count > 1 ? order[1] : nil }
        }
    }

    private func picker(_ title: String, selection: Binding<UUID?>, exclude: UUID?) -> some View {
        HStack {
            Text(title).foregroundStyle(.secondary)
            Spacer()
            Picker(title, selection: selection) {
                Text("Select").tag(UUID?.none)
                ForEach(order.filter { $0 != exclude }, id: \.self) { id in
                    Text(lookup.name(id)).tag(UUID?.some(id))
                }
            }
            .labelsHidden()
        }
    }
}

// MARK: - Flow layout for the this-over strip

struct FlowLayout: Layout {
    var spacing: CGFloat = 8

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let maxWidth = proposal.width ?? .infinity
        var x: CGFloat = 0, y: CGFloat = 0, rowHeight: CGFloat = 0
        for sub in subviews {
            let size = sub.sizeThatFits(.unspecified)
            if x + size.width > maxWidth && x > 0 {
                x = 0; y += rowHeight + spacing; rowHeight = 0
            }
            x += size.width + spacing
            rowHeight = max(rowHeight, size.height)
        }
        return CGSize(width: proposal.width ?? x, height: y + rowHeight)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var x = bounds.minX, y = bounds.minY, rowHeight: CGFloat = 0
        for sub in subviews {
            let size = sub.sizeThatFits(.unspecified)
            if x + size.width > bounds.maxX && x > bounds.minX {
                x = bounds.minX; y += rowHeight + spacing; rowHeight = 0
            }
            sub.place(at: CGPoint(x: x, y: y), proposal: ProposedViewSize(size))
            x += size.width + spacing
            rowHeight = max(rowHeight, size.height)
        }
    }
}
