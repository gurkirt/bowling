//
//  CaptureRig.swift
//  CricReel
//
//  Camera + bowling-action model + clip writer, wired together. Shared by match scoring
//  (ScoringView) and Nets mode so both use the same capture pipeline, stump calibration,
//  status overlay and power rules. Reports into Telemetry.
//
//  Heat guard: an iPhone 14 recording 4K60 for an hour overheats (2026-12-20: "serious"
//  after 3½ min, "critical" for 26 min, a third of the frames dropped, near-misses instead
//  of triggers). When the phone gets hot, recording steps down for the rest of the screen:
//  "serious" → 1080p, "critical" → 1080p 30 fps. Never in the middle of a clip.
//

import SwiftUI
import Combine
import UIKit
import AudioToolbox

final class CaptureRig: ObservableObject {
    let camera = CameraManager()
    let model = ModelProcessor()
    let writer = VideoWriter()

    /// Why capture is currently on or off (for telemetry and debugging).
    private(set) var reason = "idle"
    /// Last request from the screen, re-applied when a clip starts or finishes recording.
    private var lastRequest: (capture: Bool, calibrating: Bool, live: Bool, reason: String)?
    private var bag = Set<AnyCancellable>()

    /// How far recording has stepped down because the phone is hot (see top of file).
    enum HeatStep: Int, Comparable {
        case none, hd, hd30
        static func < (a: HeatStep, b: HeatStep) -> Bool { a.rawValue < b.rawValue }
    }
    @Published private(set) var heatStep = HeatStep.none
    /// The step changed during a clip; apply it when the clip is written.
    private var heatChangePending = false

    /// Where a near-miss clip goes (Nets sets this, with who is batting / bowling); nil
    /// keeps none. At most `nearMissLimit` per screen.
    var nearMissDestination: (() -> URL?)?
    private var nearMissCount = 0
    private let nearMissLimit = 40

    init() {
        // Re-publish the parts' changes so a view observing the rig redraws.
        camera.objectWillChange.sink { [weak self] _ in self?.objectWillChange.send() }.store(in: &bag)
        model.objectWillChange.sink { [weak self] _ in self?.objectWillChange.send() }.store(in: &bag)
        writer.objectWillChange.sink { [weak self] _ in self?.objectWillChange.send() }.store(in: &bag)

        camera.videoWriter = writer
        // No inference while a clip records: the delivery has already been detected, and a
        // second trigger would be ignored anyway. Cooldown follows the clip, so the model
        // stays off until the screen asks to watch again.
        writer.$isRecording.removeDuplicates().dropFirst()
            .receive(on: DispatchQueue.main)
            .sink { [weak self] recording in
                guard let self else { return }
                if !recording && self.heatChangePending {
                    self.heatChangePending = false
                    self.applySettings()
                }
                guard let r = self.lastRequest else { return }
                // A finished clip starts the cooldown, which the screen applies itself; only a
                // failed clip (no cooldown) needs the model switched back on here.
                if !recording && self.writer.isCoolingDown { return }
                self.apply(capture: r.capture, calibrating: r.calibrating, live: r.live, reason: r.reason)
            }
            .store(in: &bag)
        camera.audioHandler = { [weak writer] sampleBuffer in writer?.addAudio(sampleBuffer) }
        // Settings → Record sound: add / remove the microphone, even mid-session.
        SettingsStore.shared.$recordAudio.removeDuplicates()
            .receive(on: DispatchQueue.main)
            .sink { [weak self] on in
                self?.writer.setAudioEnabled(on)
                self?.camera.setAudioEnabled(on)
            }
            .store(in: &bag)
        camera.setFrameHandler { [weak writer, weak model] sampleBuffer in
            Telemetry.shared.count(.frame)
            writer?.addFrame(sampleBuffer)
            model?.processFrame(sampleBuffer)
        }
        model.onTriggerDetected = { [weak writer] scores in
            Telemetry.shared.count(.trigger)
            Telemetry.shared.event("trigger")
            writer?.triggerRecording(scores: scores)
        }
        model.onNearMiss = { [weak self] ago, scores in
            guard let self, SettingsStore.shared.keepNearMisses,
                  self.nearMissCount < self.nearMissLimit, !self.writer.isRecording,
                  let url = self.nearMissDestination?() else { return }
            self.nearMissCount += 1
            Telemetry.shared.event("near_miss_clip", String(format: "after %.2fs", ago))
            self.writer.triggerRecording(scores: scores, nearMiss: url, triggerAgo: ago)
        }
        NotificationCenter.default.publisher(for: ProcessInfo.thermalStateDidChangeNotification)
            .receive(on: DispatchQueue.main)
            .sink { [weak self] _ in self?.checkHeat() }
            .store(in: &bag)
    }

    /// Call when the capture screen appears.
    @MainActor
    func begin(telemetryKind: String, label: String) {
        writer.startCamera()
        heatStep = .none
        heatChangePending = false
        nearMissCount = 0
        checkHeat(applyNow: false)
        applySettings()
        // Deliveries can be minutes apart; the scorer shouldn't have to wake the phone.
        UIApplication.shared.isIdleTimerDisabled = true
        Telemetry.shared.captureState = { [weak self] in self?.telemetryState() ?? .init() }
        Telemetry.shared.begin(kind: telemetryKind, label: label)
        // Hold cloud uploads while recording; they resume when the screen closes.
        CloudSync.shared.captureStarted()
    }

    /// Call when the capture screen goes away.
    @MainActor
    func end() {
        model.isRunning = false
        camera.stopSession()
        UIApplication.shared.isIdleTimerDisabled = false
        Telemetry.shared.end()
        Telemetry.shared.captureState = nil
        CloudSync.shared.captureEnded()
    }

    func applySettings() {
        let settings = SettingsStore.shared
        let cfg = Self.configuration(settings.recordingConfiguration, heat: heatStep)
        camera.updateConfiguration(cfg)
        writer.updateConfiguration(cfg)
        model.scoreThreshold = settings.scoreThreshold
        model.windowSize = settings.windowSize
        model.requiredActionCount = settings.requiredActionCount
    }

    /// Settings stepped down for a hot phone.
    static func configuration(_ cfg: RecordingConfiguration, heat: HeatStep) -> RecordingConfiguration {
        guard heat != .none else { return cfg }
        return RecordingConfiguration(resolution: .hd1080,
                                      frameRate: heat == .hd30 ? .fps30 : cfg.frameRate,
                                      quality: cfg.quality, shutter: cfg.shutter,
                                      preTriggerDuration: cfg.preTriggerDuration,
                                      postTriggerDuration: cfg.postTriggerDuration,
                                      cooldownDuration: cfg.cooldownDuration)
    }

    /// The step for a thermal state and the user's settings; it only ever goes up while a
    /// capture screen is open, so recording doesn't flip back and forth.
    static func heatStep(for state: ProcessInfo.ThermalState, settings cfg: RecordingConfiguration,
                         current: HeatStep) -> HeatStep {
        var wanted = HeatStep.none
        switch state {
        case .serious:  wanted = cfg.resolution == .uhd4k ? .hd : .none
        case .critical: wanted = cfg.resolution == .uhd4k || cfg.frameRate == .fps60 ? .hd30 : .none
        default:        break
        }
        return max(current, wanted)
    }

    private func checkHeat(applyNow: Bool = true) {
        let state = ProcessInfo.processInfo.thermalState
        let step = Self.heatStep(for: state, settings: SettingsStore.shared.recordingConfiguration, current: heatStep)
        guard step != heatStep else { return }
        heatStep = step
        Telemetry.shared.event("heat_step", step == .hd30 ? "1080p 30fps" : "1080p")
        guard applyNow else { return }
        if writer.isRecording { heatChangePending = true } else { applySettings() }
    }

    /// Drive camera + model together. `live` keeps the camera and its preview running with
    /// the model off: through a clip's cooldown, so the screen never goes black and the
    /// pre-trigger buffer is already full when detection comes back. Otherwise the camera
    /// stops whenever we aren't watching for a delivery (pause, entry sheet, …), the biggest
    /// power saving, at the cost of a ~1 s warm-up when capture resumes. While calibrating
    /// the camera runs (the screen needs frames) but the model doesn't.
    func apply(capture: Bool, calibrating: Bool, live: Bool = false, reason: String) {
        lastRequest = (capture, calibrating, live, reason)
        let wasRunning = model.isRunning, oldReason = self.reason
        self.reason = calibrating ? "calibrating" : writer.isRecording && capture ? "recording" : reason
        model.publishesFullFrame = calibrating
        model.publishesPreview = (capture || live) && !calibrating
        let run = capture && !calibrating && !writer.isRecording
        if model.isRunning != run { model.isRunning = run }
        if capture || calibrating || live {
            camera.startSession()   // self-guards if already running
        } else {
            camera.stopSession()    // self-guards if already stopped
        }
        if wasRunning != run || oldReason != self.reason {
            Telemetry.shared.event(run ? "capture_on" : "capture_off", self.reason)
        }
    }

    /// Short confirmation that a delivery was captured — lets a scorer or a net session
    /// know without looking at the phone.
    /// With sound recording on it's vibration only, so the beep doesn't end up in clips.
    func playCaptureFeedback() {
        if !SettingsStore.shared.recordAudio {
            AudioServicesPlaySystemSound(1057)   // short "tink"
        }
        UINotificationFeedbackGenerator().notificationOccurred(.success)
    }

    private func telemetryState() -> Telemetry.CaptureState {
        let s = SettingsStore.shared
        return .init(cameraRunning: camera.isSessionRunning,
                     modelRunning: model.isRunning,
                     coolingDown: writer.isCoolingDown,
                     recording: writer.isRecording,
                     reason: reason,
                     config: "\(s.resolution.rawValue)@\(Int(s.frameRate.value))")
    }
}

// MARK: - Status shown over the live preview

enum CaptureStatus: Equatable {
    case noCamera, waiting(String), paused, cooldown(Int), recording, nearMiss, starting, watching
}

extension CaptureRig {
    /// Status for the preview overlay. `waitingFor` is a reason capture can't start yet
    /// (e.g. "Select a bowler"), checked after camera permission and manual pause.
    func status(paused: Bool, waitingFor: String?) -> CaptureStatus {
        if !camera.isAuthorized { return .noCamera }
        if paused { return .paused }
        if let waitingFor { return .waiting(waitingFor) }
        if writer.isRecording { return writer.isRecordingNearMiss ? .nearMiss : .recording }
        if writer.isCoolingDown { return .cooldown(writer.cooldownRemaining) }
        if writer.isReadyForTrigger { return .watching }
        return .starting
    }
}

/// Live full-frame preview with the stump guide and the capture status written on it.
struct CapturePreview: View {
    @ObservedObject var rig: CaptureRig
    let stumpBox: StumpBox
    let status: CaptureStatus
    var maxHeight: CGFloat = 420
    var onTap: () -> Void = {}

    var body: some View {
        ZStack {
            if let img = rig.model.previewImage {
                Image(uiImage: img).resizable().scaledToFit()
                    .overlay(StumpGuideOverlay(box: stumpBox))
            } else {
                Color.black
            }
            statusOverlay
            warnings
        }
        .aspectRatio(9.0 / 16.0, contentMode: .fit)  // full portrait frame
        .frame(maxWidth: .infinity, maxHeight: maxHeight)
        .clipShape(RoundedRectangle(cornerRadius: 14))
        .overlay(RoundedRectangle(cornerRadius: 14).stroke(.white.opacity(0.15)))
        .contentShape(Rectangle())
        .onTapGesture(perform: onTap)
    }

    @ViewBuilder
    private var statusOverlay: some View {
        switch status {
        case .recording:
            cornerPill("record.circle.fill", "REC", .red)
        case .nearMiss:
            cornerPill("questionmark.circle.fill", "Near miss", .gray)
        case .watching:
            cornerPill("dot.radiowaves.left.and.right", "Watching", .green)
        case .starting:
            centered("hourglass", "Starting camera…", .white.opacity(0.85))
        case .cooldown(let n):
            if rig.model.previewImage != nil {
                cornerPill("hourglass", "Detection back in \(n)s", .orange)
            } else {
                centered("moon.zzz.fill", "Cooldown \(n)s", .white.opacity(0.8))
            }
        case .paused:
            centered("pause.circle.fill", "Paused\nTap Resume to watch", .white.opacity(0.85))
        case .waiting(let text):
            centered("cricket.ball", text, .white.opacity(0.85))
        case .noCamera:
            centered("video.slash.fill", "Camera needed", .white)
        }
    }

    /// Hot phone (top right) and camera moved (bottom; tapping the preview recalibrates).
    private var warnings: some View {
        VStack {
            if rig.heatStep != .none {
                HStack {
                    Spacer()
                    Label(rig.heatStep == .hd30 ? "Hot · 1080p 30" : "Hot · 1080p", systemImage: "thermometer.high")
                        .font(.caption2.weight(.bold))
                        .foregroundStyle(.white)
                        .padding(.horizontal, 9).padding(.vertical, 5)
                        .background(Color.orange.opacity(0.9), in: Capsule())
                }
            }
            Spacer()
            if rig.model.cameraMoved {
                Label("Camera moved · tap to recalibrate", systemImage: "viewfinder")
                    .font(.caption.weight(.bold))
                    .foregroundStyle(.white)
                    .padding(.horizontal, 10).padding(.vertical, 7)
                    .background(Color.red.opacity(0.9), in: Capsule())
            }
        }
        .padding(8)
        .allowsHitTesting(false)
    }

    private func centered(_ icon: String, _ text: String, _ color: Color) -> some View {
        VStack(spacing: 8) {
            Image(systemName: icon).font(.title)
            Text(text).font(.caption.weight(.medium)).multilineTextAlignment(.center)
        }
        .foregroundStyle(color)
        .padding(16)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private func cornerPill(_ icon: String, _ text: String, _ color: Color) -> some View {
        VStack {
            HStack {
                HStack(spacing: 5) {
                    Image(systemName: icon).font(.caption2)
                    Text(text).font(.caption2.weight(.bold))
                }
                .foregroundStyle(.white)
                .padding(.horizontal, 9).padding(.vertical, 5)
                .background(color.opacity(0.9), in: Capsule())
                Spacer()
            }
            Spacer()
        }
        .padding(8)
    }
}

/// Battery pause for the side rail — keeps the screen awake but stops camera + model.
struct CapturePauseButton: View {
    @Binding var isPaused: Bool

    var body: some View {
        Button { isPaused.toggle() } label: {
            VStack(spacing: 4) {
                Image(systemName: isPaused ? "play.fill" : "pause.fill")
                Text(isPaused ? "Resume" : "Pause").font(.caption2.weight(.semibold))
            }
            .frame(maxWidth: .infinity, minHeight: 44)
        }
        .buttonStyle(.plain)
        .background(isPaused ? AnyShapeStyle(Color.green) : AnyShapeStyle(.quaternary),
                    in: RoundedRectangle(cornerRadius: 8))
        .foregroundStyle(isPaused ? AnyShapeStyle(.white) : AnyShapeStyle(.primary))
    }
}

/// Stump calibration wired to a rig, shown inline in the capture screen (not as a sheet,
/// which iOS can drop if requested mid-transition): shows full frames while open and
/// pushes the new box to the model when done.
struct CaptureCalibrationPanel: View {
    @ObservedObject var rig: CaptureRig
    @Binding var stumpBox: StumpBox
    var onDone: () -> Void

    var body: some View {
        StumpCalibrationView(frame: rig.model.fullFramePreview, box: $stumpBox) {
            rig.model.stumpBox = stumpBox
            rig.model.requestAnchor()
            onDone()
        }
    }
}
