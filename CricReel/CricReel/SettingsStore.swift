//
//  SettingsStore.swift
//  CricReel
//
//  Persisted recording + detection settings (UserDefaults), shared across the app.
//

import SwiftUI
import Combine

enum AppAppearance: String, CaseIterable, Identifiable {
    case system, light, dark
    var id: String { rawValue }
    var label: String {
        switch self {
        case .system: return "System"
        case .light:  return "Light"
        case .dark:   return "Dark"
        }
    }
    var colorScheme: ColorScheme? {
        switch self {
        case .system: return nil
        case .light:  return .light
        case .dark:   return .dark
        }
    }
}

final class SettingsStore: ObservableObject {
    static let shared = SettingsStore()

    @Published var appearance: AppAppearance { didSet { persist() } }
    @Published var resolution: VideoResolution { didSet { persist() } }
    @Published var frameRate: FrameRateOption { didSet { persist() } }
    /// Compression when clips are saved (HEVC).
    @Published var videoQuality: VideoQuality { didSet { persist() } }
    /// Longest exposure per frame (motion blur).
    @Published var shutter: ShutterSpeed { didSet { persist() } }
    @Published var preTriggerDuration: Double { didSet { persist() } }
    @Published var postTriggerDuration: Double { didSet { persist() } }
    @Published var cooldownDuration: Double { didSet { persist() } }
    /// Record microphone sound with each clip.
    @Published var recordAudio: Bool { didSet { persist() } }

    // Detection tuning
    @Published var scoreThreshold: Double { didSet { persist() } }
    @Published var windowSize: Int { didSet { persist() } }
    @Published var requiredActionCount: Int { didSet { persist() } }
    /// Nets: save a clip when detection comes one frame short of a trigger, to review as
    /// a possible missed ball (and to train the model).
    @Published var keepNearMisses: Bool { didSet { persist() } }

    /// Seconds into each highlight clip before the result (badge + score change)
    /// appears. Capped at 1s before the clip ends when burned in.
    @Published var overlayRevealDelay: Double { didSet { persist() } }

    /// Save every finished highlight reel to the Photos library.
    @Published var autoSaveReelsToPhotos: Bool { didSet { persist() } }
    /// Replays zoom in on the bowler, then follow to the batter (ClipZoom).
    @Published var followBallZoom: Bool { didSet { persist() } }
    /// How the replay zoom moves (ZoomStyle).
    @Published var zoomStyle: ZoomStyle { didSet { persist() } }
    /// Replay zoom on the bowler at release, and on the batter after (× of the frame).
    @Published var zoomBowler: Double { didSet { persist() } }
    @Published var zoomBatter: Double { didSet { persist() } }
    /// Seconds before release the zoom starts (the move to the batter takes as long again).
    @Published var zoomLead: Double { didSet { persist() } }
    /// Dev mode: log battery/thermal/CPU during Score Live and Nets (Settings → Developer).
    @Published var recordTelemetry: Bool { didSet { persist() } }

    // Cloud backup (Settings → Google Drive).
    /// Developer override of the Google OAuth client ID, for builds without one in
    /// Info.plist (`CricReelGoogleClientID`). Users never need this.
    @Published var cloudClientID: String { didSet { persist() } }
    /// Upload and rename clips automatically (otherwise only on "Sync Now").
    @Published var cloudAutoSync: Bool { didSet { persist() } }
    /// Upload clips over Wi‑Fi only.
    @Published var cloudWiFiOnly: Bool { didSet { persist() } }

    private let d = UserDefaults.standard

    private init() {
        appearance = AppAppearance(rawValue: d.string(forKey: "appearance") ?? "") ?? .system
        resolution = VideoResolution(rawValue: d.string(forKey: "res") ?? "") ?? .hd1080
        frameRate = FrameRateOption(rawValue: d.string(forKey: "fps") ?? "") ?? .fps30
        videoQuality = VideoQuality(rawValue: d.string(forKey: "quality") ?? "") ?? .standard
        shutter = ShutterSpeed(rawValue: d.string(forKey: "shutter") ?? "") ?? .fast
        preTriggerDuration = d.object(forKey: "pre") as? Double ?? 1.0
        postTriggerDuration = d.object(forKey: "post") as? Double ?? 2.0
        cooldownDuration = d.object(forKey: "cool") as? Double ?? 2.0
        recordAudio = d.object(forKey: "audio") as? Bool ?? true
        // 0.4 since 2026-10: at 0.5 round-the-wicket bowlers were missed (replay of a match).
        // A threshold still at the old 0.5 default moves to 0.4 once; any other value is kept.
        var threshold = d.object(forKey: "thr") as? Double ?? 0.4
        if !d.bool(forKey: "thrMigrated04") {
            if abs(threshold - 0.5) < 0.001 {
                threshold = 0.4
                d.set(threshold, forKey: "thr")
            }
            d.set(true, forKey: "thrMigrated04")
        }
        scoreThreshold = threshold
        windowSize = d.object(forKey: "win") as? Int ?? 8
        requiredActionCount = d.object(forKey: "req") as? Int ?? 4
        keepNearMisses = d.object(forKey: "keepNearMisses") as? Bool ?? true
        overlayRevealDelay = d.object(forKey: "overlayDelay") as? Double ?? 1.0
        autoSaveReelsToPhotos = d.object(forKey: "autoSaveReels") as? Bool ?? false
        followBallZoom = d.object(forKey: "followBallZoom") as? Bool ?? true
        // Calmer defaults since 2026-12 (was 1.4× / 3× / 0.5 s): values still at the old
        // defaults move to the new ones once; anything the user chose is kept.
        var zb = d.object(forKey: "zoomBowler") as? Double ?? 1.3
        var zt = d.object(forKey: "zoomBatter") as? Double ?? 2.5
        var zl = d.object(forKey: "zoomLead") as? Double ?? 0.8
        if !d.bool(forKey: "zoomCalmMigrated") {
            if abs(zb - 1.4) < 0.001 { zb = 1.3 }
            if abs(zt - 3.0) < 0.001 { zt = 2.5 }
            if abs(zl - 0.5) < 0.001 { zl = 0.8 }
            d.set(true, forKey: "zoomCalmMigrated")
        }
        // Smooth camera since 2026-12-18: batter zoom default 2.5× → 1.8× (sharper, calmer).
        if !d.bool(forKey: "zoomSmoothMigrated") {
            if abs(zt - 2.5) < 0.001 { zt = 1.8 }
            d.set(true, forKey: "zoomSmoothMigrated")
        }
        zoomStyle = ZoomStyle(rawValue: d.string(forKey: "zoomStyle") ?? "") ?? .follow
        zoomBowler = zb
        zoomBatter = zt
        zoomLead = zl
        recordTelemetry = d.object(forKey: "telemetry") as? Bool ?? true
        cloudClientID = d.string(forKey: "cloudClientID") ?? ""
        cloudAutoSync = d.object(forKey: "cloudAutoSync") as? Bool ?? true
        cloudWiFiOnly = d.object(forKey: "cloudWiFiOnly") as? Bool ?? true
    }

    private func persist() {
        d.set(appearance.rawValue, forKey: "appearance")
        d.set(resolution.rawValue, forKey: "res")
        d.set(frameRate.rawValue, forKey: "fps")
        d.set(videoQuality.rawValue, forKey: "quality")
        d.set(shutter.rawValue, forKey: "shutter")
        d.set(preTriggerDuration, forKey: "pre")
        d.set(postTriggerDuration, forKey: "post")
        d.set(cooldownDuration, forKey: "cool")
        d.set(recordAudio, forKey: "audio")
        d.set(scoreThreshold, forKey: "thr")
        d.set(windowSize, forKey: "win")
        d.set(requiredActionCount, forKey: "req")
        d.set(keepNearMisses, forKey: "keepNearMisses")
        d.set(overlayRevealDelay, forKey: "overlayDelay")
        d.set(autoSaveReelsToPhotos, forKey: "autoSaveReels")
        d.set(followBallZoom, forKey: "followBallZoom")
        d.set(zoomStyle.rawValue, forKey: "zoomStyle")
        d.set(zoomBowler, forKey: "zoomBowler")
        d.set(zoomBatter, forKey: "zoomBatter")
        d.set(zoomLead, forKey: "zoomLead")
        d.set(recordTelemetry, forKey: "telemetry")
        d.set(cloudClientID, forKey: "cloudClientID")
        d.set(cloudAutoSync, forKey: "cloudAutoSync")
        d.set(cloudWiFiOnly, forKey: "cloudWiFiOnly")
    }

    /// Google OAuth client ID built into the app, if any.
    static var builtInCloudClientID: String {
        ((Bundle.main.object(forInfoDictionaryKey: "CricReelGoogleClientID") as? String) ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// The client ID sign-in uses: the built-in one, else the developer override.
    var effectiveCloudClientID: String {
        let builtIn = Self.builtInCloudClientID
        return builtIn.isEmpty ? cloudClientID : builtIn
    }

    var recordingConfiguration: RecordingConfiguration {
        RecordingConfiguration(
            resolution: resolution,
            frameRate: frameRate,
            quality: videoQuality,
            shutter: shutter,
            preTriggerDuration: preTriggerDuration,
            postTriggerDuration: postTriggerDuration,
            cooldownDuration: cooldownDuration)
    }
}

/// The recording and detection settings a session (and each clip) was captured with, so
/// replays and later analysis know them even after the settings change.
struct CaptureSettings: Codable, Equatable {
    var resolution: String
    var frameRate: String
    /// "Standard" etc.; nil for clips saved before HEVC (H.264 then).
    var quality: String? = nil
    /// "1/500" etc.; nil for sessions before the shutter cap (camera auto).
    var shutter: String? = nil
    var preTrigger: Double
    var postTrigger: Double
    var cooldown: Double
    var recordAudio: Bool
    var scoreThreshold: Double
    var windowSize: Int
    var requiredActionCount: Int
    var model: String

    /// What sessions recorded before settings were saved are assumed to have used.
    static let assumed = CaptureSettings(resolution: VideoResolution.hd1080.rawValue,
                                         frameRate: FrameRateOption.fps30.rawValue,
                                         preTrigger: 1.0, postTrigger: 2.0, cooldown: 2.0, recordAudio: true,
                                         scoreThreshold: 0.4, windowSize: 8, requiredActionCount: 4,
                                         model: "unknown")

    @MainActor static var current: CaptureSettings {
        let s = SettingsStore.shared
        return CaptureSettings(resolution: s.resolution.rawValue, frameRate: s.frameRate.rawValue,
                               quality: s.videoQuality.rawValue, shutter: s.shutter.rawValue,
                               preTrigger: s.preTriggerDuration, postTrigger: s.postTriggerDuration,
                               cooldown: s.cooldownDuration, recordAudio: s.recordAudio,
                               scoreThreshold: s.scoreThreshold, windowSize: s.windowSize,
                               requiredActionCount: s.requiredActionCount, model: "fastvit_sa12_s04")
    }

    /// "1080p HD · 30 fps · 1.0 s before + 3.5 s after"
    var summary: String {
        String(format: "%@ · %@ · %.1f s before + %.1f s after", resolution, frameRate, preTrigger, postTrigger)
    }

    /// "Detection 0.40 · 4 of 8 frames · cooldown 2 s · sound on"
    var detail: String {
        String(format: "Detection %.2f · %d of %d frames · cooldown %.0f s · sound %@",
               scoreThreshold, requiredActionCount, windowSize, cooldown, recordAudio ? "on" : "off")
    }

    static func decode(_ data: Data?) -> CaptureSettings? {
        data.flatMap { try? JSONDecoder().decode(CaptureSettings.self, from: $0) }
    }

    var encoded: Data? { try? JSONEncoder().encode(self) }
}
