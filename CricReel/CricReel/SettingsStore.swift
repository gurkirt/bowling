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
    @Published var preTriggerDuration: Double { didSet { persist() } }
    @Published var postTriggerDuration: Double { didSet { persist() } }
    @Published var cooldownDuration: Double { didSet { persist() } }
    /// Record microphone sound with each clip.
    @Published var recordAudio: Bool { didSet { persist() } }

    // Detection tuning
    @Published var scoreThreshold: Double { didSet { persist() } }
    @Published var windowSize: Int { didSet { persist() } }
    @Published var requiredActionCount: Int { didSet { persist() } }

    /// Seconds into each highlight clip before the result (badge + score change)
    /// appears. Capped at 1s before the clip ends when burned in.
    @Published var overlayRevealDelay: Double { didSet { persist() } }

    /// Save every finished highlight reel to the Photos library.
    @Published var autoSaveReelsToPhotos: Bool { didSet { persist() } }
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
        overlayRevealDelay = d.object(forKey: "overlayDelay") as? Double ?? 1.0
        autoSaveReelsToPhotos = d.object(forKey: "autoSaveReels") as? Bool ?? false
        recordTelemetry = d.object(forKey: "telemetry") as? Bool ?? true
        cloudClientID = d.string(forKey: "cloudClientID") ?? ""
        cloudAutoSync = d.object(forKey: "cloudAutoSync") as? Bool ?? true
        cloudWiFiOnly = d.object(forKey: "cloudWiFiOnly") as? Bool ?? true
    }

    private func persist() {
        d.set(appearance.rawValue, forKey: "appearance")
        d.set(resolution.rawValue, forKey: "res")
        d.set(frameRate.rawValue, forKey: "fps")
        d.set(preTriggerDuration, forKey: "pre")
        d.set(postTriggerDuration, forKey: "post")
        d.set(cooldownDuration, forKey: "cool")
        d.set(recordAudio, forKey: "audio")
        d.set(scoreThreshold, forKey: "thr")
        d.set(windowSize, forKey: "win")
        d.set(requiredActionCount, forKey: "req")
        d.set(overlayRevealDelay, forKey: "overlayDelay")
        d.set(autoSaveReelsToPhotos, forKey: "autoSaveReels")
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
            preTriggerDuration: preTriggerDuration,
            postTriggerDuration: postTriggerDuration,
            cooldownDuration: cooldownDuration)
    }
}
