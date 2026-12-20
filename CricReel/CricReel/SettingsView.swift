//
//  SettingsView.swift
//  CricReel
//
//  Settings, laid out like the iOS Settings app: a summary of what you're recording, then
//  one row per area (icon + current value) opening a focused page.
//

import SwiftUI
import AVFoundation

struct SettingsView: View {
    @ObservedObject var settings = SettingsStore.shared
    @ObservedObject private var cloud = CloudSync.shared

    var body: some View {
        NavigationStack {
            List {
                Section {
                    NavigationLink { RecordingSettingsView() } label: { RecordingSummaryCard() }
                }

                Section {
                    NavigationLink { RecordingSettingsView() } label: {
                        SettingsRow(icon: "video.fill", color: .red, title: "Recording",
                                    value: "\(settings.resolution.shortName) · \(Int(settings.frameRate.value))")
                    }
                    NavigationLink { ReplaySettingsView() } label: {
                        SettingsRow(icon: "play.rectangle.fill", color: .blue, title: "Replay",
                                    value: settings.followBallZoom ? settings.zoomStyle.title : "Full frame")
                    }
                    NavigationLink { HighlightSettingsView() } label: {
                        SettingsRow(icon: "sparkles", color: .pink, title: "Highlights",
                                    value: settings.autoSaveReelsToPhotos ? "Save to Photos" : nil)
                    }
                    NavigationLink { DetectionSettingsView() } label: {
                        SettingsRow(icon: "scope", color: .orange, title: "Detection",
                                    value: String(format: "%.2f", settings.scoreThreshold))
                    }
                }

                Section {
                    NavigationLink { CloudSettingsView() } label: {
                        SettingsRow(icon: "externaldrive.fill.badge.icloud", color: .green, title: "Google Drive",
                                    value: cloud.isSignedIn ? "On" : "Off")
                    }
                    NavigationLink { AppearanceSettingsView() } label: {
                        SettingsRow(icon: "circle.lefthalf.filled", color: .indigo, title: "Appearance",
                                    value: settings.appearance.label)
                    }
                }

                Section {
                    NavigationLink { DeveloperView() } label: {
                        SettingsRow(icon: "hammer.fill", color: .gray, title: "Developer", value: nil)
                    }
                } footer: {
                    Text(appVersion)
                        .frame(maxWidth: .infinity)
                        .padding(.top, 12)
                }
            }
            .navigationTitle("Settings")
        }
    }

    private var appVersion: String {
        let v = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "–"
        let b = Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? "–"
        return "CricReel \(v) (\(b))"
    }
}

// MARK: - Recording

/// Recording page; also opened from the capture screens' menu (wrapped in its own stack).
struct RecordingSettingsView: View {
    @ObservedObject var settings = SettingsStore.shared

    var body: some View {
        Form {
            Section {
                PresetPicker()
                    .listRowInsets(EdgeInsets())
                    .listRowBackground(Color.clear)
            } header: {
                Text("Presets")
            }

            Section {
                LabeledPicker("Resolution", selection: $settings.resolution,
                              options: VideoResolution.allCases, label: \.displayName)
                LabeledPicker("Frame rate", selection: $settings.frameRate,
                              options: FrameRateOption.allCases, label: \.displayName)
                LabeledPicker("Quality", selection: $settings.videoQuality,
                              options: VideoQuality.allCases, label: \.rawValue)
                LabeledContent("Each clip") {
                    Text(settings.clipSizeText).monospacedDigit()
                }
            } header: {
                Text("Video")
            } footer: {
                Text("Saved compressed as HEVC, like the Camera app. 60 fps makes slow motion smoother; "
                     + "detection always runs at 30 fps either way.")
            }

            Section {
                LabeledPicker("Shutter", selection: $settings.shutter,
                              options: ShutterSpeed.allCases, label: \.rawValue)
            } header: {
                Text("Motion blur")
            } footer: {
                Text("A shorter exposure freezes ball and bat and doesn't change file size. 1/500 suits most "
                     + "places; 1/1000 is sharpest but grainier in dim halls. If indoor lights make the video "
                     + "flicker, choose Auto.")
            }

            Section {
                StepperRow(title: "Before the ball", value: $settings.preTriggerDuration,
                           range: 0.5...3, step: 0.5, unit: "s")
                StepperRow(title: "After the ball", value: $settings.postTriggerDuration,
                           range: 1...5, step: 0.5, unit: "s")
                StepperRow(title: "Pause between balls", value: $settings.cooldownDuration,
                           range: 2...20, step: 1, unit: "s")
            } header: {
                Text("Clip length")
            } footer: {
                Text(String(format: "Each clip is %.1f s long.",
                            settings.preTriggerDuration + settings.postTriggerDuration))
            }

            Section {
                Toggle("Record sound", isOn: $settings.recordAudio)
            } header: {
                Text("Sound")
            } footer: {
                Text(soundFooter)
            }
        }
        .navigationTitle("Recording")
        .navigationBarTitleDisplayMode(.inline)
    }

    private var soundFooter: String {
        if settings.recordAudio && AVCaptureDevice.authorizationStatus(for: .audio) == .denied {
            return "Microphone access is off, so clips are silent. Turn it on in iOS Settings → CricReel."
        }
        return "While sound is on, a saved delivery is confirmed with a vibration only, so the beep "
            + "isn't recorded."
    }
}

/// The Recording page as a sheet from the capture screens.
struct RecordingSettingsSheet: View {
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            RecordingSettingsView()
                .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
        }
    }
}

/// One-tap combinations, with the size each makes.
private struct PresetPicker: View {
    @ObservedObject var settings = SettingsStore.shared

    struct Preset: Identifiable {
        let id: String
        let title: String
        let subtitle: String
        let icon: String
        let resolution: VideoResolution
        let frameRate: FrameRateOption
        let quality: VideoQuality
        let shutter: ShutterSpeed
        var recommended = false
    }

    private let presets = [
        Preset(id: "everyday", title: "Everyday", subtitle: "1080p · 30", icon: "leaf",
               resolution: .hd1080, frameRate: .fps30, quality: .standard, shutter: .fast),
        Preset(id: "slowmo", title: "Slow-mo", subtitle: "1080p · 60", icon: "tortoise",
               resolution: .hd1080, frameRate: .fps60, quality: .standard, shutter: .fast, recommended: true),
        Preset(id: "detail", title: "Max detail", subtitle: "4K · 60", icon: "sparkle.magnifyingglass",
               resolution: .uhd4k, frameRate: .fps60, quality: .high, shutter: .fastest),
    ]

    var body: some View {
        HStack(spacing: 10) {
            ForEach(presets) { p in
                let on = settings.resolution == p.resolution && settings.frameRate == p.frameRate
                    && settings.videoQuality == p.quality && settings.shutter == p.shutter
                Button {
                    withAnimation(.snappy) {
                        settings.resolution = p.resolution
                        settings.frameRate = p.frameRate
                        settings.videoQuality = p.quality
                        settings.shutter = p.shutter
                    }
                } label: {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Image(systemName: p.icon).font(.headline)
                            Spacer()
                            if p.recommended {
                                Text("BEST").font(.system(size: 9, weight: .heavy)).tracking(0.5)
                                    .padding(.horizontal, 5).padding(.vertical, 2)
                                    .background(on ? Color.white.opacity(0.25) : Color.accentColor.opacity(0.15),
                                                in: Capsule())
                            }
                        }
                        Text(p.title).font(.subheadline.weight(.semibold))
                        Text(p.subtitle).font(.caption).opacity(0.8)
                        Text(String(format: "≈ %.0f MB", size(p))).font(.caption2.weight(.medium))
                            .monospacedDigit().opacity(0.7)
                    }
                    .padding(12)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .foregroundStyle(on ? AnyShapeStyle(.white) : AnyShapeStyle(.primary))
                    .background(on ? AnyShapeStyle(Color.accentColor.gradient)
                                   : AnyShapeStyle(Color(.secondarySystemGroupedBackground)),
                                in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                }
                .buttonStyle(.plain)
                .sensoryFeedback(.selection, trigger: on)
            }
        }
    }

    private func size(_ p: Preset) -> Double {
        let (w, h) = p.resolution.dimensions
        return p.quality.megabytes(width: w, height: h, fps: p.frameRate.value,
                                   seconds: settings.preTriggerDuration + settings.postTriggerDuration)
    }
}

/// "1080p · 60 fps" with shutter, quality and size, at the top of Settings.
private struct RecordingSummaryCard: View {
    @ObservedObject var settings = SettingsStore.shared

    var body: some View {
        HStack(spacing: 14) {
            Image(systemName: "video.fill")
                .font(.title2)
                .foregroundStyle(.white)
                .frame(width: 52, height: 52)
                .background(Color.red.gradient, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
            VStack(alignment: .leading, spacing: 4) {
                Text("\(settings.resolution.shortName) · \(Int(settings.frameRate.value)) fps")
                    .font(.title3.weight(.semibold))
                Text("\(settings.videoQuality.rawValue) · shutter \(settings.shutter.rawValue) · \(settings.clipSizeText)")
                    .font(.footnote).foregroundStyle(.secondary)
                    .lineLimit(2)
            }
        }
        .padding(.vertical, 6)
    }
}

// MARK: - Replay

struct ReplaySettingsView: View {
    @ObservedObject var settings = SettingsStore.shared

    var body: some View {
        Form {
            Section {
                Toggle("Zoom replays", isOn: $settings.followBallZoom.animation())
            } footer: {
                Text("Clips are always recorded full frame; the zoom only applies when you watch or share.")
            }
            if settings.followBallZoom {
                Section {
                    Picker("Style", selection: $settings.zoomStyle.animation()) {
                        ForEach(ZoomStyle.allCases) { Text($0.title).tag($0) }
                    }
                    .pickerStyle(.segmented)
                } footer: {
                    Text(settings.zoomStyle.detail)
                }
                Section {
                    if settings.zoomStyle == .follow {
                        StepperRow(title: "Bowler zoom", value: $settings.zoomBowler, range: 1...2.5, step: 0.1, unit: "×")
                    }
                    StepperRow(title: "Batter zoom", value: $settings.zoomBatter, range: 1.2...4, step: 0.1, unit: "×")
                    StepperRow(title: "Starts before release", value: $settings.zoomLead,
                               range: 0.3...1.5, step: 0.1, unit: "s")
                } header: {
                    Text("Zoom")
                } footer: {
                    Text("Start earlier for a slower, calmer move. Less zoom stays sharper, especially at 1080p.")
                }
                Section {
                    Button("Reset to defaults") {
                        withAnimation {
                            settings.zoomBowler = ZoomPlan.Config().bowlerZoom
                            settings.zoomBatter = ZoomPlan.Config().batterZoom
                            settings.zoomLead = ZoomPlan.Config().lead
                        }
                    }
                }
            }
        }
        .navigationTitle("Replay")
        .navigationBarTitleDisplayMode(.inline)
    }
}

// MARK: - Highlights

struct HighlightSettingsView: View {
    @ObservedObject var settings = SettingsStore.shared

    var body: some View {
        Form {
            Section {
                Toggle("Save reels to Photos", isOn: $settings.autoSaveReelsToPhotos)
            } footer: {
                Text("Every finished highlight reel is also saved to your Photos library.")
            }
            Section {
                StepperRow(title: "Result appears after", value: $settings.overlayRevealDelay,
                           range: 0.5...5, step: 0.25, unit: "s")
            } footer: {
                Text("How far into each match clip the result (badge and score change) appears, at most "
                     + "1 s before the clip ends.")
            }
        }
        .navigationTitle("Highlights")
        .navigationBarTitleDisplayMode(.inline)
    }
}

// MARK: - Detection

struct DetectionSettingsView: View {
    @ObservedObject var settings = SettingsStore.shared

    var body: some View {
        Form {
            Section {
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text("Sensitivity")
                        Spacer()
                        Text(settings.scoreThreshold, format: .number.precision(.fractionLength(2)))
                            .monospacedDigit().foregroundStyle(.secondary)
                    }
                    Slider(value: $settings.scoreThreshold, in: 0.3...0.9, step: 0.05) {
                        Text("Score threshold")
                    } minimumValueLabel: {
                        Text("More balls").font(.caption2).foregroundStyle(.secondary)
                    } maximumValueLabel: {
                        Text("Fewer false").font(.caption2).foregroundStyle(.secondary)
                    }
                }
                .padding(.vertical, 4)
            } footer: {
                Text("Lower catches more deliveries (and more false triggers); higher is stricter.")
            }
            Section {
                Stepper("Look at \(settings.windowSize) frames", value: $settings.windowSize, in: 4...16)
                Stepper("Need \(settings.requiredActionCount) to agree",
                        value: $settings.requiredActionCount, in: 2...settings.windowSize)
            } header: {
                Text("Confirmation")
            } footer: {
                Text("A delivery is saved when enough of the most recent frames look like a bowling action.")
            }
            Section {
                Toggle("Keep near-misses to review", isOn: $settings.keepNearMisses)
            } header: {
                Text("Nets")
            } footer: {
                Text("When detection comes one frame short, the clip is kept as a possible missed ball. Review them on the session page: real balls join the session, and both kinds help train the model.")
            }
            Section {
                Button("Reset to defaults") {
                    withAnimation {
                        settings.scoreThreshold = 0.4
                        settings.windowSize = 8
                        settings.requiredActionCount = 4
                    }
                }
            }
        }
        .navigationTitle("Detection")
        .navigationBarTitleDisplayMode(.inline)
    }
}

// MARK: - Appearance

struct AppearanceSettingsView: View {
    @ObservedObject var settings = SettingsStore.shared

    var body: some View {
        Form {
            Section {
                Picker("Theme", selection: $settings.appearance) {
                    ForEach(AppAppearance.allCases) { Text($0.label).tag($0) }
                }
                .pickerStyle(.inline)
                .labelsHidden()
            }
        }
        .navigationTitle("Appearance")
        .navigationBarTitleDisplayMode(.inline)
    }
}

// MARK: - Building blocks

/// iOS Settings-style row: coloured rounded-square icon, title, current value.
struct SettingsRow: View {
    let icon: String
    let color: Color
    let title: String
    let value: String?

    var body: some View {
        HStack(spacing: 12) {
            Image(systemName: icon)
                .font(.system(size: 15, weight: .semibold))
                .foregroundStyle(.white)
                .frame(width: 30, height: 30)
                .background(color.gradient, in: RoundedRectangle(cornerRadius: 7, style: .continuous))
            Text(title)
            Spacer()
            if let value {
                Text(value).foregroundStyle(.secondary).lineLimit(1)
            }
        }
    }
}

/// Title above a segmented control.
private struct LabeledPicker<T: Hashable & Identifiable>: View {
    let title: String
    @Binding var selection: T
    let options: [T]
    let label: KeyPath<T, String>

    init(_ title: String, selection: Binding<T>, options: [T], label: KeyPath<T, String>) {
        self.title = title
        self._selection = selection
        self.options = options
        self.label = label
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(title).font(.subheadline).foregroundStyle(.secondary)
            Picker(title, selection: $selection) {
                ForEach(options) { Text($0[keyPath: label]).tag($0) }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
        }
        .padding(.vertical, 2)
    }
}

/// "Before the ball        1.0 s  [− +]"
struct StepperRow: View {
    let title: String
    @Binding var value: Double
    let range: ClosedRange<Double>
    let step: Double
    let unit: String

    /// 1 → "3 s", 0.5 → "1.5 s", 0.25 → "1.25 s".
    private var decimals: Int {
        if step >= 1 { return 0 }
        let tenths = step * 10
        return abs(tenths - tenths.rounded()) < 0.001 ? 1 : 2
    }

    var body: some View {
        Stepper(value: $value, in: range, step: step) {
            HStack {
                Text(title)
                Spacer()
                Text("\(value, format: .number.precision(.fractionLength(decimals)))\(unit == "×" ? "×" : " \(unit)")")
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            }
        }
    }
}

extension VideoResolution {
    /// "1080p" / "4K".
    var shortName: String { self == .hd1080 ? "1080p" : "4K" }
}

extension SettingsStore {
    /// "≈ 6 MB per clip" for the chosen size, rate, quality and clip length.
    var clipSizeText: String {
        let (w, h) = resolution.dimensions
        let mb = videoQuality.megabytes(width: w, height: h, fps: frameRate.value,
                                        seconds: preTriggerDuration + postTriggerDuration)
        return String(format: "≈ %.0f MB per clip", mb)
    }
}
