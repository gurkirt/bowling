//
//  SettingsView.swift
//  CricReel
//
//  Recording + detection settings.
//

import SwiftUI
import AVFoundation

struct SettingsView: View {
    @ObservedObject var settings = SettingsStore.shared

    var body: some View {
        NavigationStack {
            Form {
                Section("Appearance") {
                    Picker("Theme", selection: $settings.appearance) {
                        ForEach(AppAppearance.allCases) { Text($0.label).tag($0) }
                    }
                    .pickerStyle(.segmented)
                }

                Section(header: Text("Recording"), footer: Text(recordingFooter)) {
                    VStack(alignment: .leading, spacing: 6) {
                        Text("Resolution").font(.subheadline).foregroundStyle(.secondary)
                        Picker("Resolution", selection: $settings.resolution) {
                            ForEach(VideoResolution.allCases) { Text($0.displayName).tag($0) }
                        }
                        .pickerStyle(.segmented)
                    }
                    VStack(alignment: .leading, spacing: 6) {
                        Text("Frame rate").font(.subheadline).foregroundStyle(.secondary)
                        Picker("Frame rate", selection: $settings.frameRate) {
                            ForEach(FrameRateOption.allCases) { Text($0.displayName).tag($0) }
                        }
                        .pickerStyle(.segmented)
                    }
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text("Quality").font(.subheadline).foregroundStyle(.secondary)
                            Spacer()
                            Text(clipSizeText).font(.subheadline).foregroundStyle(.secondary).monospacedDigit()
                        }
                        Picker("Quality", selection: $settings.videoQuality) {
                            ForEach(VideoQuality.allCases) { Text($0.rawValue).tag($0) }
                        }
                        .pickerStyle(.segmented)
                    }
                    VStack(alignment: .leading, spacing: 6) {
                        Text("Shutter (motion blur)").font(.subheadline).foregroundStyle(.secondary)
                        Picker("Shutter", selection: $settings.shutter) {
                            ForEach(ShutterSpeed.allCases) { Text($0.rawValue).tag($0) }
                        }
                        .pickerStyle(.segmented)
                    }
                }

                Section(header: Text("Sound"), footer: Text(soundFooter)) {
                    Toggle("Record sound", isOn: $settings.recordAudio)
                }

                Section("Clip length") {
                    stepperRow("Pre-trigger", value: $settings.preTriggerDuration,
                               range: 0.5...3, step: 0.5, unit: "s")
                    stepperRow("Post-trigger", value: $settings.postTriggerDuration,
                               range: 1...5, step: 0.5, unit: "s")
                    stepperRow("Cooldown", value: $settings.cooldownDuration,
                               range: 2...20, step: 1, unit: "s")
                }

                Section(header: Text("Highlights"),
                        footer: Text("Result reveal: how far into each clip the result (badge + score change) appears, capped at 1s before the clip ends.")) {
                    stepperRow("Result reveal", value: $settings.overlayRevealDelay,
                               range: 0.5...5, step: 0.25, unit: "s")
                    Toggle("Save reels to Photos", isOn: $settings.autoSaveReelsToPhotos)
                }

                Section {
                    Toggle("Follow the ball in replays", isOn: $settings.followBallZoom)
                    if settings.followBallZoom {
                        stepperRow("Bowler zoom", value: $settings.zoomBowler, range: 1...2.5, step: 0.1, unit: "×")
                        stepperRow("Batter zoom", value: $settings.zoomBatter, range: 1.5...5, step: 0.5, unit: "×")
                        stepperRow("Starts before release", value: $settings.zoomLead,
                                   range: 0.3...1.5, step: 0.1, unit: "s")
                    }
                } header: {
                    Text("Replay zoom")
                } footer: {
                    Text("While watching, replays zoom in on the bowler as the ball is released, then glide to the batter. A longer start time makes it slower and calmer. Clips are always recorded full frame; the zoom is only applied when you watch or share.")
                }

                Section(header: Text("Detection"),
                        footer: Text("Higher threshold and required-frame count reduce false triggers but may miss deliveries.")) {
                    HStack {
                        Text("Score threshold")
                        Spacer()
                        Text(settings.scoreThreshold, format: .number.precision(.fractionLength(2)))
                            .foregroundStyle(.secondary)
                    }
                    Slider(value: $settings.scoreThreshold, in: 0.3...0.9, step: 0.05)
                    Stepper("Window: \(settings.windowSize) frames",
                            value: $settings.windowSize, in: 4...16)
                    Stepper("Required: \(settings.requiredActionCount) frames",
                            value: $settings.requiredActionCount, in: 2...settings.windowSize)
                }

                Section {
                    NavigationLink { CloudSettingsView() } label: {
                        Label("Google Drive", systemImage: "externaldrive.badge.icloud")
                    }
                }

                Section {
                    NavigationLink { DeveloperView() } label: {
                        Label("Developer", systemImage: "hammer")
                    }
                }
            }
            .navigationTitle("Settings")
        }
    }

    /// "≈ 16 MB per clip · 29 Mbps" for the chosen size, rate, quality and clip length.
    private var clipSizeText: String {
        let (w, h) = settings.resolution.dimensions
        let fps = settings.frameRate.value
        let seconds = settings.preTriggerDuration + settings.postTriggerDuration
        let mb = settings.videoQuality.megabytes(width: w, height: h, fps: fps, seconds: seconds)
        let mbps = Double(settings.videoQuality.bitRate(width: w, height: h, fps: fps)) / 1_000_000
        return String(format: "≈ %.0f MB per clip · %.0f Mbps", mb, mbps)
    }

    private var recordingFooter: String {
        "Shutter: a shorter exposure freezes the ball and bat (1/500 is a good default; 1/1000 is "
            + "sharpest but grainier in dim halls, and under some indoor lights can flicker — try Auto "
            + "if it does). It doesn't change file size. 60 fps makes slow motion smoother.\n\n"
            + "Clips are saved compressed (HEVC, like the Camera app). Compact is plenty for replays and "
            + "sharing; High keeps the most detail for slow motion and zoom. Detection always runs at "
            + "30 fps to save battery — the frame rate only affects the recorded clips."
    }

    private var soundFooter: String {
        if settings.recordAudio && AVCaptureDevice.authorizationStatus(for: .audio) == .denied {
            return "Microphone access is off, so clips are silent. Turn it on in iOS Settings → CricReel."
        }
        return "Clips and reels include sound from the microphone. While sound is on, a delivery "
            + "is confirmed with a vibration only, so the beep isn't recorded. Pause stops camera and microphone."
    }

    private func stepperRow(_ label: String, value: Binding<Double>,
                            range: ClosedRange<Double>, step: Double, unit: String) -> some View {
        Stepper(value: value, in: range, step: step) {
            HStack {
                Text(label)
                Spacer()
                Text("\(value.wrappedValue, format: .number.precision(.fractionLength(1)))\(unit)")
                    .foregroundStyle(.secondary)
            }
        }
    }
}
