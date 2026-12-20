//
//  DeveloperView.swift
//  CricReel
//
//  Settings → Developer: telemetry sessions (export for analysis) and the on-device
//  model check moved over from CriClips.
//

import SwiftUI

struct DeveloperView: View {
    @ObservedObject private var settings = SettingsStore.shared
    @State private var sessions: [TelemetrySession] = []
    @State private var training: [(label: TrainingClips.Label, clips: Int, bytes: Int64)] = []
    @State private var confirmingTrainingDelete = false

    var body: some View {
        List {
            Section {
                Toggle("Record telemetry", isOn: $settings.recordTelemetry)
            } footer: {
                Text("Logs battery, thermal state, CPU and memory every 10 s while Score Live or a Nets session is open, plus capture events. iOS doesn't expose temperature in °C or power in watts; test unplugged for 30+ minutes to measure drain.")
            }

            Section("Telemetry sessions") {
                if sessions.isEmpty {
                    Text("None yet — open Score Live or a Nets session.").foregroundStyle(.secondary)
                }
                ForEach(sessions) { session in
                    TelemetrySessionRow(session: session)
                }
                .onDelete { offsets in
                    for i in offsets { try? FileManager.default.removeItem(at: sessions[i].url) }
                    sessions = TelemetrySession.all()
                }
            }

            Section {
                ForEach(training, id: \.label) { row in
                    LabeledContent(row.label.title) {
                        Text("\(row.clips) · \(ByteCountFormatter.string(fromByteCount: row.bytes, countStyle: .file))")
                            .monospacedDigit()
                    }
                }
                Button("Delete Training Clips", role: .destructive) { confirmingTrainingDelete = true }
                    .disabled(training.allSatisfy { $0.clips == 0 })
            } header: {
                Text("Training clips")
            } footer: {
                Text("Kept to improve detection: triggers marked \u{201C}Not a ball\u{201D}, and reviewed near-misses. In Files under CricReel › Training, or pull Documents/Training with devicectl.")
            }
            .confirmationDialog("Delete all training clips?", isPresented: $confirmingTrainingDelete,
                                titleVisibility: .visible) {
                Button("Delete", role: .destructive) {
                    TrainingClips.deleteAll()
                    training = TrainingClips.summary()
                }
            }

            Section {
                NavigationLink("Model check") { ModelCheckView() }
            } footer: {
                Text("Scores the bundled test frames through the live pipeline. All files (clips, reels, telemetry) are also visible in the Files app and Finder under CricReel.")
            }
        }
        .navigationTitle("Developer")
        .onAppear {
            sessions = TelemetrySession.all()
            training = TrainingClips.summary()
        }
    }
}

private struct TelemetrySessionRow: View {
    let session: TelemetrySession

    var body: some View {
        let s = session.summary
        HStack {
            VStack(alignment: .leading, spacing: 3) {
                Text(session.name).font(.subheadline.weight(.semibold)).lineLimit(1)
                Text(detail(s)).font(.caption).foregroundStyle(.secondary).monospacedDigit()
            }
            Spacer()
            ShareLink(items: session.files) { Image(systemName: "square.and.arrow.up") }
                .buttonStyle(.borderless)
        }
    }

    private func detail(_ s: [String: Any]) -> String {
        guard let duration = s["duration_s"] as? Int else { return "in progress or no summary" }
        var parts = ["\(duration / 60) min"]
        if let drain = s["battery_drain_pct_per_hour"] as? Double {
            parts.append(String(format: "%.0f%%/h", drain))
        }
        if let thermal = s["max_thermal"] as? String { parts.append("max \(thermal)") }
        if let clips = s["clips_saved"] as? Int { parts.append("\(clips) clips") }
        return parts.joined(separator: " · ")
    }
}

/// On-device model check (ported from CriClips' parity screen). The Python references in
/// CriClips were from the earlier fixed-crop model; regenerate them for s04 (stump crops at
/// the current calibration) and add them to `frames` to compare.
private struct ModelCheckView: View {
    @StateObject private var model = ModelProcessor()
    @State private var scores: [String: Float] = [:]

    private let frames: [(name: String, asset: String, fullFrame: Bool, reference: Float?)] = [
        ("Full camera frame", "debug_frame_full", true, nil),
        ("Pre-cropped input", "debug_frame", false, nil),
    ]

    var body: some View {
        List {
            Section {
                ForEach(frames, id: \.asset) { frame in
                    HStack(spacing: 12) {
                        if let img = UIImage(named: frame.asset) {
                            Image(uiImage: img).resizable().scaledToFill()
                                .frame(width: 52, height: 52).clipped()
                                .clipShape(RoundedRectangle(cornerRadius: 6))
                        }
                        VStack(alignment: .leading, spacing: 2) {
                            Text(frame.name).font(.subheadline.weight(.semibold))
                            Text(frame.fullFrame ? "Cut into stump crops (current calibration)"
                                                 : "Scored as both crops")
                                .font(.caption2).foregroundStyle(.secondary)
                            if let ref = frame.reference {
                                Text("Python ref \(ref, format: .number.precision(.fractionLength(4)))")
                                    .font(.caption2).foregroundStyle(.secondary)
                            }
                        }
                        Spacer()
                        if let score = scores[frame.asset] {
                            Text(score, format: .number.precision(.fractionLength(4)))
                                .font(.callout.monospacedDigit().weight(.semibold))
                                .foregroundStyle(score >= 0.5 ? .green : .orange)
                        }
                    }
                }
            } footer: {
                Text("Action score per frame (higher of the two crops). Python s04 references not regenerated yet.")
            }
        }
        .navigationTitle("Model check")
        .toolbar {
            Button("Run") { run() }.disabled(!model.isModelLoaded)
        }
        .onAppear { model.isRunning = false }
    }

    private func run() {
        for frame in frames {
            guard let img = UIImage(named: frame.asset) else { continue }
            model.scoreImage(img, applyPreprocessing: frame.fullFrame) { scores[frame.asset] = $0 }
        }
    }
}
