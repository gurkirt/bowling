//
//  Telemetry.swift
//  CricReel
//
//  Dev-mode session telemetry. While Score Live or a Nets session is open it samples the
//  phone every 10 s (battery, thermal state, CPU, memory, camera/model state, capture
//  counters) and logs capture events, writing CSVs under Documents/Telemetry/<session>/
//  for export and offline analysis.
//
//  iOS gives apps no temperature in °C and no power in watts: we record the 4-level
//  thermal state and battery % (1 % steps), so drain is analysed as %/hour over long
//  sessions, unplugged.
//

import Foundation
import UIKit
import Darwin

final class Telemetry {
    static let shared = Telemetry()

    enum Counter: CaseIterable {
        case frame, frameDropped, inference, trigger, clipSaved, clipDiscarded
        var column: String {
            switch self {
            case .frame:         return "frames"
            case .frameDropped:  return "frames_dropped"
            case .inference:     return "inferences"
            case .trigger:       return "triggers"
            case .clipSaved:     return "clips_saved"
            case .clipDiscarded: return "clips_discarded"
            }
        }
    }

    /// Capture state reported by the active capture rig.
    struct CaptureState {
        var cameraRunning = false
        var modelRunning = false
        var coolingDown = false
        var recording = false
        var reason = ""          // why capture is on/off ("watching", "cooldown", "paused", …)
        var config = ""          // e.g. "1080p@30"
    }

    static var directory: URL {
        let dir = ClipStore.documentsDirectory.appendingPathComponent("Telemetry", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    /// The capture rig sets this so samples can include camera/model state.
    var captureState: (() -> CaptureState)?

    var isActive: Bool { lock.withLock { sessionDir != nil } }

    private let lock = NSLock()
    private let ioQueue = DispatchQueue(label: "cricreel.telemetry.io", qos: .utility)
    private var counts: [Counter: Int] = [:]
    private var sessionDir: URL?
    private var kind = ""
    private var label = ""
    private var startDate = Date()
    private var startBattery: Float = -1
    private var lastCPU: Double = 0
    private var lastSampleTime = Date()
    private var thermalSeconds: [String: Double] = [:]
    private var lastThermal = ProcessInfo.processInfo.thermalState
    private var lastThermalChange = Date()
    private var maxThermal = ProcessInfo.processInfo.thermalState
    private var timer: Timer?
    private var observers: [NSObjectProtocol] = []

    private init() {}

    // MARK: - Session lifecycle (main thread)

    /// Start a session; a no-op if telemetry is disabled in Settings or one is running.
    func begin(kind: String, label: String) {
        guard SettingsStore.shared.recordTelemetry, !isActive else { return }
        UIDevice.current.isBatteryMonitoringEnabled = true

        let stamp = Self.fileStamp.string(from: Date())
        let dir = Self.directory.appendingPathComponent("\(stamp)_\(kind)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        lock.withLock {
            counts = [:]
            sessionDir = dir
            self.kind = kind
            self.label = label
            startDate = Date()
            lastSampleTime = startDate
            lastCPU = Self.processCPUSeconds()
            startBattery = UIDevice.current.batteryLevel
            thermalSeconds = [:]
            lastThermal = ProcessInfo.processInfo.thermalState
            maxThermal = lastThermal
            lastThermalChange = startDate
        }

        let counterCols = Counter.allCases.map(\.column).joined(separator: ",")
        write("t_s,time,battery_pct,battery_state,low_power,thermal,brightness,cpu_pct,mem_mb,"
              + "camera,model,recording,cooling_down,reason,capture,\(counterCols)\n",
              to: "samples.csv", in: dir)
        write("t_s,time,event,detail,battery_pct,thermal\n", to: "events.csv", in: dir)

        observe()
        event("session_start", "\(kind): \(label)")
        sample()
        let t = Timer(timeInterval: 10, repeats: true) { [weak self] _ in self?.sample() }
        RunLoop.main.add(t, forMode: .common)
        timer = t
    }

    func end() {
        guard isActive else { return }
        sample()
        event("session_end")
        timer?.invalidate()
        timer = nil
        observers.forEach(NotificationCenter.default.removeObserver)
        observers = []
        writeSummary()
        lock.withLock { sessionDir = nil }
    }

    // MARK: - Recording (any thread)

    func count(_ counter: Counter, by n: Int = 1) {
        lock.withLock {
            guard sessionDir != nil else { return }
            counts[counter, default: 0] += n
        }
    }

    func event(_ name: String, _ detail: String = "") {
        guard let dir = lock.withLock({ sessionDir }) else { return }
        let t = Date().timeIntervalSince(lock.withLock { startDate })
        let battery = Self.batteryPercent()
        let line = String(format: "%.1f", t) + ",\(Self.isoTime.string(from: Date())),\(name),"
            + "\(Self.csvField(detail)),\(battery),\(Self.thermalName(ProcessInfo.processInfo.thermalState))\n"
        write(line, to: "events.csv", in: dir)
    }

    // MARK: - Sampling

    private func sample() {
        guard let dir = lock.withLock({ sessionDir }) else { return }
        let now = Date()
        let cpu = Self.processCPUSeconds()
        let (t, cpuPct, snapshot) = lock.withLock { () -> (Double, Double, [Counter: Int]) in
            let wall = now.timeIntervalSince(lastSampleTime)
            let pct = wall > 0 ? (cpu - lastCPU) / wall * 100 : 0
            lastCPU = cpu
            lastSampleTime = now
            return (now.timeIntervalSince(startDate), pct, counts)
        }
        accumulateThermal(until: now)

        let device = UIDevice.current
        let capture = captureState?() ?? CaptureState()
        let fields: [String] = [
            String(format: "%.1f", t),
            Self.isoTime.string(from: now),
            Self.batteryPercent(),
            Self.batteryStateName(device.batteryState),
            ProcessInfo.processInfo.isLowPowerModeEnabled ? "1" : "0",
            Self.thermalName(ProcessInfo.processInfo.thermalState),
            String(format: "%.2f", UIScreen.main.brightness),
            String(format: "%.1f", cpuPct),
            String(format: "%.1f", Self.memoryMB()),
            capture.cameraRunning ? "1" : "0",
            capture.modelRunning ? "1" : "0",
            capture.recording ? "1" : "0",
            capture.coolingDown ? "1" : "0",
            Self.csvField(capture.reason),
            Self.csvField(capture.config),
        ] + Counter.allCases.map { String(snapshot[$0] ?? 0) }
        write(fields.joined(separator: ",") + "\n", to: "samples.csv", in: dir)
    }

    private func observe() {
        let nc = NotificationCenter.default
        func on(_ name: Notification.Name, _ handler: @escaping () -> Void) {
            observers.append(nc.addObserver(forName: name, object: nil, queue: .main) { _ in handler() })
        }
        on(ProcessInfo.thermalStateDidChangeNotification) { [weak self] in
            guard let self else { return }
            let state = ProcessInfo.processInfo.thermalState
            self.accumulateThermal(until: Date())
            self.lock.withLock {
                self.lastThermal = state
                if state.rawValue > self.maxThermal.rawValue { self.maxThermal = state }
            }
            self.event("thermal", Self.thermalName(state))
            self.sample()
        }
        on(UIDevice.batteryStateDidChangeNotification) { [weak self] in
            self?.event("battery_state", Self.batteryStateName(UIDevice.current.batteryState))
        }
        on(UIDevice.batteryLevelDidChangeNotification) { [weak self] in
            self?.event("battery_level", Self.batteryPercent())
        }
        on(.NSProcessInfoPowerStateDidChange) { [weak self] in
            self?.event("low_power", ProcessInfo.processInfo.isLowPowerModeEnabled ? "on" : "off")
        }
        on(UIApplication.didEnterBackgroundNotification) { [weak self] in self?.event("background") }
        on(UIApplication.willEnterForegroundNotification) { [weak self] in self?.event("foreground") }
    }

    private func accumulateThermal(until now: Date) {
        lock.withLock {
            thermalSeconds[Self.thermalName(lastThermal), default: 0] += now.timeIntervalSince(lastThermalChange)
            lastThermalChange = now
        }
    }

    private func writeSummary() {
        accumulateThermal(until: Date())
        let (dir, summary): (URL?, [String: Any]) = lock.withLock {
            let duration = Date().timeIntervalSince(startDate)
            let endBattery = UIDevice.current.batteryLevel
            var s: [String: Any] = [
                "kind": kind, "label": label,
                "start": Self.isoTime.string(from: startDate),
                "end": Self.isoTime.string(from: Date()),
                "duration_s": Int(duration),
                "max_thermal": Self.thermalName(maxThermal),
                "thermal_seconds": thermalSeconds.mapValues { Int($0) },
                "device": Self.deviceModel(),
                "ios": UIDevice.current.systemVersion,
                "settings": Self.settingsSnapshot(),
            ]
            for c in Counter.allCases { s[c.column] = counts[c] ?? 0 }
            if startBattery >= 0, endBattery >= 0 {
                let drain = Double(startBattery - endBattery) * 100
                s["battery_start_pct"] = Int((startBattery * 100).rounded())
                s["battery_end_pct"] = Int((endBattery * 100).rounded())
                s["battery_drain_pct"] = drain
                if duration > 0 { s["battery_drain_pct_per_hour"] = drain / duration * 3600 }
            }
            return (sessionDir, s)
        }
        guard let dir,
              let data = try? JSONSerialization.data(withJSONObject: summary,
                                                     options: [.prettyPrinted, .sortedKeys]) else { return }
        ioQueue.async { try? data.write(to: dir.appendingPathComponent("summary.json")) }
    }

    private func write(_ text: String, to file: String, in dir: URL) {
        let url = dir.appendingPathComponent(file)
        ioQueue.async {
            guard let data = text.data(using: .utf8) else { return }
            if let handle = try? FileHandle(forWritingTo: url) {
                handle.seekToEndOfFile()
                handle.write(data)
                try? handle.close()
            } else {
                try? data.write(to: url)
            }
        }
    }

    // MARK: - Readers

    /// Total CPU time (user + system) used by the app so far, in seconds.
    private static func processCPUSeconds() -> Double {
        var usage = rusage()
        getrusage(RUSAGE_SELF, &usage)
        func secs(_ t: timeval) -> Double { Double(t.tv_sec) + Double(t.tv_usec) / 1_000_000 }
        return secs(usage.ru_utime) + secs(usage.ru_stime)
    }

    /// App memory footprint (what iOS uses for jetsam decisions), in MB.
    private static func memoryMB() -> Double {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return kr == KERN_SUCCESS ? Double(info.phys_footprint) / 1_048_576 : -1
    }

    private static func batteryPercent() -> String {
        let level = UIDevice.current.batteryLevel
        return level < 0 ? "" : String(Int((level * 100).rounded()))
    }

    static func thermalName(_ state: ProcessInfo.ThermalState) -> String {
        switch state {
        case .nominal:  return "nominal"
        case .fair:     return "fair"
        case .serious:  return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }

    private static func batteryStateName(_ state: UIDevice.BatteryState) -> String {
        switch state {
        case .unplugged: return "unplugged"
        case .charging:  return "charging"
        case .full:      return "full"
        default:         return "unknown"
        }
    }

    private static func deviceModel() -> String {
        var info = utsname()
        uname(&info)
        return withUnsafeBytes(of: &info.machine) { buf in
            String(decoding: buf.prefix(while: { $0 != 0 }), as: UTF8.self)
        }
    }

    private static func settingsSnapshot() -> [String: Any] {
        let s = SettingsStore.shared
        return ["resolution": s.resolution.rawValue, "frame_rate": s.frameRate.rawValue,
                "pre_trigger_s": s.preTriggerDuration, "post_trigger_s": s.postTriggerDuration,
                "cooldown_s": s.cooldownDuration, "score_threshold": s.scoreThreshold,
                "window": s.windowSize, "required": s.requiredActionCount]
    }

    private static func csvField(_ s: String) -> String {
        s.contains(",") || s.contains("\"") ? "\"" + s.replacingOccurrences(of: "\"", with: "\"\"") + "\"" : s
    }

    private static let isoTime: ISO8601DateFormatter = {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime]
        f.timeZone = .current
        return f
    }()

    private static let fileStamp: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd_HH-mm-ss"
        return f
    }()
}

// MARK: - Saved sessions

/// A telemetry session folder on disk, for the Developer screen.
struct TelemetrySession: Identifiable {
    let url: URL
    var id: String { url.lastPathComponent }
    var name: String { url.lastPathComponent }
    var files: [URL] {
        ["summary.json", "samples.csv", "events.csv"]
            .map { url.appendingPathComponent($0) }
            .filter { FileManager.default.fileExists(atPath: $0.path) }
    }
    var summary: [String: Any] {
        guard let data = try? Data(contentsOf: url.appendingPathComponent("summary.json")),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return [:] }
        return obj
    }

    static func all() -> [TelemetrySession] {
        let urls = (try? FileManager.default.contentsOfDirectory(
            at: Telemetry.directory, includingPropertiesForKeys: nil)) ?? []
        return urls.filter { $0.hasDirectoryPath }
            .sorted { $0.lastPathComponent > $1.lastPathComponent }
            .map(TelemetrySession.init)
    }
}
