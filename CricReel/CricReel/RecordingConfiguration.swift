//
//  RecordingConfiguration.swift
//  CriClips
//

import Foundation
import AVFoundation

enum VideoResolution: String, CaseIterable, Identifiable {
    case hd1080 = "1080p HD"
    case uhd4k  = "4K UHD"

    var id: String { rawValue }
    var displayName: String { rawValue }

    /// Landscape pixel dimensions as reported by AVCaptureDevice.formats.
    var dimensions: (width: Int, height: Int) {
        switch self {
        case .hd1080: return (1920, 1080)
        case .uhd4k:  return (3840, 2160)
        }
    }

    var sessionPreset: AVCaptureSession.Preset {
        switch self {
        case .hd1080: return .hd1920x1080
        case .uhd4k:  return .hd4K3840x2160
        }
    }
}

enum FrameRateOption: String, CaseIterable, Identifiable {
    case fps30 = "30 fps"
    case fps60 = "60 fps"

    var id: String { rawValue }
    var displayName: String { rawValue }

    var value: Double {
        switch self {
        case .fps30: return 30.0
        case .fps60: return 60.0
        }
    }

    var frameDuration: CMTime {
        CMTime(seconds: 1.0 / value, preferredTimescale: 600)
    }
}

/// Longest exposure per frame. Motion blur comes from the exposure time, not the frame rate:
/// a 130 km/h ball moves ~1.2 m in 1/30 s but ~7 cm in 1/500 s. Auto-exposure stays on and
/// raises ISO to make up the light (a little more grain in dim halls).
enum ShutterSpeed: String, CaseIterable, Identifiable {
    case auto = "Auto"
    case fast = "1/500"
    case fastest = "1/1000"

    var id: String { rawValue }

    /// Cap on the exposure time; nil = the camera's own choice (up to a whole frame).
    var maxExposure: CMTime? {
        switch self {
        case .auto:    return nil
        case .fast:    return CMTime(value: 1, timescale: 500)
        case .fastest: return CMTime(value: 1, timescale: 1000)
        }
    }
}

/// How hard clips are compressed when they are saved. HEVC (H.265), like the iPhone camera.
enum VideoQuality: String, CaseIterable, Identifiable {
    case compact = "Compact"
    case standard = "Standard"
    case high = "High"

    var id: String { rawValue }

    /// Bitrate at 1080p 30 fps (Mbps); other sizes scale from it (see `bitRate`).
    private var referenceMbps: Double {
        switch self {
        case .compact:  return 4
        case .standard: return 6
        case .high:     return 10
        }
    }

    /// HEVC bitrate (bits/s) for a frame size and rate. Grows with pixels per second to the
    /// power 0.75, not linearly: bigger, faster frames repeat more detail between pixels
    /// and frames. 1080p30 standard 6 Mbps, 4K60 standard ~29 Mbps.
    func bitRate(width: Int, height: Int, fps: Double) -> Int {
        let pixelsPerSecond = Double(width * height) * fps
        let reference = 1920.0 * 1080.0 * 30.0
        return Int(referenceMbps * 1_000_000 * pow(pixelsPerSecond / reference, 0.75))
    }

    /// Size of a clip of `seconds` (video only; sound adds ~16 KB/s).
    func megabytes(width: Int, height: Int, fps: Double, seconds: Double) -> Double {
        Double(bitRate(width: width, height: height, fps: fps)) * seconds / 8 / 1_000_000
    }
}

struct RecordingConfiguration: Equatable {
    let resolution: VideoResolution
    let frameRate: FrameRateOption
    var quality: VideoQuality = .standard
    var shutter: ShutterSpeed = .fast
    /// Seconds of footage kept before the trigger fires.
    let preTriggerDuration: TimeInterval
    /// Seconds of footage captured after the trigger fires.
    let postTriggerDuration: TimeInterval
    /// Minimum wait (seconds) after a clip is saved before the next trigger is armed.
    let cooldownDuration: TimeInterval

    init(
        resolution: VideoResolution = .hd1080,
        frameRate: FrameRateOption = .fps30,
        quality: VideoQuality = .standard,
        shutter: ShutterSpeed = .fast,
        preTriggerDuration: TimeInterval = 1.0,
        postTriggerDuration: TimeInterval = 2.0,
        cooldownDuration: TimeInterval = 10.0
    ) {
        self.resolution = resolution
        self.frameRate = frameRate
        self.quality = quality
        self.shutter = shutter
        self.preTriggerDuration = preTriggerDuration
        self.postTriggerDuration = postTriggerDuration
        self.cooldownDuration = cooldownDuration
    }

    static let `default` = RecordingConfiguration()

    var preTriggerFrameCount: Int {
        max(1, Int(round(frameRate.value * preTriggerDuration)))
    }

    var postTriggerFrameCount: Int {
        max(1, Int(round(frameRate.value * postTriggerDuration)))
    }

    var totalBufferSize: Int {
        preTriggerFrameCount + postTriggerFrameCount + 2
    }
}
