//
//  ClipZoom.swift
//  CricReel
//
//  "Follow the ball" playback: a digital zoom laid over a clip when it plays or is shared.
//  The recorded file is never changed.
//
//  Follow the ball (default), one unbroken move:
//    until 0.8 s before the trigger   full frame
//    → 0.15 s after the trigger       drifting in, passing the bowler at release (1.3×)
//    → 1.35 s after                   carrying on down the pitch, settling on the batter (1.8×)
//  Batter only: one slow push-in over the same 2.15 s, straight to the batter.
//
//  No stops, no jolts, zoom at an even rate (see ZoomPlan). The style, lead time and both
//  zoom amounts are settings (Settings → Replay).
//
//  Where to look comes from the bowler's-end stump box (calibration). The batter's place
//  relative to the stumps comes from 316 hand-labelled deliveries (videos/*.json): feet
//  1.67–1.90 stump-heights above the stump base (median 1.77; an indoor hall clip had 2.0),
//  0.06 to the right of the stump centre, about 0.33 stump-heights tall. The batter window
//  is centred at 1.9 and 1.8 tall so every one of those fits.
//

import Foundation
import AVFoundation
import CoreImage

/// Per-clip facts saved next to the clip ("criclip_….json") when it is recorded.
struct ClipMeta: Codable, Equatable {
    /// Seconds from the clip start to the trigger.
    var triggerTime: Double
    var stumpBox: StumpBox
    /// Recording settings when the clip was taken.
    var capture: CaptureSettings?
    /// The model's action score for each frame it scored in the ~3 s before the trigger,
    /// on the clip's clock (seconds from the clip start), for tuning the trigger offline.
    var scores: [ScorePoint]? = nil

    static func url(forClip clipURL: URL) -> URL {
        clipURL.deletingPathExtension().appendingPathExtension("json")
    }

    func save(forClip clipURL: URL) {
        if let data = try? JSONEncoder().encode(self) { try? data.write(to: Self.url(forClip: clipURL)) }
    }

    /// The saved facts. For clips recorded before they were saved: the trigger at the
    /// session's pre-trigger length (`preTrigger`, 1 s when that wasn't saved either) and
    /// today's stump calibration.
    static func load(forClip clipURL: URL, preTrigger: Double? = nil) -> ClipMeta {
        if let data = try? Data(contentsOf: url(forClip: clipURL)),
           let meta = try? JSONDecoder().decode(ClipMeta.self, from: data) { return meta }
        return ClipMeta(triggerTime: preTrigger ?? CaptureSettings.assumed.preTrigger, stumpBox: StumpBox.load())
    }

    static func delete(forClip clipURL: URL) {
        try? FileManager.default.removeItem(at: url(forClip: clipURL))
    }
}

/// One model score: `t` in seconds (the capture clock while detecting, the clip's clock
/// once saved in ClipMeta) and the frame's action score.
struct ScorePoint: Codable, Equatable {
    var t: Double
    var score: Float
}

/// How replays move the view.
enum ZoomStyle: String, CaseIterable, Identifiable {
    /// One unbroken camera move: full frame → past the bowler at release → down to the batter.
    case follow
    /// A single slow push-in on the batter; no bowler close-up.
    case batter
    var id: String { rawValue }
    var title: String { self == .follow ? "Follow the ball" : "Batter only" }
    var detail: String {
        self == .follow
            ? "Drifts in on the bowler at release and carries on down the pitch to the batter, in one smooth move."
            : "One slow push-in on the batter, starting just before release."
    }
}

/// Which part of the frame to show at each moment. Rects are fractions of the frame,
/// origin top-left, with the frame's own aspect ratio. Pure, unit-tested.
///
/// The view is a virtual camera passing through key shots (full frame, bowler, batter).
/// Between them it follows a quintic Hermite curve: it starts and settles with no jolt, and
/// it never stops at the bowler (the speed there comes from the shots either side). Zoom is
/// interpolated in log space, so it grows at an even rate instead of rushing at the end.
enum ZoomPlan {
    /// How far to zoom and when. Zoom factors are of the whole frame (2× = half the height).
    struct Config: Equatable {
        var style: ZoomStyle = .follow
        /// Zoom on the bowler at release.
        var bowlerZoom: Double = 1.3
        /// Zoom on the batter after the ball is bowled.
        var batterZoom: Double = 1.8
        /// Seconds before the trigger the zoom starts; the move on to the batter takes 1.5× this.
        var lead: Double = 0.8
        /// Seconds after the trigger the view passes the bowler (the release).
        var hold: Double = 0.15
        var glide: Double { lead * 1.5 }

        @MainActor static var current: Config {
            let s = SettingsStore.shared
            return Config(style: s.zoomStyle, bowlerZoom: s.zoomBowler, batterZoom: s.zoomBatter, lead: s.zoomLead)
        }
    }

    static let full = CGRect(x: 0, y: 0, width: 1, height: 1)

    static func bowlerRect(_ box: StumpBox, config: Config) -> CGRect {
        // A little above the stump middle: the bowler stands up to ~2.2 stump heights tall.
        window(centreX: box.centreX, centreY: box.baseY - 1.3 * box.height, zoom: config.bowlerZoom)
    }

    static func batterRect(_ box: StumpBox, aspect: CGFloat, config: Config) -> CGRect {
        let h = box.height
        // Stump height as a fraction of frame width, for the small sideways offset.
        return window(centreX: box.centreX + 0.06 * h * aspect, centreY: box.baseY - 1.9 * h,
                      zoom: config.batterZoom)
    }

    /// A window with the frame's aspect ratio, 1/zoom of its size, kept inside the frame.
    static func window(centreX: CGFloat, centreY: CGFloat, zoom: Double) -> CGRect {
        let s = CGFloat(1 / min(6, max(1, zoom)))
        let x = min(max(0, centreX - s / 2), 1 - s)
        let y = min(max(0, centreY - s / 2), 1 - s)
        return CGRect(x: x, y: y, width: s, height: s)
    }

    /// A key shot: when (seconds from the trigger) and where (log zoom, centre).
    struct Key { var t: Double; var logZoom: Double; var cx: Double; var cy: Double
        init(_ t: Double, _ r: CGRect) {
            self.t = t; logZoom = -log(Double(r.height)); cx = Double(r.midX); cy = Double(r.midY)
        }
    }

    static func keys(meta: ClipMeta, aspect: CGFloat, config: Config) -> [Key] {
        let lead = max(0.1, config.lead)
        let end = config.hold + max(0.1, config.glide)
        let batter = batterRect(meta.stumpBox, aspect: aspect, config: config)
        switch config.style {
        case .follow:
            return [Key(-lead, full), Key(config.hold, bowlerRect(meta.stumpBox, config: config)), Key(end, batter)]
        case .batter:
            return [Key(-lead, full), Key(end, batter)]
        }
    }

    /// The window at `time` seconds into a clip. `aspect` = frame height / width.
    static func rect(at time: Double, meta: ClipMeta, aspect: CGFloat, config: Config = Config()) -> CGRect {
        let t = time - meta.triggerTime
        let k = keys(meta: meta, aspect: aspect, config: config)
        guard let first = k.first, let last = k.last else { return full }
        if t <= first.t { return full }
        if t >= last.t { return shot(zoom: last.logZoom, cx: last.cx, cy: last.cy) }
        let i = k.indices.dropLast().last { k[$0].t <= t } ?? 0
        let a = k[i], b = k[i + 1], h = b.t - a.t
        let s = (t - a.t) / h
        func v(_ j: Int, _ p: KeyPath<Key, Double>) -> Double { velocity(k, j, p) }
        func at(_ p: KeyPath<Key, Double>) -> Double {
            hermite(a[keyPath: p], v(i, p) * h, b[keyPath: p], v(i + 1, p) * h, s)
        }
        return shot(zoom: at(\.logZoom), cx: at(\.cx), cy: at(\.cy))
    }

    private static func shot(zoom logZoom: Double, cx: Double, cy: Double) -> CGRect {
        window(centreX: CGFloat(cx), centreY: CGFloat(cy), zoom: exp(logZoom))
    }

    /// Speed through key `j`: zero at the first and last (start and settle), and at a key
    /// where the motion turns back; otherwise a monotone (Fritsch–Carlson) blend of the
    /// slopes either side, so the path never overshoots a key shot.
    static func velocity(_ k: [Key], _ j: Int, _ p: KeyPath<Key, Double>) -> Double {
        guard j > 0, j < k.count - 1 else { return 0 }
        let h0 = k[j].t - k[j - 1].t, h1 = k[j + 1].t - k[j].t
        let d0 = (k[j][keyPath: p] - k[j - 1][keyPath: p]) / h0
        let d1 = (k[j + 1][keyPath: p] - k[j][keyPath: p]) / h1
        guard d0 * d1 > 0 else { return 0 }
        let w1 = 2 * h1 + h0, w2 = h1 + 2 * h0
        return (w1 + w2) / (w1 / d0 + w2 / d1)
    }

    /// Quintic Hermite from p0 to p1 with end velocities (scaled to the segment) and zero
    /// acceleration at both ends.
    static func hermite(_ p0: Double, _ m0: Double, _ p1: Double, _ m1: Double, _ s: Double) -> Double {
        let s3 = s * s * s, s4 = s3 * s, s5 = s4 * s
        let h0 = 1 - 10 * s3 + 15 * s4 - 6 * s5
        let h1 = s - 6 * s3 + 8 * s4 - 3 * s5
        let h2 = 10 * s3 - 15 * s4 + 6 * s5
        let h3 = -4 * s3 + 7 * s4 - 3 * s5
        return h0 * p0 + h1 * m0 + h2 * p1 + h3 * m1
    }
}

enum ClipZoom {
    /// A video composition that applies the zoom plan to `asset`, for playback or export.
    static func composition(for asset: AVAsset, meta: ClipMeta, config: ZoomPlan.Config) async -> AVVideoComposition? {
        try? await AVVideoComposition.videoComposition(with: asset) { request in
            let source = request.sourceImage
            let extent = source.extent
            let r = ZoomPlan.rect(at: request.compositionTime.seconds, meta: meta,
                                  aspect: extent.height / max(extent.width, 1), config: config)
            // Fractions (top-left origin) → Core Image pixels (bottom-left origin).
            let crop = CGRect(x: extent.minX + r.minX * extent.width,
                              y: extent.minY + (1 - r.maxY) * extent.height,
                              width: r.width * extent.width,
                              height: r.height * extent.height)
            let scale = extent.width / max(crop.width, 1)
            let zoomed = source.cropped(to: crop)
                .transformed(by: CGAffineTransform(translationX: -crop.minX, y: -crop.minY))
                .transformed(by: CGAffineTransform(scaleX: scale, y: scale))
                .transformed(by: CGAffineTransform(translationX: extent.minX, y: extent.minY))
                .cropped(to: extent)
            request.finish(with: zoomed, context: nil)
        }
    }

    /// Render a zoomed copy of a clip to the temp directory, for sharing.
    @MainActor
    static func export(_ clipURL: URL, preTrigger: Double? = nil) async -> URL? {
        let asset = AVURLAsset(url: clipURL)
        guard let composition = await composition(for: asset, meta: ClipMeta.load(forClip: clipURL, preTrigger: preTrigger),
                                                  config: .current),
              let session = AVAssetExportSession(asset: asset, presetName: AVAssetExportPresetHighestQuality)
        else { return nil }
        let out = FileManager.default.temporaryDirectory
            .appendingPathComponent(clipURL.deletingPathExtension().lastPathComponent + "_zoom.mp4")
        try? FileManager.default.removeItem(at: out)
        session.videoComposition = composition
        session.outputURL = out
        session.outputFileType = .mp4
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            session.exportAsynchronously { cont.resume() }
        }
        return session.status == .completed ? out : nil
    }
}
