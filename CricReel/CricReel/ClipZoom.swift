//
//  ClipZoom.swift
//  CricReel
//
//  "Follow the ball" playback: a digital zoom laid over a clip when it plays or is shared.
//  The recorded file is never changed.
//
//    until 0.8 s before the trigger   full frame
//    0.8 s before → the trigger       ease in on the bowler at the stumps (release)
//    the trigger → 0.15 s after       hold on the bowler through the release
//    then over 1.2 s                  glide down the pitch to the batter, then hold
//
//  Gentle zoom amounts and a soft ease-in/out keep it calm rather than busy. The lead time
//  (the glide takes 1.5× as long) and both zoom amounts are settings (Settings → Replay zoom).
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

/// Which part of the frame to show at each moment. Rects are fractions of the frame,
/// origin top-left, with the frame's own aspect ratio. Pure, unit-tested.
enum ZoomPlan {
    /// How far to zoom and when. Zoom factors are of the whole frame (2× = half the height).
    struct Config: Equatable {
        /// Zoom on the bowler at release.
        var bowlerZoom: Double = 1.3
        /// Zoom on the batter after the ball is bowled.
        var batterZoom: Double = 2.5
        /// Seconds before the trigger the zoom starts; the glide to the batter takes 1.5× this.
        var lead: Double = 0.8
        /// Seconds the view stays on the bowler after the release.
        var hold: Double = 0.15
        var glide: Double { lead * 1.5 }

        @MainActor static var current: Config {
            let s = SettingsStore.shared
            return Config(bowlerZoom: s.zoomBowler, batterZoom: s.zoomBatter, lead: s.zoomLead)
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

    /// The window at `time` seconds into a clip. `aspect` = frame height / width.
    static func rect(at time: Double, meta: ClipMeta, aspect: CGFloat, config: Config = Config()) -> CGRect {
        let t = time - meta.triggerTime
        let lead = max(0.1, config.lead)
        let bowler = bowlerRect(meta.stumpBox, config: config)
        let batter = batterRect(meta.stumpBox, aspect: aspect, config: config)
        let hold = config.hold, glide = max(0.1, config.glide)
        if t < -lead { return full }
        if t < 0 { return lerp(full, bowler, ease((t + lead) / lead)) }
        if t < hold { return bowler }
        if t < hold + glide { return lerp(bowler, batter, ease((t - hold) / glide)) }
        return batter
    }

    static func ease(_ x: Double) -> CGFloat {
        let c = min(1, max(0, x))
        return CGFloat(c * c * c * (c * (c * 6 - 15) + 10))   // smootherstep: soft start and stop
    }

    static func lerp(_ a: CGRect, _ b: CGRect, _ k: CGFloat) -> CGRect {
        CGRect(x: a.minX + (b.minX - a.minX) * k, y: a.minY + (b.minY - a.minY) * k,
               width: a.width + (b.width - a.width) * k, height: a.height + (b.height - a.height) * k)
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
