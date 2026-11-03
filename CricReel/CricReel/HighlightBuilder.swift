//
//  HighlightBuilder.swift
//  CricReel
//
//  Stitches per-ball clips into highlight reels with a two-line delivery overlay burned
//  into the top of each clip. All rendering runs off the scoring path (async).
//

import Foundation
import AVFoundation
import UIKit
import SwiftUI
import Combine

/// A clip plus the caption content to burn onto it.
struct ReelClip {
    let url: URL
    let info: OverlayInfo
}

@MainActor
final class HighlightBuilder: ObservableObject {
    static let shared = HighlightBuilder()

    @Published var isBuilding = false
    @Published var statusMessage: String?
    @Published var lastReelURL: URL?

    private init() {}

    /// Innings highlights reel, rebuilt at each over end from every tagged delivery so
    /// far. Always writes the same file — "<TEAM>_innings.mp4" — so it grows in place.
    func buildInningsReel(match: Match, innings: Innings, lookup: PlayerLookup) {
        let clips = reelClips(from: innings.orderedDeliveries.filter { !$0.highlightTags.isEmpty },
                              match: match, lookup: lookup)
        guard !clips.isEmpty else { return }
        let team = match.teamReelName(isTeamA: innings.battingTeamIsA)
            .replacingOccurrences(of: " ", with: "")
        let out = ClipStore.highlightsDirectory.appendingPathComponent("\(team)_innings.mp4")
        render(clips: clips, output: out, cards: ReelCards.forMatch(match, title: "\(team) innings highlights"),
               doneMessage: "\(team) innings reel updated")
    }

    /// Build a reel from explicit clips (gathered by the caller). Returns the URL, or nil.
    /// The name is used as-is ("<name>.mp4") and overwrites any previous build.
    func buildReel(clips: [ReelClip], name: String, cards: ReelCards? = nil) async -> URL? {
        guard !clips.isEmpty else { return nil }
        let out = ClipStore.highlightsDirectory.appendingPathComponent("\(name).mp4")
        isBuilding = true
        statusMessage = "Building reel…"
        do {
            let result = try await Self.stitch(clips: clips, outputURL: out, cards: cards)
            await saveToPhotosIfEnabled(result)
            isBuilding = false; statusMessage = "Reel ready"; lastReelURL = result
            return result
        } catch {
            isBuilding = false; statusMessage = "Reel failed: \(error.localizedDescription)"
            return nil
        }
    }

    /// Map deliveries (that have an existing clip) to ReelClips with caption content.
    /// `focus` swaps the team score strip for a batter's / bowler's running figures.
    func reelClips(from deliveries: [Delivery], match: Match, lookup: PlayerLookup,
                   focus: OverlayFocus = .none) -> [ReelClip] {
        deliveries.compactMap { d in
            guard let name = d.clipFilename, ClipStore.clipExists(name) else { return nil }
            return ReelClip(url: ClipStore.url(forClip: name),
                            info: ClipOverlay.info(for: d, match: match, lookup: lookup, focus: focus))
        }
    }

    /// Export a single clip with the caption burned in, to a temporary file for sharing.
    /// The stored clip stays raw; the caption is only baked here, on demand.
    func exportCaptionedClip(_ clip: ReelClip) async -> URL? {
        let out = FileManager.default.temporaryDirectory
            .appendingPathComponent("cricreel_share_\(shortID()).mp4")
        return try? await Self.stitch(clips: [clip], outputURL: out)
    }

    // MARK: - Internal

    private func render(clips: [ReelClip], output: URL, cards: ReelCards?, doneMessage: String) {
        isBuilding = true
        statusMessage = "Building reel…"
        Task {
            do {
                let result = try await Self.stitch(clips: clips, outputURL: output, cards: cards)
                await self.saveToPhotosIfEnabled(result)
                self.lastReelURL = result
                self.statusMessage = doneMessage
            } catch {
                self.statusMessage = "Reel failed: \(error.localizedDescription)"
            }
            self.isBuilding = false
        }
    }

    private func shortID() -> String { String(UUID().uuidString.prefix(6)) }

    /// Settings → Highlights → "Save reels to Photos".
    private func saveToPhotosIfEnabled(_ url: URL) async {
        guard SettingsStore.shared.autoSaveReelsToPhotos else { return }
        _ = await PhotoSaver.save([url])
    }

    // MARK: - Stitching + overlay burn-in

    /// Duration of the opening / closing title cards.
    nonisolated static let cardDuration = 2.5

    nonisolated static func stitch(clips: [ReelClip], outputURL: URL,
                                   cards: ReelCards? = nil) async throws -> URL {
        let composition = AVMutableComposition()
        guard let videoTrack = composition.addMutableTrack(
            withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid) else {
            throw ReelError.trackCreationFailed
        }
        // Clips recorded with sound keep it; cards (and silent clips) leave gaps.
        let audioTrack = composition.addMutableTrack(withMediaType: .audio,
                                                     preferredTrackID: kCMPersistentTrackID_Invalid)

        // Load the clips first: the title cards are drawn at the clips' native size.
        // Keep each AVURLAsset alive with its track — a track whose asset has been freed
        // can still be inserted, but the export then fails (AVFoundation -11800 / -12780).
        var loaded: [(asset: AVURLAsset, track: AVAssetTrack, audio: AVAssetTrack?, duration: CMTime, clip: ReelClip)] = []
        var naturalSize = CGSize(width: 1080, height: 1920)
        var preferred = CGAffineTransform.identity
        for clip in clips {
            let asset = AVURLAsset(url: clip.url)
            guard let src = try await asset.loadTracks(withMediaType: .video).first else { continue }
            let audio = try await asset.loadTracks(withMediaType: .audio).first
            loaded.append((asset, src, audio, try await asset.load(.duration), clip))
            naturalSize = try await src.load(.naturalSize)
            preferred = try await src.load(.preferredTransform)
        }

        var cardFiles: [URL] = []
        var cardAssets: [AVURLAsset] = []
        defer { cardFiles.forEach { try? FileManager.default.removeItem(at: $0) } }
        func insertCard(_ kind: ReelCardView.Kind, at time: CMTime) async throws -> CMTime {
            guard let cards, preferred == .identity, !loaded.isEmpty else { return .zero }
            let size = naturalSize
            let image = await MainActor.run { () -> UIImage? in
                let renderer = ImageRenderer(content: ReelCardView(kind: kind, cards: cards, size: size))
                renderer.scale = 1
                return renderer.uiImage
            }
            guard let image else { return .zero }
            let url = try await CardVideo.make(image, size: size, duration: cardDuration)
            cardFiles.append(url)
            let asset = AVURLAsset(url: url)
            cardAssets.append(asset)
            guard let track = try await asset.loadTracks(withMediaType: .video).first else { return .zero }
            let duration = try await asset.load(.duration)
            try videoTrack.insertTimeRange(CMTimeRange(start: .zero, duration: duration), of: track, at: time)
            return duration
        }

        var cursor = try await insertCard(.opening, at: .zero)
        var segments: [(start: CMTime, duration: CMTime, clip: ReelClip)] = []
        for item in loaded {
            try videoTrack.insertTimeRange(CMTimeRange(start: .zero, duration: item.duration),
                                           of: item.track, at: cursor)
            if let audio = item.audio, let audioTrack {
                let range = try await audio.load(.timeRange)
                    .intersection(CMTimeRange(start: .zero, duration: item.duration))
                if range.duration > .zero {
                    try? audioTrack.insertTimeRange(range, of: audio, at: CMTimeAdd(cursor, range.start))
                }
            }
            segments.append((cursor, item.duration, item.clip))
            cursor = CMTimeAdd(cursor, item.duration)
        }
        if !segments.isEmpty {
            cursor = CMTimeAdd(cursor, try await insertCard(.closing, at: cursor))
        }
        let rect = CGRect(origin: .zero, size: naturalSize).applying(preferred)
        let sourceSize = CGSize(width: abs(rect.width), height: abs(rect.height))

        guard cursor > .zero else { throw ReelError.noUsableClips }
        if let audioTrack, audioTrack.segments.isEmpty { composition.removeTrack(audioTrack) }
        videoTrack.preferredTransform = preferred

        // Reels are for sharing: cap the export at HD (1080 short side) and 30 fps.
        // 4K source clips are scaled down; HD clips pass through unchanged.
        let downScale = min(1.0,
                            1080.0 / min(sourceSize.width, sourceSize.height),
                            1920.0 / max(sourceSize.width, sourceSize.height))
        let even = { (v: CGFloat) in (v / 2).rounded(.down) * 2 }
        let renderSize = downScale < 1
            ? CGSize(width: even(sourceSize.width * downScale), height: even(sourceSize.height * downScale))
            : sourceSize

        // Overlays are drawn once per clip as two stills (before / after the reveal) and
        // composited per frame with Core Image. (The Core Animation tool this replaces
        // fails in the simulator and is fragile on device.)
        let revealDelay = await MainActor.run { SettingsStore.shared.overlayRevealDelay }
        let overlays: [SegmentOverlay] = segments.map { seg in
            let start = seg.start.seconds, end = start + seg.duration.seconds
            let reveal = start + min(max(0.2, revealDelay), max(0.2, end - start - 1.0))
            let info = seg.clip.info
            return SegmentOverlay(
                start: start, end: end, reveal: reveal,
                chipsBefore: CIImage(cgImage: overlayImage(info, size: renderSize, part: .chips(revealed: false))),
                chipsAfter: CIImage(cgImage: overlayImage(info, size: renderSize, part: .chips(revealed: true))),
                delivery: CIImage(cgImage: overlayImage(info, size: renderSize, part: .delivery)),
                result: CIImage(cgImage: overlayImage(info, size: renderSize, part: .result)))
        }
        let scale = CGAffineTransform(scaleX: downScale, y: downScale)

        let videoComposition = try await AVMutableVideoComposition.videoComposition(with: composition) { request in
            var frame = request.sourceImage
            if downScale < 1 { frame = frame.transformed(by: scale) }
            frame = frame.cropped(to: CGRect(origin: .zero, size: renderSize))
            let t = request.compositionTime.seconds
            if let o = overlays.first(where: { t >= $0.start && t < $0.end }) {
                if t < o.reveal {
                    // Before the reveal: score as it was, plus "Bowler → Batter".
                    frame = o.delivery.composited(over: o.chipsBefore.composited(over: frame))
                } else {
                    // At the reveal the chips flip at once; the result fades in over 0.25 s.
                    let alpha = min(1, (t - o.reveal) / 0.25)
                    let result = alpha >= 1 ? o.result : o.result.applyingFilter("CIColorMatrix", parameters: [
                        "inputAVector": CIVector(x: 0, y: 0, z: 0, w: CGFloat(alpha))])
                    frame = result.composited(over: o.chipsAfter.composited(over: frame))
                }
            }
            request.finish(with: frame, context: nil)
        }
        videoComposition.renderSize = renderSize
        videoComposition.frameDuration = CMTime(value: 1, timescale: 30)

        try? FileManager.default.removeItem(at: outputURL)
        guard let export = AVAssetExportSession(
            asset: composition, presetName: AVAssetExportPresetHighestQuality) else {
            throw ReelError.exportSetupFailed
        }
        export.outputURL = outputURL
        export.outputFileType = .mp4
        export.videoComposition = videoComposition
        export.shouldOptimizeForNetworkUse = true

        return try await withCheckedThrowingContinuation { continuation in
            export.exportAsynchronously {
                switch export.status {
                case .completed: continuation.resume(returning: outputURL)
                case .failed, .cancelled: continuation.resume(throwing: export.error ?? ReelError.exportFailed)
                default: continuation.resume(throwing: ReelError.exportFailed)
                }
            }
        }
    }

    /// One clip's place in the reel and its overlay layers.
    private struct SegmentOverlay {
        let start: Double, end: Double, reveal: Double
        let chipsBefore: CIImage, chipsAfter: CIImage, delivery: CIImage, result: CIImage
    }

    /// The separately composited parts of a clip's overlay.
    enum OverlayPart { case chips(revealed: Bool), delivery, result }

    // MARK: - Overlay drawing

    /// Full-frame overlay, mirroring the in-app design: white score chips along the top
    /// (left side's title over its chips, right side mirrored), and either
    /// "Bowler → Batter" (before the reveal) or the result in big accent-coloured letters
    /// (after), 22 % down the frame. Drawn with UIKit (top-left origin), transparent.
    nonisolated static func overlayImage(_ info: OverlayInfo, size: CGSize, part: OverlayPart) -> CGImage {
        let W = size.width, H = size.height
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        format.opaque = false
        let image = UIGraphicsImageRenderer(size: size, format: format).image { _ in
          switch part {
          case .chips(let revealed):
            // Score chips — sized to match the in-app clip overlay proportions.
            let teamChipH = H * 0.048, chipH = H * 0.040
            let teamFont = UIFont.systemFont(ofSize: H * 0.027, weight: .bold)
            let chipFont = UIFont.monospacedDigitSystemFont(ofSize: H * 0.022, weight: .semibold)
            let margin = W * 0.07, gap = W * 0.012
            let row1Y = H * 0.045
            let row2Y = row1Y + teamChipH + H * 0.008

            for (side, leading) in [(info.left, true), (info.right, false)] where !side.isEmpty {
                // Title chip on top, value chips beneath; the right side is mirrored.
                let titleW = chipWidth([side.title], font: teamFont, height: teamChipH)
                drawChip(side.title, font: teamFont, height: teamChipH,
                         at: CGPoint(x: leading ? margin : W - margin - titleW, y: row1Y))
                // Same width before and after so a chip doesn't jump at the reveal.
                let widths = side.chips.map { chipWidth([$0.before, $0.after], font: chipFont, height: chipH) }
                var x = leading ? margin : W - margin - (widths.reduce(0, +) + gap * CGFloat(max(0, widths.count - 1)))
                for (c, w) in zip(side.chips, widths) {
                    drawChip(c.text(revealed: revealed), font: chipFont, height: chipH,
                             at: CGPoint(x: x, y: row2Y), width: w)
                    x += w + gap
                }
            }

          // Centre text, 22 % down: delivery before the reveal, the result after.
          case .delivery:
            drawCentered(info.delivery, font: .systemFont(ofSize: H * 0.029, weight: .semibold),
                         color: .white, centerY: H * 0.22, width: W)
          case .result:
            let color: UIColor = info.accent == .neutral ? .white : info.accent.uiColor
            let font = UIFont.systemFont(ofSize: info.result.count > 8 ? H * 0.052 : H * 0.075, weight: .heavy)
            drawCentered(info.result, font: font, color: color, centerY: H * 0.22, width: W)
          }
        }
        return image.cgImage!
    }

    private nonisolated static func chipWidth(_ texts: [String], font: UIFont, height: CGFloat) -> CGFloat {
        let textW = texts.map { ceil(($0 as NSString).size(withAttributes: [.font: font]).width) }.max() ?? 0
        return textW + height * 0.38 * 2
    }

    /// A white rounded chip with centred black text.
    private nonisolated static func drawChip(_ text: String, font: UIFont, height: CGFloat,
                                             at origin: CGPoint, width: CGFloat? = nil) {
        let w = width ?? chipWidth([text], font: font, height: height)
        let rect = CGRect(origin: origin, size: CGSize(width: w, height: height))
        UIColor.white.setFill()
        UIBezierPath(roundedRect: rect, cornerRadius: height * 0.2).fill()
        let style = NSMutableParagraphStyle()
        style.alignment = .center
        let attrs: [NSAttributedString.Key: Any] = [.font: font, .foregroundColor: UIColor.black, .paragraphStyle: style]
        let textH = font.lineHeight
        (text as NSString).draw(in: CGRect(x: rect.minX, y: rect.midY - textH / 2, width: w, height: textH),
                                withAttributes: attrs)
    }

    /// Bright text with a strong soft shadow, centred horizontally at `centerY`.
    private nonisolated static func drawCentered(_ text: String, font: UIFont, color: UIColor,
                                                 centerY: CGFloat, width: CGFloat) {
        let shadow = NSShadow()
        shadow.shadowColor = UIColor.black.withAlphaComponent(0.9)
        shadow.shadowBlurRadius = font.pointSize * 0.25
        shadow.shadowOffset = CGSize(width: 0, height: font.pointSize * 0.05)
        let style = NSMutableParagraphStyle()
        style.alignment = .center
        style.lineBreakMode = .byTruncatingTail
        let attrs: [NSAttributedString.Key: Any] = [.font: font, .foregroundColor: color,
                                                    .shadow: shadow, .paragraphStyle: style]
        let h = font.lineHeight * 1.2
        (text as NSString).draw(in: CGRect(x: width * 0.05, y: centerY - h / 2, width: width * 0.9, height: h),
                                withAttributes: attrs)
    }

    enum ReelError: LocalizedError {
        case trackCreationFailed, noUsableClips, exportSetupFailed, exportFailed
        var errorDescription: String? {
            switch self {
            case .trackCreationFailed: return "Could not create video track."
            case .noUsableClips:       return "No usable clips to stitch."
            case .exportSetupFailed:   return "Could not set up export."
            case .exportFailed:        return "Export failed."
            }
        }
    }
}
