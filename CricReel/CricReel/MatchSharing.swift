//
//  MatchSharing.swift
//  CricReel
//
//  Sharing a match outside the app: the result line, a scorecard as text or an image
//  (for WhatsApp groups), and opening/closing title cards for highlight reels.
//

import SwiftUI
import AVFoundation

// MARK: - Result

extension MatchScoring {
    /// "KW won by 12 runs" / "ZMA won by 3 wickets" / "Match tied", once decided.
    static func result(for match: Match, reelNames: Bool = false) -> String? {
        guard let first = match.innings.first(where: { $0.order == 1 }),
              let second = match.innings.first(where: { $0.order == 2 }) else { return nil }
        let s1 = state(for: first, in: match)
        let s2 = state(for: second, in: match)
        func name(_ isA: Bool) -> String { reelNames ? match.teamReelName(isTeamA: isA) : match.teamName(isTeamA: isA) }
        if s2.totalRuns > s1.totalRuns {
            let allOutAt = match.lastManStands ? match.playersPerSide : match.playersPerSide - 1
            let left = max(0, allOutAt - s2.wickets)
            return "\(name(second.battingTeamIsA)) won by \(left) wicket\(left == 1 ? "" : "s")"
        }
        guard second.isComplete || match.status == .completed else { return nil }
        if s1.totalRuns > s2.totalRuns {
            let by = s1.totalRuns - s2.totalRuns
            return "\(name(first.battingTeamIsA)) won by \(by) run\(by == 1 ? "" : "s")"
        }
        return "Match tied"
    }
}

// MARK: - Scorecard as text / image

enum ScorecardShare {
    /// Plain-text summary: scores, result and the top performers of each innings.
    static func text(for match: Match, lookup: PlayerLookup) -> String {
        var lines = [header(match)]
        for isA in [true, false] {
            let s = MatchScoring.teamScore(isTeamA: isA, in: match)
            lines.append(s.batted ? "\(match.teamName(isTeamA: isA)) \(s.runs)/\(s.wickets) (\(s.overs) ov)"
                                  : "\(match.teamName(isTeamA: isA)) yet to bat")
        }
        if let r = MatchScoring.result(for: match) { lines.append(r) }
        for innings in match.innings.sorted(by: { $0.order < $1.order }) where !innings.deliveries.isEmpty {
            let team = match.teamName(isTeamA: innings.battingTeamIsA)
            let other = match.teamName(isTeamA: !innings.battingTeamIsA)
            lines.append("")
            lines.append("\(team) batting: " + topBatters(innings, lookup).joined(separator: ", "))
            lines.append("\(other) bowling: " + topBowlers(innings, lookup).joined(separator: ", "))
        }
        lines.append("")
        lines.append("Scored with CricReel")
        return lines.joined(separator: "\n")
    }

    static func header(_ match: Match) -> String {
        var parts = ["\(match.teamName(isTeamA: true)) v \(match.teamName(isTeamA: false))",
                     match.date.formatted(date: .abbreviated, time: .omitted)]
        if !match.venue.isEmpty { parts.append(match.venue) }
        return parts.joined(separator: " · ")
    }

    static func topBatters(_ innings: Innings, _ lookup: PlayerLookup, limit: Int = 3) -> [String] {
        StatsBuilder.batting(from: innings.orderedDeliveries).values
            .filter { $0.ballsFaced > 0 || $0.runs > 0 }
            .sorted { ($0.runs, -$0.ballsFaced) > ($1.runs, -$1.ballsFaced) }
            .prefix(limit)
            .map { "\(lookup.reel($0.playerID)) \($0.runs)\($0.isOut ? "" : "*") (\($0.ballsFaced))" }
    }

    static func topBowlers(_ innings: Innings, _ lookup: PlayerLookup, limit: Int = 3) -> [String] {
        StatsBuilder.bowling(from: innings.orderedDeliveries).values
            .sorted { ($0.wickets, -$0.runsConceded) > ($1.wickets, -$1.runsConceded) }
            .prefix(limit)
            .map { "\(lookup.reel($0.playerID)) \($0.wickets)-\($0.runsConceded) (\($0.oversDisplay))" }
    }

    /// Render the scorecard card to a PNG in the temp directory, for the share sheet.
    @MainActor
    static func imageFile(for match: Match, lookup: PlayerLookup) -> URL? {
        let renderer = ImageRenderer(content: ScorecardShareCard(match: match, lookup: lookup))
        renderer.scale = 3
        guard let image = renderer.uiImage, let data = image.pngData() else { return nil }
        let name = "\(match.teamReelName(isTeamA: true))_v_\(match.teamReelName(isTeamA: false))_scorecard.png"
            .replacingOccurrences(of: " ", with: "")
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(name)
        return (try? data.write(to: url)) != nil ? url : nil
    }
}

/// The scorecard image: logo, both scores, result and top performers per innings.
struct ScorecardShareCard: View {
    let match: Match
    let lookup: PlayerLookup

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 10) {
                Image("CricReelLogo").resizable().scaledToFit().frame(height: 44)
                    .clipShape(RoundedRectangle(cornerRadius: 8))
                VStack(alignment: .leading, spacing: 2) {
                    Text("\(match.teamName(isTeamA: true)) v \(match.teamName(isTeamA: false))")
                        .font(.headline)
                    Text([match.date.formatted(date: .abbreviated, time: .omitted), match.venue]
                            .filter { !$0.isEmpty }.joined(separator: " · "))
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            VStack(spacing: 6) {
                ForEach([true, false], id: \.self) { isA in
                    let s = MatchScoring.teamScore(isTeamA: isA, in: match)
                    HStack {
                        Text(match.teamName(isTeamA: isA)).font(.title3.bold())
                        Spacer()
                        Text(s.batted ? "\(s.runs)/\(s.wickets)" : "—").font(.title3.bold()).monospacedDigit()
                        if s.batted {
                            Text("(\(s.overs))").font(.subheadline).foregroundStyle(.secondary).monospacedDigit()
                        }
                    }
                }
            }
            if let r = MatchScoring.result(for: match) {
                Text(r).font(.headline).foregroundStyle(.orange)
            }
            ForEach(match.innings.sorted { $0.order < $1.order }) { innings in
                if !innings.deliveries.isEmpty {
                    Divider()
                    VStack(alignment: .leading, spacing: 4) {
                        Text("\(match.teamReelName(isTeamA: innings.battingTeamIsA)) innings")
                            .font(.subheadline.bold())
                        Text("Bat: " + ScorecardShare.topBatters(innings, lookup).joined(separator: " · "))
                        Text("Bowl: " + ScorecardShare.topBowlers(innings, lookup).joined(separator: " · "))
                    }
                    .font(.subheadline).monospacedDigit()
                }
            }
        }
        .padding(20)
        .frame(width: 380, alignment: .leading)
        .background(Color.white)
        .foregroundStyle(.black)
        .environment(\.colorScheme, .light)
    }
}

// MARK: - Reel title cards

/// Text for a highlight reel's opening and closing cards.
struct ReelCards {
    var title: String           // "KW innings highlights"
    var teams: String           // "Kerala Warriors v Zurich Mavericks Adliswil"
    var details: String         // "23 Oct 2026 · Adliswil"
    var scores: [String]        // ["KW 145/6 (20.0)", "ZMA 132/9 (20.0)"]
    var result: String?
    /// Followed players' figures (["Joys Rajan 32* (18) · …"]); shown on both cards
    /// in place of the team scores.
    var figures: [String] = []

    static func forMatch(_ match: Match, title: String, figures: [String] = []) -> ReelCards {
        let scores = [true, false].compactMap { isA -> String? in
            let s = MatchScoring.teamScore(isTeamA: isA, in: match)
            return s.batted ? "\(match.teamReelName(isTeamA: isA)) \(s.runs)/\(s.wickets) (\(s.overs))" : nil
        }
        return ReelCards(
            title: title,
            teams: "\(match.teamName(isTeamA: true)) v \(match.teamName(isTeamA: false))",
            details: [match.date.formatted(date: .abbreviated, time: .omitted), match.venue]
                .filter { !$0.isEmpty }.joined(separator: " · "),
            scores: scores,
            result: MatchScoring.result(for: match, reelNames: true),
            figures: figures)
    }
}

/// Full-frame card drawn at the reel's resolution.
struct ReelCardView: View {
    enum Kind { case opening, closing }
    let kind: Kind
    let cards: ReelCards
    let size: CGSize

    var body: some View {
        let u = size.height / 100   // 1 unit = 1 % of frame height
        ZStack {
            LinearGradient(colors: [Color(red: 0.02, green: 0.18, blue: 0.24),
                                    Color(red: 0.0, green: 0.07, blue: 0.11)],
                           startPoint: .top, endPoint: .bottom)
            VStack(spacing: 2.2 * u) {
                Image("CricReelLogo").resizable().scaledToFit()
                    .frame(width: size.width * 0.42)
                    .clipShape(RoundedRectangle(cornerRadius: 3 * u))
                    .padding(.bottom, 2 * u)
                Text(kind == .opening ? cards.title : (cards.result ?? "Highlights"))
                    .font(.system(size: 3.6 * u, weight: .heavy))
                    .foregroundStyle(kind == .closing && cards.result != nil ? .orange : .white)
                Text(cards.teams)
                    .font(.system(size: 2.4 * u, weight: .semibold))
                    .foregroundStyle(.white.opacity(0.9))
                if !cards.figures.isEmpty {
                    ForEach(cards.figures, id: \.self) { line in
                        Text(line).font(.system(size: 2.7 * u, weight: .bold)).monospacedDigit()
                            .foregroundStyle(.white)
                    }
                } else if kind == .closing {
                    ForEach(cards.scores, id: \.self) { line in
                        Text(line).font(.system(size: 3 * u, weight: .bold)).monospacedDigit()
                            .foregroundStyle(.white)
                    }
                }
                Text(cards.details)
                    .font(.system(size: 2 * u, weight: .medium))
                    .foregroundStyle(.white.opacity(0.7))
            }
            .multilineTextAlignment(.center)
            .padding(.horizontal, size.width * 0.08)
        }
        .frame(width: size.width, height: size.height)
    }
}

/// Writes a still image as a short H.264 clip so it can sit in a reel composition.
enum CardVideo {
    static func make(_ image: UIImage, size: CGSize, duration: Double) async throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("card_\(UUID().uuidString.prefix(8)).mp4")
        let writer = try AVAssetWriter(outputURL: url, fileType: .mp4)
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: Int(size.width),
            AVVideoHeightKey: Int(size.height),
        ])
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: Int(size.width),
            kCVPixelBufferHeightKey as String: Int(size.height),
        ])
        writer.add(input)
        guard writer.startWriting(), let buffer = pixelBuffer(from: image, size: size) else {
            throw HighlightBuilder.ReelError.exportSetupFailed
        }
        writer.startSession(atSourceTime: .zero)
        // A frame every half second keeps players happy with a static image.
        var t = 0.0
        while t < duration {
            while !input.isReadyForMoreMediaData { try await Task.sleep(nanoseconds: 2_000_000) }
            adaptor.append(buffer, withPresentationTime: CMTime(seconds: t, preferredTimescale: 600))
            t += 0.5
        }
        input.markAsFinished()
        writer.endSession(atSourceTime: CMTime(seconds: duration, preferredTimescale: 600))
        await writer.finishWriting()
        guard writer.status == .completed else { throw writer.error ?? HighlightBuilder.ReelError.exportFailed }
        return url
    }

    private static func pixelBuffer(from image: UIImage, size: CGSize) -> CVPixelBuffer? {
        var pb: CVPixelBuffer?
        let attrs = [kCVPixelBufferCGImageCompatibilityKey: true,
                     kCVPixelBufferCGBitmapContextCompatibilityKey: true] as CFDictionary
        guard CVPixelBufferCreate(kCFAllocatorDefault, Int(size.width), Int(size.height),
                                  kCVPixelFormatType_32BGRA, attrs, &pb) == kCVReturnSuccess,
              let buffer = pb, let cg = image.cgImage else { return nil }
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        guard let ctx = CGContext(data: CVPixelBufferGetBaseAddress(buffer),
                                  width: Int(size.width), height: Int(size.height), bitsPerComponent: 8,
                                  bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
                                  space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue
                                    | CGBitmapInfo.byteOrder32Little.rawValue) else { return nil }
        // New pixel buffers aren't zeroed: paint the whole frame before drawing the card.
        ctx.setFillColor(UIColor.black.cgColor)
        ctx.fill(CGRect(origin: .zero, size: size))
        ctx.draw(cg, in: CGRect(origin: .zero, size: size))
        return buffer
    }
}
