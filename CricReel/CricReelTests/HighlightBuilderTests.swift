//
//  HighlightBuilderTests.swift
//  CricReelTests
//
//  Builds a reel from generated clips through the same path the Highlights screen uses,
//  with and without title cards, and checks the export exists and has the right length.
//

import XCTest
import AVFoundation
@testable import CricReel

final class HighlightBuilderTests: XCTestCase {

    private var files: [URL] = []

    override func tearDown() {
        files.forEach { try? FileManager.default.removeItem(at: $0) }
        super.tearDown()
    }

    /// A portrait H.264 clip like the app records (identity transform, 30 fps).
    private func makeClip(seconds: Double, size: CGSize = CGSize(width: 360, height: 640)) async throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("test_\(UUID().uuidString).mp4")
        files.append(url)
        let writer = try AVAssetWriter(outputURL: url, fileType: .mp4)
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: Int(size.width), AVVideoHeightKey: Int(size.height),
        ])
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: Int(size.width),
            kCVPixelBufferHeightKey as String: Int(size.height),
        ])
        writer.add(input)
        XCTAssertTrue(writer.startWriting())
        writer.startSession(atSourceTime: .zero)
        for i in 0..<Int(seconds * 30) {
            while !input.isReadyForMoreMediaData { try await Task.sleep(nanoseconds: 1_000_000) }
            var pb: CVPixelBuffer?
            CVPixelBufferPoolCreatePixelBuffer(nil, adaptor.pixelBufferPool!, &pb)
            adaptor.append(pb!, withPresentationTime: CMTime(value: CMTimeValue(i), timescale: 30))
        }
        input.markAsFinished()
        await writer.finishWriting()
        XCTAssertEqual(writer.status, .completed, "\(String(describing: writer.error))")
        return url
    }

    private func info() -> OverlayInfo {
        OverlayInfo(left: OverlaySide(title: "KW", chips: [OverlayChip("12/1", "16/1"), OverlayChip("2.3/20", "2.4/20")]),
                    right: OverlaySide(title: "ZMA", chips: []),
                    delivery: "Anil → Joys", result: "4", accent: .four)
    }

    private func duration(_ url: URL) async throws -> Double {
        try await AVURLAsset(url: url).load(.duration).seconds
    }

    func testReelWithoutCards() async throws {
        let clips = [try await makeClip(seconds: 1.5), try await makeClip(seconds: 1.5)]
        let out = FileManager.default.temporaryDirectory.appendingPathComponent("reel_\(UUID().uuidString).mp4")
        files.append(out)
        do {
            _ = try await HighlightBuilder.stitch(clips: clips.map { ReelClip(url: $0, info: info()) }, outputURL: out)
        } catch {
            XCTFail("stitch failed: \(error)")
            return
        }
        let length = try await duration(out)
        XCTAssertEqual(length, 3.0, accuracy: 0.15)
    }

    func testReelWithTitleCards() async throws {
        let clips = [try await makeClip(seconds: 1.5), try await makeClip(seconds: 1.5)]
        let out = FileManager.default.temporaryDirectory.appendingPathComponent("reel_\(UUID().uuidString).mp4")
        files.append(out)
        let cards = ReelCards(title: "KW innings highlights", teams: "Kerala Warriors v Zurich Mavericks",
                              details: "24 Oct 2026", scores: ["KW 120/4 (20.0)"], result: "KW won by 10 runs")
        do {
            _ = try await HighlightBuilder.stitch(clips: clips.map { ReelClip(url: $0, info: info()) },
                                                  outputURL: out, cards: cards)
        } catch {
            XCTFail("stitch with cards failed: \(error)")
            return
        }
        let length = try await duration(out)
        XCTAssertEqual(length, 3.0 + 2 * HighlightBuilder.cardDuration, accuracy: 0.2)
    }

    /// The real entry point: on the main actor through the shared builder.
    @MainActor
    func testBuildReelThroughBuilder() async throws {
        let clips = [try await makeClip(seconds: 1.5)]
        let name = "test_reel_\(UUID().uuidString.prefix(6))"
        let url = await HighlightBuilder.shared.buildReel(
            clips: clips.map { ReelClip(url: $0, info: info()) }, name: name,
            cards: ReelCards(title: "t", teams: "a v b", details: "", scores: [], result: nil))
        if let url { files.append(url) }
        XCTAssertNotNil(url, "buildReel returned nil: \(HighlightBuilder.shared.statusMessage ?? "")")
    }
}
