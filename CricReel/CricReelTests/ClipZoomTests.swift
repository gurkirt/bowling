//
//  ClipZoomTests.swift
//  CricReelTests
//
//  "Follow the ball": full frame → bowler at release → a calm glide to the batter.
//

import XCTest
@testable import CricReel

final class ClipZoomTests: XCTestCase {

    let box = StumpBox.typical            // centreX 0.484, baseY 0.833, height 0.182
    let aspect: CGFloat = 1920.0 / 1080.0
    let config = ZoomPlan.Config()        // bowler 1.3×, batter 2.5×, lead 0.8 s, hold 0.15 s, glide 1.2 s
    var meta: ClipMeta { ClipMeta(triggerTime: 1.0, stumpBox: box) }

    private func rect(_ t: Double) -> CGRect { ZoomPlan.rect(at: t, meta: meta, aspect: aspect, config: config) }

    func testFullFrameUntilTheLead() {
        XCTAssertEqual(rect(0.0), ZoomPlan.full)
        XCTAssertEqual(rect(0.19), ZoomPlan.full)
        XCTAssertNotEqual(rect(0.6), ZoomPlan.full)
    }

    func testOnTheBowlerThroughTheRelease() {
        let bowler = ZoomPlan.bowlerRect(box, config: config)
        XCTAssertEqual(rect(1.0), bowler)
        XCTAssertEqual(rect(1.14), bowler)     // holds a moment after release
        XCTAssertEqual(bowler.height, 1 / 1.3, accuracy: 0.001)
        XCTAssertTrue(bowler.contains(box.rect(in: CGSize(width: 1, height: 1))))
    }

    func testOnTheBatterAfterTheGlide() {
        let batter = ZoomPlan.batterRect(box, aspect: aspect, config: config)
        XCTAssertNotEqual(rect(1.6), batter)   // still gliding
        XCTAssertEqual(rect(2.4), batter)      // 1.0 + 0.15 + 1.2
        XCTAssertEqual(rect(3.5), batter)      // and holds
        XCTAssertEqual(batter.height, 1 / 2.5, accuracy: 0.001)
        for k in [1.7, 2.0] {                  // batter's feet, in stump heights above the base
            let feetY = box.baseY - CGFloat(k) * box.height
            XCTAssertTrue(batter.minY < feetY && feetY < batter.maxY, "feet at \(k)")
        }
        XCTAssertTrue(batter.minX < box.centreX && box.centreX < batter.maxX)
    }

    func testZoomAmountsAndLeadAreConfigurable() {
        let c = ZoomPlan.Config(bowlerZoom: 2.0, batterZoom: 4.0, lead: 0.4)
        XCTAssertEqual(ZoomPlan.rect(at: 0.59, meta: meta, aspect: aspect, config: c), ZoomPlan.full)
        XCTAssertEqual(ZoomPlan.rect(at: 1.0, meta: meta, aspect: aspect, config: c).height, 0.5, accuracy: 0.001)
        XCTAssertEqual(ZoomPlan.rect(at: 1.8, meta: meta, aspect: aspect, config: c).height, 0.25, accuracy: 0.001)
    }

    func testCalmMotion() {
        // Never more than ~2% of the frame per 1/30 s frame, so it reads as a glide.
        for t in stride(from: 0.0, to: 2.6, by: 1.0 / 30) {
            let a = rect(t), b = rect(t + 1.0 / 30)
            XCTAssertLessThan(abs(a.minY - b.minY), 0.02, "at \(t)")
            XCTAssertLessThan(abs(a.minX - b.minX), 0.02, "at \(t)")
            XCTAssertLessThan(abs(a.height - b.height), 0.02, "at \(t)")
        }
    }

    func testWindowStaysInsideTheFrame() {
        let r = ZoomPlan.window(centreX: 0.98, centreY: 0.02, zoom: 3)
        XCTAssertGreaterThanOrEqual(r.minX, 0); XCTAssertLessThanOrEqual(r.maxX, 1)
        XCTAssertGreaterThanOrEqual(r.minY, 0); XCTAssertLessThanOrEqual(r.maxY, 1)
    }

    func testOldClipsAssumeOneSecondPreTrigger() {
        let missing = URL(fileURLWithPath: "/nonexistent/criclip_old.mp4")
        XCTAssertEqual(ClipMeta.load(forClip: missing).triggerTime, 1.0)
        XCTAssertEqual(ClipMeta.load(forClip: missing, preTrigger: 1.5).triggerTime, 1.5)
    }
}

final class VideoQualityTests: XCTestCase {
    func testStandardBitrates() {
        let q = VideoQuality.standard
        XCTAssertEqual(Double(q.bitRate(width: 1080, height: 1920, fps: 30)), 6_000_000, accuracy: 1)
        // 4K 60 is 8× the pixels per second but needs ~4.8× the bits, not 8×.
        let uhd60 = Double(q.bitRate(width: 2160, height: 3840, fps: 60))
        XCTAssertEqual(uhd60 / 6_000_000, pow(8, 0.75), accuracy: 0.01)
        XCTAssertLessThan(uhd60, 30_000_000)
    }

    func testFourK60ClipIsAboutAThirdOfTheOldSize() {
        // Old: H.264 at 0.2 bits per pixel = ~100 Mbps → ~56 MB for a 4.5 s clip.
        let old = 3840.0 * 2160 * 60 * 0.2 * 4.5 / 8 / 1_000_000
        let new = VideoQuality.standard.megabytes(width: 2160, height: 3840, fps: 60, seconds: 4.5)
        XCTAssertEqual(old, 56, accuracy: 1)
        XCTAssertLessThan(new, old / 3)
        XCTAssertLessThan(VideoQuality.compact.megabytes(width: 2160, height: 3840, fps: 60, seconds: 4.5), 12)
    }

    func testQualitiesAreOrdered() {
        let r = VideoQuality.allCases.map { $0.bitRate(width: 2160, height: 3840, fps: 60) }
        XCTAssertEqual(r, r.sorted())
    }
}
