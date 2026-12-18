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
    let config = ZoomPlan.Config()        // follow: bowler 1.3×, batter 1.8×, lead 0.8 s, hold 0.15 s, glide 1.2 s
    var meta: ClipMeta { ClipMeta(triggerTime: 1.0, stumpBox: box) }

    private func rect(_ t: Double, _ c: ZoomPlan.Config? = nil) -> CGRect {
        ZoomPlan.rect(at: t, meta: meta, aspect: aspect, config: c ?? config)
    }

    private func assertRect(_ a: CGRect, _ b: CGRect, _ msg: String = "", line: UInt = #line) {
        for (x, y) in [(a.minX, b.minX), (a.minY, b.minY), (a.width, b.width)] {
            XCTAssertEqual(x, y, accuracy: 0.0005, msg, line: line)
        }
    }

    func testFullFrameUntilTheLead() {
        XCTAssertEqual(rect(0.0), ZoomPlan.full)
        XCTAssertEqual(rect(0.19), ZoomPlan.full)
        XCTAssertNotEqual(rect(0.6), ZoomPlan.full)
    }

    func testPassesTheBowlerAtRelease() {
        let bowler = ZoomPlan.bowlerRect(box, config: config)
        assertRect(rect(1.15), bowler)
        XCTAssertEqual(bowler.height, 1 / 1.3, accuracy: 0.001)
        XCTAssertTrue(bowler.contains(box.rect(in: CGSize(width: 1, height: 1))))
    }

    func testNeverStopsBetweenStartAndBatter() {
        // The old plan stopped dead on the bowler; the camera now keeps moving throughout.
        for t in stride(from: 0.25, to: 2.3, by: 1.0 / 60) {
            let a = rect(t), b = rect(t + 1.0 / 60)
            let moved = abs(a.minY - b.minY) + abs(a.minX - b.minX) + abs(a.height - b.height)
            XCTAssertGreaterThan(moved, 0.00005, "stalled at \(t)")
        }
    }

    func testOnTheBatterAfterTheGlide() {
        let batter = ZoomPlan.batterRect(box, aspect: aspect, config: config)
        XCTAssertNotEqual(rect(1.6), batter)   // still moving
        assertRect(rect(2.35), batter)         // 1.0 + 0.15 + 1.2
        assertRect(rect(3.5), batter)          // and holds
        XCTAssertEqual(batter.height, 1 / 1.8, accuracy: 0.001)
        for k in [1.7, 2.0] {                  // batter's feet, in stump heights above the base
            let feetY = box.baseY - CGFloat(k) * box.height
            XCTAssertTrue(batter.minY < feetY && feetY < batter.maxY, "feet at \(k)")
        }
        XCTAssertTrue(batter.minX < box.centreX && box.centreX < batter.maxX)
    }

    func testZoomGrowsEvenlyNotRushingAtTheEnd() {
        // Zoom rate (log scale) late in the move is no faster than mid-move.
        func rate(_ t: Double) -> Double { abs(log(Double(rect(t).height / rect(t + 0.02).height))) }
        XCTAssertLessThan(rate(2.15), rate(1.4))
    }

    func testBatterOnlyIsOneSlowPushIn() {
        var c = config; c.style = .batter
        XCTAssertEqual(rect(0.19, c), ZoomPlan.full)    // starts 0.8 s before the trigger
        XCTAssertNotEqual(rect(0.4, c), ZoomPlan.full)
        assertRect(rect(2.35, c), ZoomPlan.batterRect(box, aspect: aspect, config: c))
        // Zoom only ever grows: no stop-start.
        var last = 1.0
        for t in stride(from: 0.3, to: 2.3, by: 1.0 / 30) {
            let h = Double(rect(t, c).height)
            XCTAssertLessThan(h, last, "at \(t)"); last = h
        }
    }

    func testZoomAmountsAndLeadAreConfigurable() {
        let c = ZoomPlan.Config(bowlerZoom: 2.0, batterZoom: 4.0, lead: 0.4)
        XCTAssertEqual(rect(0.59, c), ZoomPlan.full)
        XCTAssertEqual(rect(1.15, c).height, 0.5, accuracy: 0.001)
        XCTAssertEqual(rect(1.8, c).height, 0.25, accuracy: 0.001)
    }

    func testCalmMotion() {
        // Never more than ~1.5% of the frame per 1/30 s frame, so it reads as a glide.
        for style in ZoomStyle.allCases {
            var c = config; c.style = style
            for t in stride(from: 0.0, to: 2.6, by: 1.0 / 30) {
                let a = rect(t, c), b = rect(t + 1.0 / 30, c)
                XCTAssertLessThan(abs(a.minY - b.minY), 0.015, "\(style) at \(t)")
                XCTAssertLessThan(abs(a.minX - b.minX), 0.015, "\(style) at \(t)")
                XCTAssertLessThan(abs(a.height - b.height), 0.015, "\(style) at \(t)")
            }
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
