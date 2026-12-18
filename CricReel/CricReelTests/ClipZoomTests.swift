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
