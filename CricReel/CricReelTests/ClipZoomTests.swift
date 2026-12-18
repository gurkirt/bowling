//
//  ClipZoomTests.swift
//  CricReelTests
//
//  "Follow the ball": full frame → bowler at release → batter, all within one second
//  around the trigger (lead 0.5 s each side by default).
//

import XCTest
@testable import CricReel

final class ClipZoomTests: XCTestCase {

    let box = StumpBox.typical            // centreX 0.484, baseY 0.833, height 0.182
    let aspect: CGFloat = 1920.0 / 1080.0
    let config = ZoomPlan.Config()        // bowler 1.4×, batter 3×, lead 0.5 s
    var meta: ClipMeta { ClipMeta(triggerTime: 1.0, stumpBox: box) }

    private func rect(_ t: Double) -> CGRect { ZoomPlan.rect(at: t, meta: meta, aspect: aspect, config: config) }

    func testFullFrameUntilHalfASecondBeforeRelease() {
        XCTAssertEqual(rect(0.0), ZoomPlan.full)
        XCTAssertEqual(rect(0.49), ZoomPlan.full)
        XCTAssertNotEqual(rect(0.75), ZoomPlan.full)
    }

    func testBowlerAtRelease() {
        let r = rect(1.0)
        XCTAssertEqual(r, ZoomPlan.bowlerRect(box, config: config))
        XCTAssertEqual(r.height, 1 / 1.4, accuracy: 0.001)
        XCTAssertTrue(r.contains(box.rect(in: CGSize(width: 1, height: 1))))
    }

    func testBatterHalfASecondAfterRelease() {
        let r = rect(1.5)
        XCTAssertEqual(r, ZoomPlan.batterRect(box, aspect: aspect, config: config))
        XCTAssertEqual(r.height, 1 / 3.0, accuracy: 0.001)
        // Batter's feet (1.7–2.0 stump heights above the base) are in view.
        for k in [1.7, 2.0] {
            let feetY = box.baseY - CGFloat(k) * box.height
            XCTAssertTrue(r.minY < feetY && feetY < r.maxY, "feet at \(k)")
        }
        XCTAssertTrue(r.minX < box.centreX && box.centreX < r.maxX)
        XCTAssertEqual(rect(3.0), r)   // and holds
    }

    func testZoomAmountsAndLeadAreConfigurable() {
        let c = ZoomPlan.Config(bowlerZoom: 2.0, batterZoom: 4.0, lead: 0.3)
        XCTAssertEqual(ZoomPlan.rect(at: 0.69, meta: meta, aspect: aspect, config: c), ZoomPlan.full)
        XCTAssertEqual(ZoomPlan.rect(at: 1.0, meta: meta, aspect: aspect, config: c).height, 0.5, accuracy: 0.001)
        XCTAssertEqual(ZoomPlan.rect(at: 1.3, meta: meta, aspect: aspect, config: c).height, 0.25, accuracy: 0.001)
    }

    func testTransitionsAreSmooth() {
        for t in stride(from: 0.5, to: 1.5, by: 0.02) {
            let a = rect(t), b = rect(t + 0.02)
            XCTAssertLessThan(abs(a.minY - b.minY), 0.04, "at \(t)")
            XCTAssertLessThan(abs(a.height - b.height), 0.04, "at \(t)")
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
