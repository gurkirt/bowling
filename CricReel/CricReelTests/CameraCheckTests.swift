//
//  CameraCheckTests.swift
//  CricReelTests
//
//  Camera placement: framing advice while calibrating, the camera-moved check, and the
//  heat guard's step-down rules.
//

import XCTest
@testable import CricReel

final class CameraCheckTests: XCTestCase {
    private let side = StumpAnchor.side, pad = StumpAnchor.pad

    /// Deterministic textured "scene" of w × w grey pixels.
    private func scene(_ w: Int, seed: UInt32) -> [UInt8] {
        var x = seed
        return (0..<(w * w)).map { _ in
            x = x &* 1_664_525 &+ 1_013_904_223
            return UInt8(truncatingIfNeeded: x >> 24)
        }
    }

    /// The side × side patch of `scene` (width w) whose top-left is (x, y).
    private func patch(_ scene: [UInt8], w: Int, x: Int, y: Int, size: Int) -> [UInt8] {
        var out: [UInt8] = []
        for r in 0..<size {
            let start = (y + r) * w + x
            out.append(contentsOf: scene[start..<(start + size)])
        }
        return out
    }

    // MARK: Camera moved

    func testSameViewMatchesInPlace() throws {
        let w = side + 2 * pad
        let s = scene(w, seed: 7)
        let template = patch(s, w: w, x: pad, y: pad, size: side)
        let m = try XCTUnwrap(CameraCheck.match(template: template, search: s, side: side, pad: pad))
        XCTAssertEqual(m.stayed, 1, accuracy: 0.001)
        XCTAssertEqual(m.dx, 0); XCTAssertEqual(m.dy, 0)
        XCTAssertEqual(CameraCheck.verdict(m), .same)
    }

    func testShiftedViewIsFoundAndCalledShifted() throws {
        let w = side + 2 * pad
        let s = scene(w, seed: 11)
        // The stumps were 3 px right and 2 px up of where they are now.
        let template = patch(s, w: w, x: pad + 3, y: pad - 2, size: side)
        let m = try XCTUnwrap(CameraCheck.match(template: template, search: s, side: side, pad: pad))
        XCTAssertEqual(m.dx, 3); XCTAssertEqual(m.dy, -2)
        XCTAssertEqual(m.best, 1, accuracy: 0.001)
        XCTAssertLessThan(m.stayed, 0.5)
        XCTAssertEqual(CameraCheck.verdict(m), .shifted)
    }

    func testUnrelatedViewIsLost() throws {
        let w = side + 2 * pad
        let template = patch(scene(w, seed: 3), w: w, x: pad, y: pad, size: side)
        let m = try XCTUnwrap(CameraCheck.match(template: template, search: scene(w, seed: 99), side: side, pad: pad))
        XCTAssertLessThan(m.best, 0.5)
        XCTAssertEqual(CameraCheck.verdict(m), .lost)
    }

    func testBrightnessChangeStillMatches() throws {
        let w = side + 2 * pad
        let s = scene(w, seed: 5).map { UInt8(Int($0) / 2 + 40) }   // a cloud: darker, flatter
        let template = patch(scene(w, seed: 5), w: w, x: pad, y: pad, size: side)
        let m = try XCTUnwrap(CameraCheck.match(template: template, search: s, side: side, pad: pad))
        XCTAssertEqual(CameraCheck.verdict(m), .same)
    }

    func testFlatTemplateIsNotCompared() {
        let w = side + 2 * pad
        let flat = [UInt8](repeating: 30, count: side * side)
        XCTAssertNil(CameraCheck.match(template: flat, search: scene(w, seed: 1), side: side, pad: pad))
    }

    func testAnchorRegionSurroundsTheStumps() {
        let size = CGSize(width: 1080, height: 1920)
        let box = StumpBox.typical
        let stumps = box.rect(in: size), region = StumpAnchor.region(for: box, in: size)
        XCTAssertTrue(region.contains(stumps))
        XCTAssertEqual(region.width, region.height, accuracy: 0.001)
        let search = StumpAnchor.searchRegion(for: box, in: size)
        XCTAssertEqual(search.width / region.width,
                       CGFloat(side + 2 * pad) / CGFloat(side), accuracy: 0.001)
    }

    // MARK: Framing advice

    func testTypicalSetupIsGood() {
        XCTAssertTrue(FramingAdvice(box: .typical).isGood)
    }

    func testAdviceDirections() {
        var b = StumpBox.typical
        b.height = 0.26
        XCTAssertEqual(FramingAdvice(box: b).issues, [.tooClose])
        b = .typical; b.height = 0.10
        XCTAssertEqual(FramingAdvice(box: b).issues, [.tooFar])
        b = .typical; b.centreX = 0.38     // stumps left of centre
        XCTAssertEqual(FramingAdvice(box: b).issues, [.turnLeft])
        b = .typical; b.centreX = 0.62
        XCTAssertEqual(FramingAdvice(box: b).issues, [.turnRight])
        b = .typical; b.baseY = 0.68       // stumps high in the picture
        XCTAssertEqual(FramingAdvice(box: b).issues, [.tiltUp])
        b = .typical; b.baseY = 0.96
        XCTAssertEqual(FramingAdvice(box: b).issues, [.tiltDown])
    }

    // MARK: Heat guard

    func testHeatStepsDownOnlyWhenItHelps() {
        let uhd60 = RecordingConfiguration(resolution: .uhd4k, frameRate: .fps60)
        let hd60 = RecordingConfiguration(resolution: .hd1080, frameRate: .fps60)
        let hd30 = RecordingConfiguration(resolution: .hd1080, frameRate: .fps30)
        XCTAssertEqual(CaptureRig.heatStep(for: .fair, settings: uhd60, current: .none), .none)
        XCTAssertEqual(CaptureRig.heatStep(for: .serious, settings: uhd60, current: .none), .hd)
        XCTAssertEqual(CaptureRig.heatStep(for: .serious, settings: hd60, current: .none), .none)
        XCTAssertEqual(CaptureRig.heatStep(for: .critical, settings: hd60, current: .none), .hd30)
        XCTAssertEqual(CaptureRig.heatStep(for: .critical, settings: hd30, current: .none), .none)
        // Never steps back up while the screen is open.
        XCTAssertEqual(CaptureRig.heatStep(for: .nominal, settings: uhd60, current: .hd), .hd)
    }

    func testHeatConfiguration() {
        let cfg = RecordingConfiguration(resolution: .uhd4k, frameRate: .fps60, quality: .high,
                                         preTriggerDuration: 1.5, postTriggerDuration: 3, cooldownDuration: 6)
        XCTAssertEqual(CaptureRig.configuration(cfg, heat: .none), cfg)
        let hd = CaptureRig.configuration(cfg, heat: .hd)
        XCTAssertEqual(hd.resolution, .hd1080); XCTAssertEqual(hd.frameRate, .fps60)
        XCTAssertEqual(hd.quality, .high); XCTAssertEqual(hd.postTriggerDuration, 3)
        let hd30 = CaptureRig.configuration(cfg, heat: .hd30)
        XCTAssertEqual(hd30.resolution, .hd1080); XCTAssertEqual(hd30.frameRate, .fps30)
    }
}
