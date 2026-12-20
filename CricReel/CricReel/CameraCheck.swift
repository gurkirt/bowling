//
//  CameraCheck.swift
//  CricReel
//
//  Two helpers for keeping the camera where the model expects it:
//
//  - FramingAdvice: while calibrating, compares the stump box with where the stumps sat in
//    the 148 phone videos the model was trained on (stump height 14–19 % of the frame
//    height, centred, base 76–90 % down) and says "move back", "turn left", …
//
//  - StumpAnchor + CameraCheck: when calibration is saved, a small grey picture of the
//    stumps and their surroundings is kept. During capture the same patch is compared with
//    the live frame every few seconds; if the scene has shifted (someone bumped or turned
//    the phone) the capture screen asks for a recalibration. Pure maths, unit-tested.
//

import Accelerate
import CoreImage
import Foundation

// MARK: - Framing advice

/// Is the camera placed like the training setups? Ranges are the middle 80 % of the
/// training videos (p10–p90), widened a little.
struct FramingAdvice: Equatable {
    enum Issue: Equatable {
        case tooClose, tooFar, turnLeft, turnRight, tiltUp, tiltDown

        var message: String {
            switch self {
            case .tooClose:  return "Move the phone back: the stumps look too big"
            case .tooFar:    return "Move the phone closer: the stumps look too small"
            case .turnLeft:  return "Turn the phone a little left to centre the stumps"
            case .turnRight: return "Turn the phone a little right to centre the stumps"
            case .tiltUp:    return "Tilt the phone up: the stumps sit too high in the picture"
            case .tiltDown:  return "Tilt the phone down: the stumps sit too low in the picture"
            }
        }
    }

    static let heightRange: ClosedRange<CGFloat> = 0.13...0.21
    static let centreRange: ClosedRange<CGFloat> = 0.44...0.56
    static let baseRange: ClosedRange<CGFloat> = 0.74...0.92

    let issues: [Issue]

    init(box: StumpBox) {
        var issues: [Issue] = []
        if box.height > Self.heightRange.upperBound { issues.append(.tooClose) }
        if box.height < Self.heightRange.lowerBound { issues.append(.tooFar) }
        // Stumps left of centre: pointing the phone left brings them to the middle.
        if box.centreX < Self.centreRange.lowerBound { issues.append(.turnLeft) }
        if box.centreX > Self.centreRange.upperBound { issues.append(.turnRight) }
        // Stumps high in the picture: tilting up moves them down.
        if box.baseY < Self.baseRange.lowerBound { issues.append(.tiltUp) }
        if box.baseY > Self.baseRange.upperBound { issues.append(.tiltDown) }
        self.issues = issues
    }

    var isGood: Bool { issues.isEmpty }

    var message: String {
        issues.first?.message ?? "Good framing: like the setups the model learned from"
    }
}

// MARK: - Stump anchor

/// A small grey picture of the stumps and their surroundings, taken when calibration is
/// saved, for noticing later that the camera has moved.
struct StumpAnchor: Codable, Equatable {
    /// The calibration it belongs to; a different box means it's out of date.
    var box: StumpBox
    /// side × side grey pixels.
    var pixels: [UInt8]

    static let side = 48
    /// How far the live frame is searched for the patch, in patch pixels each way
    /// (8 of 48 ≈ half a stump height).
    static let pad = 8

    private static let key = "stumpAnchor"

    static func load() -> StumpAnchor? {
        guard let data = UserDefaults.standard.data(forKey: key) else { return nil }
        return try? JSONDecoder().decode(StumpAnchor.self, from: data)
    }

    func save() {
        if let data = try? JSONEncoder().encode(self) { UserDefaults.standard.set(data, forKey: Self.key) }
    }

    /// The patch, in pixels of a frame of `size` (origin top-left): a square three stump
    /// heights wide, centred on the stumps, from 2.5 heights above the base to 0.5 below.
    static func region(for box: StumpBox, in size: CGSize) -> CGRect {
        let h = box.height * size.height
        let cx = box.centreX * size.width, base = box.baseY * size.height
        return CGRect(x: cx - 1.5 * h, y: base - 2.5 * h, width: 3 * h, height: 3 * h)
    }

    /// The patch grown by `pad` patch pixels each side: the area searched in a live frame.
    static func searchRegion(for box: StumpBox, in size: CGSize) -> CGRect {
        let r = region(for: box, in: size)
        let grow = r.width * CGFloat(pad) / CGFloat(side)
        return r.insetBy(dx: -grow, dy: -grow)
    }
}

enum CameraCheck {
    /// How the live frame compares with the anchor.
    struct Match: Equatable {
        /// Similarity where the stumps should be (1 = identical, 0 = unrelated).
        var stayed: Float
        /// Best similarity anywhere in the search area, and where (patch pixels).
        var best: Float
        var dx: Int
        var dy: Int

        var shift: Int { max(abs(dx), abs(dy)) }
    }

    enum Verdict: Equatable { case same, shifted, lost, unsure }

    static func verdict(_ m: Match) -> Verdict {
        if m.stayed >= 0.5 { return .same }
        // The stumps are clearly somewhere else: the camera moved.
        if m.best >= 0.6, m.shift >= 2, m.best - m.stayed >= 0.15 { return .shifted }
        // Nothing looks like the calibration (turned a lot, or something is in the way).
        if m.stayed < 0.3, m.best < 0.5 { return .lost }
        return .unsure
    }

    /// Zero-mean normalised cross-correlation of the template with every window of the
    /// search image. `search` is (side + 2·pad)² pixels. Nil when the template is too flat
    /// to compare (a dark or blank frame).
    static func match(template: [UInt8], search: [UInt8], side: Int, pad: Int) -> Match? {
        let sw = side + 2 * pad
        guard template.count == side * side, search.count == sw * sw else { return nil }
        let n = Float(side * side)
        let tMean = template.reduce(0) { $0 + Float($1) } / n
        var tCentred = [Float](repeating: 0, count: side * side)
        var tVar: Float = 0
        for i in 0..<template.count {
            let v = Float(template[i]) - tMean
            tCentred[i] = v
            tVar += v * v
        }
        guard tVar / n > 16 else { return nil }   // std below 4 grey levels
        let s = search.map(Float.init)
        // Summed-area tables give each window's sum and sum of squares in four lookups;
        // the cross term is one vectorised dot product per row (Accelerate).
        let iw = sw + 1
        var sat = [Float](repeating: 0, count: iw * iw), sat2 = sat
        for y in 0..<sw {
            var row: Float = 0, row2: Float = 0
            for x in 0..<sw {
                let v = s[y * sw + x]
                row += v; row2 += v * v
                sat[(y + 1) * iw + x + 1] = sat[y * iw + x + 1] + row
                sat2[(y + 1) * iw + x + 1] = sat2[y * iw + x + 1] + row2
            }
        }
        func box(_ t: [Float], _ ox: Int, _ oy: Int) -> Float {
            t[(oy + side) * iw + ox + side] - t[oy * iw + ox + side] - t[(oy + side) * iw + ox] + t[oy * iw + ox]
        }

        var best: Float = -1, bx = 0, by = 0, stayed: Float = -1
        s.withUnsafeBufferPointer { sp in
            tCentred.withUnsafeBufferPointer { tp in
                for oy in 0...(2 * pad) {
                    for ox in 0...(2 * pad) {
                        var cross: Float = 0
                        for y in 0..<side {
                            var d: Float = 0
                            vDSP_dotpr(sp.baseAddress! + (oy + y) * sw + ox, 1,
                                       tp.baseAddress! + y * side, 1, &d, vDSP_Length(side))
                            cross += d
                        }
                        let sum = box(sat, ox, oy), sumSq = box(sat2, ox, oy)
                        let wVar = sumSq - sum * sum / n
                        let score = wVar > 1 ? cross / (tVar * wVar).squareRoot() : 0
                        if ox == pad && oy == pad { stayed = score }
                        if score > best { best = score; bx = ox - pad; by = oy - pad }
                    }
                }
            }
        }
        return Match(stayed: stayed, best: best, dx: bx, dy: by)
    }

    /// Grey pixels of `rect` (top-left origin, pixels of `image`) scaled to side × side.
    /// Parts outside the frame are black.
    static func sample(_ image: CIImage, rect: CGRect, side: Int, context: CIContext) -> [UInt8]? {
        guard rect.width > 4, rect.height > 4 else { return nil }
        let size = image.extent.size
        let ci = CGRect(x: rect.minX, y: size.height - rect.maxY, width: rect.width, height: rect.height)
        let scaleY = CGFloat(side) / ci.height
        let out = image.composited(over: CIImage(color: .black))
            .cropped(to: ci)
            .transformed(by: CGAffineTransform(translationX: -ci.minX, y: -ci.minY))
            .applyingFilter("CILanczosScaleTransform", parameters: [
                kCIInputScaleKey: scaleY,
                kCIInputAspectRatioKey: (CGFloat(side) / ci.width) / scaleY])
            .cropped(to: CGRect(x: 0, y: 0, width: side, height: side))
        var pixels = [UInt8](repeating: 0, count: side * side)
        context.render(out, toBitmap: &pixels, rowBytes: side,
                       bounds: CGRect(x: 0, y: 0, width: side, height: side),
                       format: .L8, colorSpace: CGColorSpaceCreateDeviceGray())
        return pixels
    }
}
