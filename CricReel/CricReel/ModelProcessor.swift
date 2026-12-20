//
//  ModelProcessor.swift
//  CricReel
//
//  Runs the bundled CoreML cricket-action classifier on each camera frame.
//  Pre-processes: two crops beside the calibrated stumps (StumpCalibration.swift), the right
//  one mirrored, each resized to 160×256 and packed as one NCHW float32 batch of 2.
//  A frame's action score is the higher of the two crops'.
//  Publishes the two crops side by side as the preview (exactly what the model sees).
//  Sliding-window trigger: ≥N of last W frames favour "action" → fires onTriggerDetected.
//  A window one frame short of a trigger that doesn't become one within half a second
//  fires onNearMiss (kept as a clip for review: was it a missed ball?).
//  Crops are cut and scored on the model's queue, one frame at a time: when the model is
//  still busy the frame is skipped, so the camera thread never waits.
//  Also watches for the camera moving since calibration (CameraCheck).
//

import CoreML
import AVFoundation
import CoreImage
import UIKit
import Accelerate

class ModelProcessor: ObservableObject {
    @Published var isModelLoaded = false
    /// Downscaled full camera frame for the live UI, published while `publishesPreview` is
    /// set, whether or not the model is running (it stays live through recording and cooldown).
    @Published var previewImage: UIImage?
    var publishesPreview = false {
        didSet {
            if oldValue && !publishesPreview { DispatchQueue.main.async { self.previewImage = nil } }
        }
    }
    /// Preview frames render off the camera thread, one at a time, ~8 per second.
    private let previewQueue = DispatchQueue(label: "cricreel.preview", qos: .userInitiated)
    private var previewBusy = false            // previewLock
    private let previewLock = NSLock()
    private var lastPreviewTime: CFTimeInterval = 0
    /// Downscaled full camera frame, published while `publishesFullFrame` is set (calibration).
    @Published var fullFramePreview: UIImage?
    var publishesFullFrame = false
    /// Latest scores. Deliberately not @Published: they change ~30×/s and nothing displays
    /// them, so publishing would redraw the whole capture screen every frame.
    var lastActionScore: Float = 0
    var lastNoActionScore: Float = 0

    /// Set on the main thread. Every start/stop begins a new "generation": inference
    /// results still in flight from before the change are discarded, so votes from the
    /// previous ball can never carry over into the next trigger window.
    @Published var isRunning: Bool = true {
        didSet {
            guard isRunning != oldValue else { return }
            generationLock.lock(); generation &+= 1; generationLock.unlock()
            recentActionWins.removeAll()
            lastScores.removeAll()
            pendingNearMiss = nil
            if !isRunning {
                logPeriodSummary(ended: "stopped")
                lastActionScore = 0
                lastNoActionScore = 0
            }
        }
    }
    private var generation = 0
    private let generationLock = NSLock()
    private var currentGeneration: Int {
        generationLock.lock(); defer { generationLock.unlock() }; return generation
    }
    @Published var computeUnitsLabel: String = ""

    // Configurable trigger settings
    @Published var windowSize: Int = 8 {
        didSet { DispatchQueue.main.async { self.recentActionWins.removeAll() } }
    }
    @Published var requiredActionCount: Int = 4
    @Published var scoreThreshold: Double = 0.4
    @Published var inferenceFrameInterval: Int = 1
    /// Where the stumps are; set by the calibration screen, read on the capture thread.
    var stumpBox: StumpBox {
        get { stumpLock.lock(); defer { stumpLock.unlock() }; return _stumpBox }
        set { stumpLock.lock(); _stumpBox = newValue; stumpLock.unlock() }
    }
    private var _stumpBox = StumpBox.load()
    private let stumpLock = NSLock()

    /// Inference ceiling. Detection quality doesn't improve past ~30 scored frames/sec,
    /// so at 60 fps capture every other frame is skipped to save ANE/GPU power.
    private let maxInferenceFPS: Double = 30
    private var lastInferenceTime: CFTimeInterval = 0

    private var recentActionWins: [Bool] = []
    /// Per watching period (main thread), for telemetry: did a missed ball come close?
    private var periodFrames = 0
    private var periodPeak: Float = 0
    private var periodBestWins = 0
    private var inNearMiss = false
    private var lastScores: [Float] = []
    private var model: MLModel?
    private let inputFeatureName = "image"
    private var outputFeatureName = "var_734"

    private let visionQueue = DispatchQueue(label: "cricreel.model.queue", qos: .userInteractive)
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])
    private var frameCounter = 0
    private var inferenceCounter = 0
    private var fullFrameCounter = 0

    /// A delivery: fires with the model's scores of the last ~3 s (capture clock).
    var onTriggerDetected: (([ScorePoint]) -> Void)?
    /// A lone near-miss, decided `ago` seconds (capture clock) after it happened.
    var onNearMiss: ((_ ago: Double, _ scores: [ScorePoint]) -> Void)?

    /// One inference at a time (inferenceLock).
    private var inferenceBusy = false
    private let inferenceLock = NSLock()
    /// Recent scores on the capture clock, main thread.
    private var trace: [ScorePoint] = []
    private let traceSeconds = 3.0
    /// Capture time of a near-miss still waiting to see if it becomes a trigger.
    private var pendingNearMiss: Double?

    // Camera-moved check (CameraCheck). `anchor` and the request flag: anchorLock.
    /// The camera seems to have moved since calibration: ask for a recalibration.
    @Published private(set) var cameraMoved = false
    private var anchor = StumpAnchor.load()
    private var anchorRequested = false
    private let anchorLock = NSLock()
    private let checkQueue = DispatchQueue(label: "cricreel.cameracheck", qos: .utility)
    private var checkBusy = false               // anchorLock
    private var lastCheckTime: CFTimeInterval = 0
    private var shiftedStreak = 0, lostStreak = 0   // main
    private let checkInterval: CFTimeInterval = 3

    init() {
        loadModel()
    }

    // MARK: - Model Loading

    private func loadModel() {
        let loadQueue = DispatchQueue(label: "cricreel.model.load", qos: .userInitiated)
        loadQueue.async { [weak self] in
            guard let self else { return }
            for bundle in [Bundle.main, Bundle(for: ModelProcessor.self)] {
                if let url = bundle.url(forResource: "fastvit_sa12_s04", withExtension: "mlpackage") {
                    self.tryLoad(url: url); return
                }
                if let url = bundle.url(forResource: "fastvit_sa12_s04", withExtension: "mlmodelc") {
                    self.tryLoad(url: url); return
                }
            }
            print("❌ [CricReel] fastvit_sa12_s04.mlpackage not found in bundle")
        }
    }

    private func tryLoad(url: URL) {
        do {
            let cfg = MLModelConfiguration()
            cfg.computeUnits = .all
            let loaded = try MLModel(contentsOf: url, configuration: cfg)
            readOutputNameFromMetadata(loaded)
            let label = Self.computeUnitsString(cfg.computeUnits)
            DispatchQueue.main.async { [weak self] in
                self?.model = loaded
                self?.isModelLoaded = true
                self?.computeUnitsLabel = label
                print("✅ [CricReel] Model loaded: \(url.lastPathComponent) | compute: \(label)")
            }
        } catch {
            print("❌ [CricReel] Failed to load model at \(url.lastPathComponent): \(error)")
        }
    }

    private func readOutputNameFromMetadata(_ model: MLModel) {
        if let user = model.modelDescription.metadata[.creatorDefinedKey] as? [String: String],
           let name = user["output_name"], !name.isEmpty {
            outputFeatureName = name
        }
    }

    private static func computeUnitsString(_ units: MLComputeUnits) -> String {
        switch units {
        case .all:                return "ANE + GPU + CPU"
        case .cpuAndNeuralEngine: return "ANE + CPU"
        case .cpuAndGPU:          return "GPU + CPU"
        case .cpuOnly:            return "CPU Only"
        @unknown default:         return "Auto"
        }
    }

    // MARK: - Frame Processing

    func processFrame(_ sampleBuffer: CMSampleBuffer) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let image = CIImage(cvPixelBuffer: pixelBuffer)
        publishFullFrameIfNeeded(image)
        publishPreviewIfNeeded(image)
        captureAnchorIfRequested(image)
        checkCameraIfDue(image)
        guard isModelLoaded, isRunning, let model else { return }

        inferenceCounter &+= 1
        guard inferenceCounter % max(1, inferenceFrameInterval) == 0 else { return }

        // Cap inference at ~30 fps regardless of capture rate. The 0.9 factor absorbs
        // frame-timing jitter so 30 fps capture is never accidentally halved.
        let now = CACurrentMediaTime()
        guard now - lastInferenceTime >= (1.0 / maxInferenceFPS) * 0.9 else { return }
        // Still scoring the last frame: skip this one rather than queue it.
        inferenceLock.lock()
        let busy = inferenceBusy
        if !busy { inferenceBusy = true }
        inferenceLock.unlock()
        guard !busy else { return }
        lastInferenceTime = now

        frameCounter &+= 1
        let gen = currentGeneration
        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer).seconds
        let box = stumpBox

        visionQueue.async { [weak self] in
            guard let self else { return }
            defer {
                self.inferenceLock.lock(); self.inferenceBusy = false; self.inferenceLock.unlock()
            }
            let crops = self.stumpCrops(from: image, box: box)
            let w = StumpCrops.inputWidth, h = StumpCrops.inputHeight
            guard let left = self.createPixelBuffer(from: crops.left, width: w, height: h),
                  let right = self.createPixelBuffer(from: crops.right, width: w, height: h) else { return }
            do {
                let inputArray = try self.makeNCHWArray(from: [left, right])
                let input = try MLDictionaryFeatureProvider(dictionary: [self.inputFeatureName: inputArray])
                let output = try model.prediction(from: input)
                let outKey = output.featureNames.contains(self.outputFeatureName)
                    ? self.outputFeatureName
                    : (model.modelDescription.outputDescriptionsByName.keys.first ?? self.outputFeatureName)
                Telemetry.shared.count(.inference)
                if let fv = output.featureValue(for: outKey), let arr = fv.multiArrayValue {
                    // probs [2, 2], one row per crop; the frame fires if either crop does.
                    let action = max(arr[[0, 1] as [NSNumber]].floatValue, arr[[1, 1] as [NSNumber]].floatValue)
                    self.evaluateDecision(actionScore: action, noActionScore: 1 - action, pts: pts, generation: gen)
                }
            } catch {
                print("❌ [CricReel] Prediction error: \(error)")
            }
        }
    }

    /// The two model inputs: crops either side of the stumps scaled to 160×256, the right
    /// one mirrored so the bowler is always left of the stumps. Parts of a crop outside the
    /// frame are black, as in training.
    private func stumpCrops(from image: CIImage, box: StumpBox) -> (left: CIImage, right: CIImage) {
        let size = image.extent.size
        let rects = StumpCrops.rects(for: box, in: size)
        let padded = image.composited(over: CIImage(color: .black))
        let w = CGFloat(StumpCrops.inputWidth), h = CGFloat(StumpCrops.inputHeight)
        func crop(_ r: CGRect, mirror: Bool) -> CIImage {
            // Top-left pixel rect -> CIImage's bottom-left origin.
            let ci = CGRect(x: r.minX, y: size.height - r.maxY, width: r.width, height: r.height).integral
            var out = padded.cropped(to: ci)
                .transformed(by: CGAffineTransform(translationX: -ci.minX, y: -ci.minY))
                .applyingFilter("CILanczosScaleTransform", parameters: [
                    kCIInputScaleKey: h / ci.height,
                    kCIInputAspectRatioKey: (w / ci.width) / (h / ci.height)])
                .cropped(to: CGRect(x: 0, y: 0, width: w, height: h))
            if mirror { out = out.transformed(by: CGAffineTransform(a: -1, b: 0, c: 0, d: 1, tx: w, ty: 0)) }
            return out
        }
        return (crop(rects.left, mirror: false), crop(rects.right, mirror: true))
    }

    /// Full frame for the live preview, ~8 fps, rendered on its own queue so it never
    /// delays the camera thread (which also feeds the clip writer). Skipped while the last
    /// one is still rendering.
    private func publishPreviewIfNeeded(_ image: CIImage) {
        guard publishesPreview else { return }
        let now = CACurrentMediaTime()
        guard now - lastPreviewTime >= 0.12 else { return }
        previewLock.lock()
        let busy = previewBusy
        previewBusy = true
        previewLock.unlock()
        guard !busy else { return }
        lastPreviewTime = now
        previewQueue.async { [weak self] in
            guard let self else { return }
            let size = CGSize(width: 360, height: (360 * image.extent.height / image.extent.width).rounded())
            let ui = self.renderUIImage(from: image, targetSize: size)
            DispatchQueue.main.async {
                if self.publishesPreview, let ui { self.previewImage = ui }
            }
            self.previewLock.lock(); self.previewBusy = false; self.previewLock.unlock()
        }
    }

    /// Full frame for the calibration screen, every 4th camera frame.
    private func publishFullFrameIfNeeded(_ image: CIImage) {
        guard publishesFullFrame else { return }
        fullFrameCounter &+= 1
        guard fullFrameCounter % 4 == 0 else { return }
        let size = CGSize(width: 360, height: (360 * image.extent.height / image.extent.width).rounded())
        if let ui = renderUIImage(from: image, targetSize: size) {
            DispatchQueue.main.async { [weak self] in self?.fullFramePreview = ui }
        }
    }

    // MARK: - Sliding Window Trigger

    /// "wins=3/8 peak=0.48 thr=0.50" for the current window (main thread).
    private func windowDetail(wins: Int) -> String {
        let windowPeak = lastScores.max() ?? 0
        return String(format: "wins=%d/%d peak=%.2f thr=%.2f", wins, windowSize, windowPeak, scoreThreshold)
    }

    /// When watching stops: how close this period came (main thread).
    private func logPeriodSummary(ended: String) {
        guard periodFrames > 0 else { return }
        Telemetry.shared.event("watch_summary", String(format: "%@ frames=%d peak=%.2f bestWins=%d/%d thr=%.2f",
                                                       ended, periodFrames, periodPeak, periodBestWins,
                                                       windowSize, scoreThreshold))
        periodFrames = 0; periodPeak = 0; periodBestWins = 0; inNearMiss = false
        lastScores.removeAll()
    }

    private func evaluateDecision(actionScore: Float, noActionScore: Float, pts: Double, generation gen: Int) {
        DispatchQueue.main.async { [weak self] in
            guard let self, self.isRunning, gen == self.currentGeneration else { return }
            self.trace.append(ScorePoint(t: pts, score: actionScore))
            if let first = self.trace.first, pts - first.t > self.traceSeconds {
                self.trace.removeAll { pts - $0.t > self.traceSeconds }
            }
            self.lastActionScore = actionScore
            self.lastNoActionScore = noActionScore
            let isWin = actionScore >= Float(self.scoreThreshold)
            self.recentActionWins.append(isWin)
            self.lastScores.append(actionScore)
            if self.recentActionWins.count > self.windowSize {
                self.recentActionWins.removeFirst()
            }
            if self.lastScores.count > self.windowSize { self.lastScores.removeFirst() }
            let wins = self.recentActionWins.filter { $0 }.count
            let threshold = min(self.requiredActionCount, self.windowSize)
            self.periodFrames += 1
            self.periodPeak = max(self.periodPeak, actionScore)
            self.periodBestWins = max(self.periodBestWins, wins)
            if self.recentActionWins.count == self.windowSize && wins >= threshold {
                Telemetry.shared.event("model_trigger", self.windowDetail(wins: wins))
                self.periodFrames = 0; self.periodPeak = 0; self.periodBestWins = 0
                self.inNearMiss = false
                self.pendingNearMiss = nil
                self.onTriggerDetected?(self.trace)
                self.recentActionWins.removeAll()
                self.lastScores.removeAll()
            } else if wins >= max(1, threshold - 1), !self.inNearMiss {
                // One frame short of a trigger: log once per rise.
                self.inNearMiss = true
                if self.pendingNearMiss == nil { self.pendingNearMiss = pts }
                Telemetry.shared.event("near_miss", self.windowDetail(wins: wins))
            } else if wins == 0 {
                self.inNearMiss = false
            }
            // In every session so far a near-miss either triggered within 0.15 s or never
            // did: half a second without a trigger makes it a lone near-miss.
            if let at = self.pendingNearMiss, pts - at >= 0.5 {
                self.pendingNearMiss = nil
                self.onNearMiss?(pts - at, self.trace)
            }
        }
    }

    func resetTrigger() { recentActionWins.removeAll() }

    // MARK: - Camera moved since calibration

    /// Take a new anchor from the next frame (call when calibration is saved).
    func requestAnchor() {
        anchorLock.lock(); anchorRequested = true; anchorLock.unlock()
        DispatchQueue.main.async {
            self.cameraMoved = false
            self.shiftedStreak = 0; self.lostStreak = 0
        }
    }

    private func captureAnchorIfRequested(_ image: CIImage) {
        anchorLock.lock()
        let requested = anchorRequested
        anchorRequested = false
        anchorLock.unlock()
        guard requested else { return }
        let box = stumpBox
        checkQueue.async { [weak self] in
            guard let self else { return }
            let rect = StumpAnchor.region(for: box, in: image.extent.size)
            guard let pixels = CameraCheck.sample(image, rect: rect, side: StumpAnchor.side,
                                                  context: self.ciContext) else { return }
            let anchor = StumpAnchor(box: box, pixels: pixels)
            anchor.save()
            self.anchorLock.lock(); self.anchor = anchor; self.anchorLock.unlock()
            Telemetry.shared.event("anchor_saved")
        }
    }

    /// Every few seconds while the preview is live: is the scene still where it was?
    private func checkCameraIfDue(_ image: CIImage) {
        guard publishesPreview, !publishesFullFrame else { return }
        let now = CACurrentMediaTime()
        guard now - lastCheckTime >= checkInterval else { return }
        let box = stumpBox
        anchorLock.lock()
        let anchor = self.anchor
        let go = !checkBusy && anchor?.box == box
        if go { checkBusy = true }
        anchorLock.unlock()
        guard go, let anchor else { return }
        lastCheckTime = now
        checkQueue.async { [weak self] in
            guard let self else { return }
            defer { self.anchorLock.lock(); self.checkBusy = false; self.anchorLock.unlock() }
            let side = StumpAnchor.side, pad = StumpAnchor.pad
            let rect = StumpAnchor.searchRegion(for: box, in: image.extent.size)
            guard let search = CameraCheck.sample(image, rect: rect, side: side + 2 * pad, context: self.ciContext),
                  let m = CameraCheck.match(template: anchor.pixels, search: search, side: side, pad: pad)
            else { return }
            DispatchQueue.main.async { self.noteCheck(m) }
        }
    }

    /// Moved = shifted in 3 checks running (~9 s), or nothing like the calibration for 10
    /// (~30 s): a bowler walking past the stumps never lasts that long.
    private func noteCheck(_ m: CameraCheck.Match) {
        switch CameraCheck.verdict(m) {
        case .same:    shiftedStreak = 0; lostStreak = 0
        case .shifted: shiftedStreak += 1; lostStreak = 0
        case .lost:    lostStreak += 1; shiftedStreak = 0
        case .unsure:  break
        }
        let moved = shiftedStreak >= 3 || lostStreak >= 10
        if moved != cameraMoved {
            cameraMoved = moved
            Telemetry.shared.event(moved ? "camera_moved" : "camera_back",
                                   String(format: "stayed=%.2f best=%.2f dx=%d dy=%d",
                                          m.stayed, m.best, m.dx, m.dy))
        }
    }

    // MARK: - Still-image scoring (Developer → model check)

    /// Score a still through the live pipeline (ported from CriClips' parity check).
    /// `applyPreprocessing`: a full camera frame cut into the two stump crops from the
    /// current calibration; otherwise an already-cropped input scored as both crops.
    /// Completion runs on the main queue with the action score.
    func scoreImage(_ uiImage: UIImage, applyPreprocessing: Bool, completion: @escaping (Float) -> Void) {
        guard isModelLoaded, let model, let cgImage = uiImage.cgImage else { return }
        let image = CIImage(cgImage: cgImage)
        let w = StumpCrops.inputWidth, h = StumpCrops.inputHeight
        let crops: (left: CIImage, right: CIImage)
        if applyPreprocessing {
            crops = stumpCrops(from: image, box: stumpBox)
        } else {
            let resized = image.transformed(by: CGAffineTransform(
                scaleX: CGFloat(w) / image.extent.width, y: CGFloat(h) / image.extent.height))
            crops = (resized, resized)
        }
        guard let left = createPixelBuffer(from: crops.left, width: w, height: h),
              let right = createPixelBuffer(from: crops.right, width: w, height: h) else { return }
        visionQueue.async { [weak self] in
            guard let self else { return }
            do {
                let input = try MLDictionaryFeatureProvider(
                    dictionary: [self.inputFeatureName: try self.makeNCHWArray(from: [left, right])])
                let output = try model.prediction(from: input)
                let outKey = output.featureNames.contains(self.outputFeatureName)
                    ? self.outputFeatureName
                    : (model.modelDescription.outputDescriptionsByName.keys.first ?? self.outputFeatureName)
                guard let arr = output.featureValue(for: outKey)?.multiArrayValue else { return }
                let action = max(arr[[0, 1] as [NSNumber]].floatValue, arr[[1, 1] as [NSNumber]].floatValue)
                DispatchQueue.main.async { completion(action) }
            } catch {
                print("❌ [CricReel] scoreImage error: \(error)")
            }
        }
    }

    // MARK: - Image Utilities

    private func renderUIImage(from ciImage: CIImage, targetSize: CGSize) -> UIImage? {
        let translated = ciImage.transformed(
            by: CGAffineTransform(translationX: -ciImage.extent.origin.x,
                                  y: -ciImage.extent.origin.y))
        let sx = targetSize.width  / translated.extent.width
        let sy = targetSize.height / translated.extent.height
        let scaled = translated.transformed(by: CGAffineTransform(scaleX: sx, y: sy))
        guard let cg = ciContext.createCGImage(scaled, from: CGRect(origin: .zero, size: targetSize))
        else { return nil }
        return UIImage(cgImage: cg)
    }

    private func createPixelBuffer(from ciImage: CIImage, width: Int, height: Int) -> CVPixelBuffer? {
        let attrs: [String: Any] = [
            kCVPixelBufferCGImageCompatibilityKey as String: kCFBooleanTrue!,
            kCVPixelBufferCGBitmapContextCompatibilityKey as String: kCFBooleanTrue!,
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
        ]
        var pb: CVPixelBuffer?
        guard CVPixelBufferCreate(kCFAllocatorDefault, width, height,
                                  kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pb) == kCVReturnSuccess,
              let buffer = pb else { return nil }
        let translated = ciImage.transformed(
            by: CGAffineTransform(translationX: -ciImage.extent.origin.x,
                                  y: -ciImage.extent.origin.y))
        ciContext.render(translated, to: buffer)
        return buffer
    }

    /// Pack same-sized BGRA buffers (one per crop) into an NCHW float32 batch [n, 3, H, W].
    private func makeNCHWArray(from pixelBuffers: [CVPixelBuffer]) throws -> MLMultiArray {
        let width  = CVPixelBufferGetWidth(pixelBuffers[0])
        let height = CVPixelBufferGetHeight(pixelBuffers[0])
        let array = try MLMultiArray(shape: [pixelBuffers.count as NSNumber, 3, height as NSNumber, width as NSNumber],
                                     dataType: .float32)
        let ptr = UnsafeMutablePointer<Float32>(OpaquePointer(array.dataPointer))
        let stride = width * height

        // ImageNet normalisation, vectorised: out = px * 1/(255·std) + (−mean/std).
        let means: [Float] = [0.485, 0.456, 0.406]          // R, G, B
        let stds:  [Float] = [0.229, 0.224, 0.225]
        let bgraOffset = [2, 1, 0]                          // R, G, B positions in BGRA

        for (n, pixelBuffer) in pixelBuffers.enumerated() {
            CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
            let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
            guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else {
                throw NSError(domain: "CricReel.ModelProcessor", code: 1,
                              userInfo: [NSLocalizedDescriptionKey: "Nil pixel buffer base address"])
            }
            let pixels = base.assumingMemoryBound(to: UInt8.self)
            for c in 0 ..< 3 {
                var scale = Float(1.0) / (255.0 * stds[c])
                var bias  = -means[c] / stds[c]
                for y in 0 ..< height {
                    let src = pixels + y * bytesPerRow + bgraOffset[c]
                    let dst = ptr + (n * 3 + c) * stride + y * width
                    vDSP_vfltu8(src, 4, dst, 1, vDSP_Length(width))
                    vDSP_vsmsa(dst, 1, &scale, &bias, dst, 1, vDSP_Length(width))
                }
            }
        }
        return array
    }
}
