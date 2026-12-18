//
//  CameraManager.swift
//  CriClips
//
//  Configures the back wide-angle camera via AVCaptureSession (1080p/4K, 30/60 fps),
//  requests permission, and streams 4:2:0 YUV frames through a frameHandler callback.
//  Optionally adds the microphone (Settings → Record sound) and streams audio buffers
//  through audioHandler on their own queue.
//

import AVFoundation
import Combine

enum CameraError: Error, LocalizedError {
    case authorizationDenied
    case noCamera
    case setupFailed(Error)
    case unknown

    var errorDescription: String? {
        switch self {
        case .authorizationDenied: return "Camera access was denied. Enable it in Settings."
        case .noCamera:            return "No back camera found."
        case .setupFailed(let e):  return "Camera setup failed: \(e.localizedDescription)"
        case .unknown:             return "An unknown camera error occurred."
        }
    }
}

class CameraManager: NSObject, ObservableObject {
    @Published var isAuthorized = false
    @Published var isSessionRunning = false
    @Published var error: CameraError?
    @Published var frameCount = 0
    @Published var droppedFrameCount = 0
    /// Sound recording was asked for but microphone access is denied.
    @Published var micDenied = false

    weak var videoWriter: VideoWriter?

    let captureSession = AVCaptureSession()
    private let videoOutput = AVCaptureVideoDataOutput()
    private let sessionQueue = DispatchQueue(label: "criclips.camera.session", qos: .userInteractive)
    private let outputQueue  = DispatchQueue(label: "criclips.camera.output",  qos: .userInteractive)
    private let audioOutput = AVCaptureAudioDataOutput()
    private let audioQueue = DispatchQueue(label: "criclips.camera.audio", qos: .userInitiated)
    /// Whether the microphone should be part of the session (sessionQueue only).
    private var audioWanted = false

    private var internalFrameCount   = 0
    private var internalDroppedCount = 0
    private var lastDropLog: CFTimeInterval = 0
    /// Whether a screen wants the camera running (sessionQueue only).
    private var wantsRunning = false
    private var sessionObservers: [NSObjectProtocol] = []

    deinit {
        sessionObservers.forEach(NotificationCenter.default.removeObserver)
        let session = captureSession
        if session.isRunning { DispatchQueue.global(qos: .userInitiated).async { session.stopRunning() } }
    }
    private var configuration = RecordingConfiguration.default

    var frameHandler: ((CMSampleBuffer) -> Void)?
    var audioHandler: ((CMSampleBuffer) -> Void)?

    override init() {
        super.init()
        checkAuthorization()
    }

    // MARK: - Authorization

    func checkAuthorization() {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            isAuthorized = true
            setupCaptureSession()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                DispatchQueue.main.async {
                    self?.isAuthorized = granted
                    if granted { self?.setupCaptureSession() }
                }
            }
        case .denied, .restricted:
            isAuthorized = false
            error = .authorizationDenied
        @unknown default:
            isAuthorized = false
            error = .unknown
        }
    }

    // MARK: - Session Setup

    private func setupCaptureSession() {
        sessionQueue.async { [weak self] in
            guard let self else { return }

            guard let camera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else {
                DispatchQueue.main.async { self.error = .noCamera }
                return
            }

            self.captureSession.beginConfiguration()

            // .inputPriority hands full format control to us;
            // the session will never override camera.activeFormat.
            self.captureSession.sessionPreset = .inputPriority

            do {
                let input = try AVCaptureDeviceInput(device: camera)
                if self.captureSession.canAddInput(input) { self.captureSession.addInput(input) }
            } catch {
                DispatchQueue.main.async { self.error = .setupFailed(error) }
                self.captureSession.commitConfiguration()
                return
            }

            self.videoOutput.setSampleBufferDelegate(self, queue: self.outputQueue)
            // 4:2:0 YUV is 1.5 bytes/pixel vs BGRA's 4 — the pre-trigger ring costs
            // ~2.7× less memory and the H.264 encoder ingests it without conversion.
            // CIImage (model preprocessing + previews) reads it natively.
            self.videoOutput.videoSettings = [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
            ]
            self.videoOutput.alwaysDiscardsLateVideoFrames = true

            if self.captureSession.canAddOutput(self.videoOutput) {
                self.captureSession.addOutput(self.videoOutput)
            }

            // Rotate output so pixel data is portrait-oriented
            if let conn = self.videoOutput.connection(with: .video) {
                if #available(iOS 17.0, *) {
                    if conn.isVideoRotationAngleSupported(90) {
                        conn.videoRotationAngle = 90
                    }
                } else {
                    if conn.isVideoOrientationSupported {
                        conn.videoOrientation = .portrait
                    }
                }
            }

            self.captureSession.commitConfiguration()
            if self.audioWanted { self.configureAudioNow(true) }

            // Set format & fps now that the session is configured
            self.applyFormatAndFrameRate(to: camera)
            self.observeSessionEvents()

            // Only run if a screen has asked for the camera (it may have asked before
            // setup finished, e.g. while the permission prompt was up).
            if self.wantsRunning { self.startRunningNow(reason: "setup") }
        }
    }

    /// Recover from interruptions and runtime errors, and log them (Telemetry), so the
    /// camera can't silently stay dark.
    private func observeSessionEvents() {
        let nc = NotificationCenter.default
        sessionObservers.append(nc.addObserver(forName: AVCaptureSession.runtimeErrorNotification,
                                               object: captureSession, queue: nil) { [weak self] note in
            let err = note.userInfo?[AVCaptureSessionErrorKey] as? NSError
            Telemetry.shared.event("camera_error", err.map { "\($0.code) \($0.localizedDescription)" } ?? "unknown")
            self?.sessionQueue.async {
                guard let self, self.wantsRunning else { return }
                self.startRunningNow(reason: "after error")
            }
        })
        sessionObservers.append(nc.addObserver(forName: AVCaptureSession.wasInterruptedNotification,
                                               object: captureSession, queue: nil) { note in
            let reason = (note.userInfo?[AVCaptureSessionInterruptionReasonKey] as? Int).map(String.init) ?? "?"
            Telemetry.shared.event("camera_interrupted", "reason \(reason)")
        })
        sessionObservers.append(nc.addObserver(forName: AVCaptureSession.interruptionEndedNotification,
                                               object: captureSession, queue: nil) { [weak self] _ in
            Telemetry.shared.event("camera_interruption_ended")
            self?.sessionQueue.async {
                guard let self, self.wantsRunning, !self.captureSession.isRunning else { return }
                self.startRunningNow(reason: "after interruption")
            }
        })
    }

    /// sessionQueue only.
    private func startRunningNow(reason: String) {
        guard !captureSession.inputs.isEmpty else { return }   // setup not finished yet
        if !captureSession.isRunning { captureSession.startRunning() }
        let running = captureSession.isRunning
        if !running { Telemetry.shared.event("camera_start_failed", reason) }
        DispatchQueue.main.async { self.isSessionRunning = running }
    }

    // MARK: - Session Control

    func startSession() {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            self.wantsRunning = true
            self.startRunningNow(reason: "start")
        }
    }

    func stopSession() {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            self.wantsRunning = false
            guard self.captureSession.isRunning else { return }
            self.captureSession.stopRunning()
            DispatchQueue.main.async { self.isSessionRunning = self.captureSession.isRunning }
        }
    }

    func setFrameHandler(_ handler: @escaping (CMSampleBuffer) -> Void) {
        frameHandler = handler
    }

    func updateConfiguration(_ newConfig: RecordingConfiguration) {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            self.configuration = newConfig
            // Only update the device format & fps — no session preset changes
            // (session is in .inputPriority mode so it won't fight us)
            if let camera = self.deviceInput(for: .video)?.device {
                self.applyFormatAndFrameRate(to: camera)
            }
        }
    }

    // MARK: - Sound

    /// Add or remove the microphone. Asks for microphone access the first time; if it's
    /// denied, clips are recorded without sound and `micDenied` is set.
    func setAudioEnabled(_ on: Bool) {
        guard on else {
            micDenied = false
            sessionQueue.async { [weak self] in self?.configureAudioNow(false) }
            return
        }
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized:
            micDenied = false
            sessionQueue.async { [weak self] in self?.configureAudioNow(true) }
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .audio) { [weak self] granted in
                DispatchQueue.main.async { self?.micDenied = !granted }
                self?.sessionQueue.async { self?.configureAudioNow(granted) }
            }
        default:
            micDenied = true
            sessionQueue.async { [weak self] in self?.configureAudioNow(false) }
        }
    }

    private func deviceInput(for type: AVMediaType) -> AVCaptureDeviceInput? {
        captureSession.inputs.compactMap { $0 as? AVCaptureDeviceInput }.first { $0.device.hasMediaType(type) }
    }

    /// sessionQueue only. Before the camera is set up this just records the wish; setup
    /// adds the microphone afterwards.
    private func configureAudioNow(_ on: Bool) {
        audioWanted = on
        guard deviceInput(for: .video) != nil else { return }
        let current = deviceInput(for: .audio)
        guard on != (current != nil) else { return }

        captureSession.beginConfiguration()
        if on {
            if let mic = AVCaptureDevice.default(for: .audio),
               let input = try? AVCaptureDeviceInput(device: mic),
               captureSession.canAddInput(input) {
                captureSession.addInput(input)
                audioOutput.setSampleBufferDelegate(self, queue: audioQueue)
                if captureSession.canAddOutput(audioOutput) { captureSession.addOutput(audioOutput) }
            } else {
                Telemetry.shared.event("audio_unavailable")
            }
        } else {
            if let current { captureSession.removeInput(current) }
            if captureSession.outputs.contains(audioOutput) { captureSession.removeOutput(audioOutput) }
        }
        captureSession.commitConfiguration()
        // The session switches the app to record mode; keep the capture haptic working.
        try? AVAudioSession.sharedInstance().setAllowHapticsAndSystemSoundsDuringRecording(true)
        Telemetry.shared.event(on ? "audio_on" : "audio_off")
    }

    // MARK: - Format / Frame Rate

    private func applyFormatAndFrameRate(to camera: AVCaptureDevice) {
        let targetFPS = configuration.frameRate.value
        let targetDim = CMVideoDimensions(
            width:  Int32(configuration.resolution.dimensions.width),
            height: Int32(configuration.resolution.dimensions.height))

        // Find a format that matches the target resolution AND supports the target FPS.
        // Fall back progressively: exact match → any format supporting target FPS → best available.
        let candidates = camera.formats.filter { fmt in
            let dim = CMVideoFormatDescriptionGetDimensions(fmt.formatDescription)
            return dim.width == targetDim.width && dim.height == targetDim.height
        }
        let best: AVCaptureDevice.Format?
        if let f = candidates.first(where: { $0.videoSupportedFrameRateRanges.contains { $0.maxFrameRate >= targetFPS } }) {
            best = f
        } else if let f = candidates.first {
            // Resolution matched but FPS won't be exact; still use it
            best = f
        } else {
            // Fallback: pick any format that supports the desired FPS
            best = camera.formats.first { $0.videoSupportedFrameRateRanges.contains { $0.maxFrameRate >= targetFPS } }
        }

        guard let format = best else {
            print("⚠️ [CriClips] No suitable camera format found for \(configuration.resolution.displayName) @\(targetFPS)fps")
            return
        }

        // Clamp FPS to a range the chosen format actually supports.
        // Find the highest max FPS that is ≤ targetFPS, then verify it fits in a supported range.
        let supportedRanges = format.videoSupportedFrameRateRanges
        let candidateFPS = supportedRanges.map(\.maxFrameRate).filter { $0 <= targetFPS }.max()
                        ?? supportedRanges.map(\.maxFrameRate).min()
                        ?? targetFPS
        // Confirm the candidate is inside a continuous supported range
        let actualFPS = supportedRanges.contains(where: {
            $0.minFrameRate <= candidateFPS && candidateFPS <= $0.maxFrameRate
        }) ? candidateFPS : (supportedRanges.map(\.maxFrameRate).min() ?? 30.0)

        do {
            try camera.lockForConfiguration()
            camera.activeFormat = format
            let timescale = CMTimeScale(Int(actualFPS.rounded()))
            let dur = CMTime(value: 1, timescale: timescale)
            camera.activeVideoMinFrameDuration = dur
            camera.activeVideoMaxFrameDuration = dur
            // Freeze motion: cap the exposure time; auto-exposure keeps working and makes up
            // the light with ISO. (Set after activeFormat, which resets it.)
            if camera.isExposureModeSupported(.continuousAutoExposure) {
                camera.exposureMode = .continuousAutoExposure
            }
            if let cap = configuration.shutter.maxExposure {
                let lo = format.minExposureDuration, hi = format.maxExposureDuration
                camera.activeMaxExposureDuration = CMTimeMaximum(lo, CMTimeMinimum(cap, hi))
            } else {
                camera.activeMaxExposureDuration = .invalid   // back to the camera's default
            }
            camera.unlockForConfiguration()
            print("✅ [CriClips] Camera: \(configuration.resolution.displayName) @\(Int(actualFPS))fps, shutter \(configuration.shutter.rawValue)")
        } catch {
            print("⚠️ [CriClips] Could not lock camera for configuration: \(error)")
        }
    }
}

// MARK: - AVCaptureVideoDataOutputSampleBufferDelegate

extension CameraManager: AVCaptureVideoDataOutputSampleBufferDelegate, AVCaptureAudioDataOutputSampleBufferDelegate {
    func captureOutput(_ output: AVCaptureOutput,
                       didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        // Audio arrives through the same delegate method, on audioQueue.
        if output === audioOutput {
            audioHandler?(sampleBuffer)
            return
        }
        internalFrameCount += 1
        if internalFrameCount % 30 == 0 {
            let fc = internalFrameCount
            let dc = internalDroppedCount
            DispatchQueue.main.async {
                self.frameCount = fc
                self.droppedFrameCount = dc
            }
        }
        frameHandler?(sampleBuffer)
    }

    func captureOutput(_ output: AVCaptureOutput,
                       didDrop sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard output !== audioOutput else { return }
        internalDroppedCount += 1
        Telemetry.shared.count(.frameDropped)
        // Log the reason (e.g. OutOfBuffers = frames held too long downstream), at most
        // once a second so a burst doesn't flood the log.
        let now = CACurrentMediaTime()
        if now - lastDropLog >= 1 {
            lastDropLog = now
            let reason = CMGetAttachment(sampleBuffer, key: kCMSampleBufferAttachmentKey_DroppedFrameReason,
                                         attachmentModeOut: nil) as? String ?? "unknown"
            Telemetry.shared.event("frame_dropped", reason)
        }
    }
}
