//
//  VideoWriter.swift
//  CricReel
//
//  Keeps a pre-trigger ring of pixel frames. While waiting it starts the next clip's
//  writer (HEVC encoder) ahead of time, so on a trigger the ring and live frames go
//  straight to a running encoder; if none is ready, frames queue up while one is made on
//  a separate queue. Clips are written to a temporary file, then moved into Documents.
//  The camera's own buffers are never held while waiting (frames are copied into our
//  pool when the encoder is busy), so the capture output never runs out of buffers and
//  no frame is dropped between the pre- and post-trigger parts. Clips use the real
//  capture timestamps. After a clip a cooldown must expire and the ring must refill
//  (with continuous frames) before the next trigger is armed.
//
//  With sound on, microphone buffers are kept alongside the pre-trigger frames and
//  written as an AAC track on the same clock, so the clip's audio lines up with the video.
//

import AVFoundation
import CoreVideo

private struct BufferedFrame {
    let pixelBuffer: CVPixelBuffer
    let timestamp: CMTime
}

class VideoWriter: ObservableObject {
    @Published var isReadyForTrigger = false
    @Published var isRecording = false
    /// The clip being recorded is a near-miss kept for review, not a delivery.
    @Published var isRecordingNearMiss = false
    @Published var isCoolingDown = false
    @Published var cooldownRemaining: Int = 0  // whole seconds remaining
    @Published var lastSavedURL: URL?
    @Published var lastError: String?

    private var config = RecordingConfiguration.default
    private var preTriggerTarget: Int { config.preTriggerFrameCount }

    /// Writer lifecycle. Everything below is owned by writingQueue.
    private enum State {
        case buffering   // filling the pre-trigger ring, waiting for a trigger
        case preparing   // trigger accepted; writer being created; frames queue up
        case streaming   // writer open; queued + live frames go to the encoder
        case finishing   // all frames for the clip received; draining, then closing
    }
    private var state: State = .buffering

    private let writingQueue = DispatchQueue(label: "cricreel.video.write", qos: .userInitiated)
    /// Writer creation is slow (worst on the first clip); keep it off writingQueue.
    private let setupQueue = DispatchQueue(label: "cricreel.video.setup", qos: .userInitiated)

    private var assetWriter: AVAssetWriter?
    private var videoInput: AVAssetWriterInput?
    private var adaptor: AVAssetWriterInputPixelBufferAdaptor?
    private var audioInput: AVAssetWriterInput?
    private var currentClipURL: URL?

    private var pixelBufferPool: CVPixelBufferPool?
    private var videoWidth = 1920
    private var videoHeight = 1080
    private var pixelFormat: OSType = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange

    private var ring: [BufferedFrame] = []
    /// Frames waiting for the encoder (the ring at trigger time, then live frames).
    private var pending: [BufferedFrame] = []
    /// Sound (Settings → Record sound): microphone buffers covering the frame ring, then
    /// those waiting for the encoder. Audio buffers are small, so they're kept as-is.
    private var audioEnabled = false
    private var audioRing: [CMSampleBuffer] = []
    private var pendingAudio: [CMSampleBuffer] = []
    private var audioFormat: CMFormatDescription?
    private var armed = false
    private var lastFrameTime: CMTime?
    private var clipID = 0
    private var clipStartTime: CMTime = .zero   // first frame of the clip → PTS 0
    /// Seconds from the clip start to the trigger (saved with the clip for ClipZoom).
    private var clipTriggerOffset: Double = 0
    private var clipEndTime: CMTime = .zero     // frames at or after this aren't in the clip
    private var drainScheduled = false
    /// A writer started ahead of the next trigger (see prepareSpareIfNeeded).
    private var spare: WriterParts?
    private var spareBuilding = false
    /// Bumped whenever settings change, so a spare made for old settings is thrown away.
    private var spareGeneration = 0
    /// Where the clip is moved once written (writers write to a temporary file first).
    private var clipFinalURL: URL?
    /// Near-miss clip: where it goes (no cooldown, not announced as a delivery).
    private var clipNearMissURL: URL?
    /// Model scores before the trigger (capture clock), saved in the clip's ClipMeta.
    private var clipScores: [ScorePoint] = []
    /// Size and frame rate the clip is recorded at (may differ from Settings when the
    /// phone is hot, see CaptureRig).
    private var clipResolution = VideoResolution.hd1080
    private var clipFrameRate = FrameRateOption.fps30
    /// Milliseconds from trigger to a running encoder for the last clip (0 = spare used).
    /// For tests and telemetry.
    private(set) var lastSetupMs = -1
    /// A writer is started and waiting for the next trigger (tests).
    var hasSpareWriter: Bool { writingQueue.sync { spare != nil } }
    /// A trigger arrived while the spare was still starting: hand it to this clip when ready.
    private var clipAwaitingSpare: Int?
    private var clipTriggeredAt = Date()
    private var stats = ClipStats()

    /// A pause in capture longer than this (cooldown, battery pause, calibration) breaks
    /// the ring — old frames are never spliced onto new ones.
    private let gapLimit = CMTime(value: 1, timescale: 4)

    private var cooldownEndTime: Date = .distantPast   // writingQueue
    private var cooldownTimer: Timer?                  // main
    private var sessionStartTime: Date?

    private struct ClipStats {
        var preFrames = 0, postFrames = 0, appended = 0, failedAppends = 0, maxPending = 0
        var audioAppended = 0, audioFailed = 0
        var setupMs = 0
    }

    // MARK: - Lifecycle

    func startCamera() {
        writingQueue.async { [weak self] in
            guard let self else { return }
            self.cleanup()
            self.sessionStartTime = Date()
        }
    }

    func updateConfiguration(_ newConfig: RecordingConfiguration) {
        writingQueue.async { [weak self] in
            guard let self else { return }
            self.config = newConfig
            self.cleanup()
            self.discardSpare()
            self.pixelBufferPool = nil
            let dims = newConfig.resolution.dimensions
            self.videoWidth  = dims.width
            self.videoHeight = dims.height
            self.sessionStartTime = Date()
        }
    }

    func setAudioEnabled(_ on: Bool) {
        writingQueue.async { [weak self] in
            guard let self else { return }
            if self.audioEnabled != on { self.discardSpare() }
            self.audioEnabled = on
            if !on {
                self.audioRing.removeAll()
                self.audioFormat = nil
            }
        }
    }

    // MARK: - Trigger

    /// Start a clip. `scores`: the model's recent scores (capture clock). `nearMiss`: save
    /// it there as a near-miss for review instead of a delivery; its trigger was
    /// `triggerAgo` seconds before now.
    func triggerRecording(scores: [ScorePoint] = [], nearMiss: URL? = nil, triggerAgo: Double = 0) {
        writingQueue.async { [weak self] in
            guard let self else { return }
            guard self.state == .buffering else {
                Telemetry.shared.event("trigger_ignored", "recording"); return
            }
            if nearMiss != nil && !self.armed {
                Telemetry.shared.event("near_miss_ignored", "not armed"); return
            }
            // A delivery bowled straight after capture resumes (the camera restarts when the
            // entry sheet closes) arrives before the ring has refilled: record it with the
            // shorter pre-roll rather than lose the ball. Cooldown still applies.
            let partialMinimum = max(8, self.preTriggerTarget / 3)
            let partial = !self.armed && self.ring.count >= partialMinimum && Date() >= self.cooldownEndTime
            guard self.armed || partial, let first = self.ring.first, let last = self.ring.last else {
                Telemetry.shared.event("trigger_ignored", "not armed (\(self.ring.count) frames)"); return
            }
            if partial { Telemetry.shared.event("trigger_partial", "pre=\(self.ring.count)") }
            self.setArmed(false)
            self.clipID &+= 1
            self.state = .preparing
            self.clipStartTime = first.timestamp
            // The trigger is the newest buffered frame: its offset is where the bowler releases.
            // A near-miss is decided a moment later, so its trigger lies further back.
            self.clipTriggerOffset = max(0, CMTimeSubtract(last.timestamp, first.timestamp).seconds - triggerAgo)
            let start = first.timestamp.seconds
            self.clipScores = scores.compactMap { p in
                let t = p.t - start
                return t >= 0 ? ScorePoint(t: (t * 1000).rounded() / 1000, score: p.score) : nil
            }
            self.clipNearMissURL = nearMiss
            self.clipResolution = self.config.resolution
            self.clipFrameRate = self.config.frameRate
            self.clipEndTime = CMTimeAdd(last.timestamp,
                                         CMTime(seconds: self.config.postTriggerDuration, preferredTimescale: 600))
            self.pending = self.ring
            self.ring.removeAll()
            // Audio that starts before the first frame would land before PTS 0; skip it.
            self.pendingAudio = self.audioRing.filter {
                CMSampleBufferGetPresentationTimeStamp($0) >= first.timestamp
            }
            self.audioRing.removeAll()
            self.stats = ClipStats(preFrames: self.pending.count, maxPending: self.pending.count)
            DispatchQueue.main.async {
                self.isRecordingNearMiss = nearMiss != nil
                self.isRecording = true
            }
            self.prepareWriter(for: self.clipID)
            self.scheduleWatchdog(for: self.clipID)
        }
    }

    // MARK: - Frame ingestion

    func addFrame(_ sampleBuffer: CMSampleBuffer) {
        writingQueue.async { [weak self] in
            guard let self, let src = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
            let ts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
            let gap = self.lastFrameTime.map { CMTimeSubtract(ts, $0) > self.gapLimit } ?? false
            self.lastFrameTime = ts

            switch self.state {
            case .buffering:
                if gap {
                    // Capture paused and resumed: start the ring afresh.
                    self.ring.removeAll()
                    self.audioRing.removeAll()
                    self.setArmed(false)
                }
                if self.pixelBufferPool == nil {
                    self.videoWidth  = CVPixelBufferGetWidth(src)
                    self.videoHeight = CVPixelBufferGetHeight(src)
                    self.pixelFormat = CVPixelBufferGetPixelFormatType(src)
                    guard self.createPool(width: self.videoWidth, height: self.videoHeight,
                                          format: self.pixelFormat) else { return }
                }
                guard let copy = self.copyPixelBuffer(src) else { return }
                self.ring.append(BufferedFrame(pixelBuffer: copy, timestamp: ts))
                if self.ring.count > self.preTriggerTarget { self.ring.removeFirst() }
                self.prepareSpareIfNeeded()
                if !self.armed,
                   self.ring.count >= self.preTriggerTarget,
                   Date() >= self.cooldownEndTime,
                   let start = self.sessionStartTime,
                   Date().timeIntervalSince(start) >= 0.5 {
                    self.setArmed(true)
                }

            case .preparing, .streaming:
                guard ts < self.clipEndTime else {
                    self.beginFinishing()
                    return
                }
                self.stats.postFrames += 1
                self.drainPending()
                // Straight to the encoder when it's keeping up (no copy); otherwise copy
                // into our pool so the camera gets its buffer back immediately.
                if self.state == .streaming, self.pending.isEmpty,
                   let input = self.videoInput, input.isReadyForMoreMediaData {
                    self.append(BufferedFrame(pixelBuffer: src, timestamp: ts))
                } else if let copy = self.copyPixelBuffer(src) {
                    self.pending.append(BufferedFrame(pixelBuffer: copy, timestamp: ts))
                    self.stats.maxPending = max(self.stats.maxPending, self.pending.count)
                    self.scheduleDrain()
                }

            case .finishing:
                return
            }
        }
    }

    func addAudio(_ sampleBuffer: CMSampleBuffer) {
        writingQueue.async { [weak self] in
            guard let self, self.audioEnabled,
                  let format = CMSampleBufferGetFormatDescription(sampleBuffer) else { return }
            self.audioFormat = format
            let ts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)

            switch self.state {
            case .buffering:
                self.audioRing.append(sampleBuffer)
                // Keep only what the frame ring covers (or its length, while it fills).
                let oldest = self.ring.first?.timestamp
                    ?? CMTimeSubtract(ts, CMTime(seconds: self.config.preTriggerDuration, preferredTimescale: 600))
                while let head = self.audioRing.first,
                      CMTimeAdd(CMSampleBufferGetPresentationTimeStamp(head),
                                CMSampleBufferGetDuration(head)) < oldest {
                    self.audioRing.removeFirst()
                }

            case .preparing, .streaming, .finishing:
                // Until the clip is closed, sound up to its end still belongs to it.
                guard ts >= self.clipStartTime, ts < self.clipEndTime else { return }
                self.pendingAudio.append(sampleBuffer)
                self.drainPending()
            }
        }
    }

    // MARK: - Video Writing

    /// An open writer (encoder started) with its inputs.
    private struct WriterParts {
        let writer: AVAssetWriter
        let input: AVAssetWriterInput
        let adaptor: AVAssetWriterInputPixelBufferAdaptor
        let audio: AVAssetWriterInput?
        let url: URL
        /// The settings it was made for; a spare is only used while they still match.
        let key: String
    }

    /// Settings a writer depends on.
    private var writerKey: String {
        "\(videoWidth)x\(videoHeight) \(pixelFormat) \(Int(config.frameRate.value))fps "
            + "\(config.quality.rawValue) audio=\(audioEnabled && audioFormat != nil)"
    }

    /// The next clip's file name: criclip_<date>_<time>, as the training data uses; "_2", "_3"
    /// only if two clips start in the same second (never overwrite a clip).
    private static func nextClipURL() -> URL {
        let fmt = DateFormatter()
        fmt.dateFormat = "yyyy-MM-dd_HH-mm-ss"
        let base = "criclip_\(fmt.string(from: Date()))"
        var candidate = ClipStore.documentsDirectory.appendingPathComponent("\(base).mp4")
        var n = 2
        while FileManager.default.fileExists(atPath: candidate.path) {
            candidate = ClipStore.documentsDirectory.appendingPathComponent("\(base)_\(n).mp4")
            n += 1
        }
        return candidate
    }

    /// Create and start a writer (slow: the encoder starts up here — seconds at 4K).
    /// Runs on setupQueue.
    private static func buildWriter(url: URL, key: String, width: Int, height: Int, pixelFormat: OSType,
                                    fps: Int, hevcBitRate: Int, h264BitRate: Int,
                                    audioFormat: CMFormatDescription?) throws -> WriterParts {
        try? FileManager.default.removeItem(at: url)
        let writer = try AVAssetWriter(outputURL: url, fileType: .mp4)
        // HEVC (H.265) at a size-aware bitrate: about a third of the old H.264 file at 4K 60.
        // H.264 only if this device can't encode HEVC.
        let hevc: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.hevc,
            AVVideoWidthKey: width,
            AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: [
                AVVideoAverageBitRateKey: hevcBitRate,
                AVVideoExpectedSourceFrameRateKey: fps,
                AVVideoMaxKeyFrameIntervalKey: fps * 2,
            ],
        ]
        let h264: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: width,
            AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: [
                AVVideoAverageBitRateKey: h264BitRate,
                AVVideoExpectedSourceFrameRateKey: fps,
                AVVideoMaxKeyFrameIntervalKey: fps * 2,
                AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
            ],
        ]
        let videoSettings = writer.canApply(outputSettings: hevc, forMediaType: .video) ? hevc : h264
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
        input.expectsMediaDataInRealTime = true
        input.transform = .identity   // pixel data is already portrait (videoRotationAngle=90)
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: pixelFormat,
            kCVPixelBufferWidthKey as String: width,
            kCVPixelBufferHeightKey as String: height,
        ])
        guard writer.canAdd(input) else { throw WriterError.cannotAddInput }
        writer.add(input)
        let audio = audioFormat.flatMap { Self.makeAudioInput(format: $0) }
        if let audio, writer.canAdd(audio) { writer.add(audio) }
        guard writer.startWriting() else { throw writer.error ?? WriterError.startFailed }
        writer.startSession(atSourceTime: .zero)
        return WriterParts(writer: writer, input: input, adaptor: adaptor,
                           audio: audio.flatMap { writer.inputs.contains($0) ? $0 : nil }, url: url, key: key)
    }

    /// While waiting for a delivery, start the next clip's writer so a trigger can stream
    /// straight into a running encoder — otherwise, at 4K, frames pile up for seconds
    /// while it starts, and the camera drops them. Runs on writingQueue.
    private func prepareSpareIfNeeded() {
        guard state == .buffering, spare == nil, !spareBuilding, pixelBufferPool != nil,
              !audioEnabled || audioFormat != nil else { return }
        spareBuilding = true
        let key = writerKey
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("criclip_next_\(UUID().uuidString).mp4")
        let width = videoWidth, height = videoHeight, pixelFormat = pixelFormat
        let fps = Int(config.frameRate.value)
        let hevcBitRate = config.quality.bitRate(width: width, height: height, fps: config.frameRate.value)
        let h264BitRate = targetBitRate()
        let audioFormat = audioEnabled ? audioFormat : nil
        let generation = spareGeneration
        let started = Date()
        setupQueue.async { [weak self] in
            let parts = try? Self.buildWriter(url: url, key: key, width: width, height: height,
                                              pixelFormat: pixelFormat, fps: fps, hevcBitRate: hevcBitRate,
                                              h264BitRate: h264BitRate, audioFormat: audioFormat)
            let ms = Int(Date().timeIntervalSince(started) * 1000)
            guard let self else { parts?.writer.cancelWriting(); return }
            self.writingQueue.async {
                self.spareBuilding = false
                guard let parts else { return }
                // Settings changed while it was being made: throw it away.
                guard generation == self.spareGeneration, parts.key == self.writerKey else {
                    Self.discard(parts)
                    self.clipAwaitingSpare = nil
                    return
                }
                // A clip is already waiting for it.
                if let waiting = self.clipAwaitingSpare, waiting == self.clipID,
                   self.state == .preparing || self.state == .finishing {
                    self.clipAwaitingSpare = nil
                    self.stats.setupMs = Int(Date().timeIntervalSince(self.clipTriggeredAt) * 1000)
                    self.attach(parts)
                    Telemetry.shared.event("writer_ready", "\(ms)ms (clip waited) \(key)")
                    return
                }
                self.spare = parts
                Telemetry.shared.event("writer_ready", "\(ms)ms \(key)")
            }
        }
    }

    /// Drop the spare writer (settings changed, capture stopped). Runs on writingQueue.
    private func discardSpare() {
        spareGeneration &+= 1
        clipAwaitingSpare = nil
        if let spare { Self.discard(spare) }
        spare = nil
    }

    private static func discard(_ parts: WriterParts) {
        parts.writer.cancelWriting()
        try? FileManager.default.removeItem(at: parts.url)
    }

    /// Start writing the clip: with the spare writer at once when there is one, otherwise
    /// create one now (frames queue up meanwhile).
    private func prepareWriter(for id: Int) {
        clipFinalURL = clipNearMissURL ?? Self.nextClipURL()
        clipTriggeredAt = Date()
        if let parts = spare, parts.key == writerKey {
            spare = nil
            stats.setupMs = 0
            attach(parts)
            return
        }
        if spareBuilding {
            // Nearly there: take it when it's ready rather than start another behind it.
            clipAwaitingSpare = id
            return
        }
        discardSpare()
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("criclip_next_\(UUID().uuidString).mp4")
        let key = writerKey
        let width = videoWidth, height = videoHeight, pixelFormat = pixelFormat
        let fps = Int(config.frameRate.value)
        let hevcBitRate = config.quality.bitRate(width: width, height: height, fps: config.frameRate.value)
        let h264BitRate = targetBitRate()
        let audioFormat = audioEnabled ? audioFormat : nil
        let started = Date()

        setupQueue.async { [weak self] in
            let result = Result {
                try Self.buildWriter(url: url, key: key, width: width, height: height, pixelFormat: pixelFormat,
                                     fps: fps, hevcBitRate: hevcBitRate, h264BitRate: h264BitRate,
                                     audioFormat: audioFormat)
            }
            guard let self else { return }
            self.writingQueue.async {
                guard id == self.clipID, self.state == .preparing || self.state == .finishing else {
                    if case .success(let parts) = result { Self.discard(parts) }
                    return
                }
                switch result {
                case .success(let parts):
                    self.stats.setupMs = Int(Date().timeIntervalSince(started) * 1000)
                    self.attach(parts)
                case .failure(let error):
                    self.failWrite(error.localizedDescription)
                }
            }
        }
    }

    /// Use an open writer for the current clip. Runs on writingQueue.
    private func attach(_ parts: WriterParts) {
        assetWriter = parts.writer
        videoInput = parts.input
        adaptor = parts.adaptor
        audioInput = parts.audio
        if parts.audio == nil { pendingAudio.removeAll() }
        currentClipURL = parts.url
        if state == .preparing { state = .streaming }
        drainPending()
    }

    /// AAC track matching the microphone's sample rate (mono or stereo).
    private static func makeAudioInput(format: CMFormatDescription) -> AVAssetWriterInput? {
        guard let asbd = CMAudioFormatDescriptionGetStreamBasicDescription(format)?.pointee else { return nil }
        let channels = min(2, max(1, Int(asbd.mChannelsPerFrame)))
        let input = AVAssetWriterInput(mediaType: .audio, outputSettings: [
            AVFormatIDKey: kAudioFormatMPEG4AAC,
            AVSampleRateKey: asbd.mSampleRate,
            AVNumberOfChannelsKey: channels,
            AVEncoderBitRateKey: channels == 1 ? 64_000 : 128_000,
        ], sourceFormatHint: format)
        input.expectsMediaDataInRealTime = true
        return input
    }

    /// Feed queued frames and sound while the encoder accepts them, earliest first so
    /// the two tracks stay interleaved; close the clip when done.
    private func drainPending() {
        guard state == .streaming || state == .finishing, let input = videoInput else { return }
        if audioInput == nil { pendingAudio.removeAll() }
        while true {
            let videoReady = !pending.isEmpty && input.isReadyForMoreMediaData
            let audioReady = !pendingAudio.isEmpty && (audioInput?.isReadyForMoreMediaData ?? false)
            if videoReady && audioReady {
                if pending[0].timestamp <= CMSampleBufferGetPresentationTimeStamp(pendingAudio[0]) {
                    append(pending.removeFirst())
                } else {
                    appendAudio(pendingAudio.removeFirst())
                }
            } else if videoReady {
                append(pending.removeFirst())
            } else if audioReady {
                appendAudio(pendingAudio.removeFirst())
            } else {
                break
            }
        }
        if state == .finishing && pending.isEmpty && pendingAudio.isEmpty {
            completeClip()
        } else if !pending.isEmpty || !pendingAudio.isEmpty {
            scheduleDrain()
        }
    }

    /// Shift a microphone buffer onto the clip's timeline (first frame = 0) and append it.
    private func appendAudio(_ buffer: CMSampleBuffer) {
        guard let audioInput else { return }
        var count: CMItemCount = 0
        CMSampleBufferGetSampleTimingInfoArray(buffer, entryCount: 0, arrayToFill: nil, entriesNeededOut: &count)
        var timing = [CMSampleTimingInfo](repeating: CMSampleTimingInfo(), count: count)
        CMSampleBufferGetSampleTimingInfoArray(buffer, entryCount: count, arrayToFill: &timing, entriesNeededOut: &count)
        for i in timing.indices {
            timing[i].presentationTimeStamp = CMTimeSubtract(timing[i].presentationTimeStamp, clipStartTime)
            if timing[i].decodeTimeStamp.isValid {
                timing[i].decodeTimeStamp = CMTimeSubtract(timing[i].decodeTimeStamp, clipStartTime)
            }
        }
        var shifted: CMSampleBuffer?
        CMSampleBufferCreateCopyWithNewTiming(allocator: kCFAllocatorDefault, sampleBuffer: buffer,
                                              sampleTimingEntryCount: count, sampleTimingArray: &timing,
                                              sampleBufferOut: &shifted)
        if let shifted, audioInput.append(shifted) {
            stats.audioAppended += 1
        } else {
            stats.audioFailed += 1
        }
    }

    /// Retry soon when the encoder is busy (also covers the camera stopping mid-clip).
    private func scheduleDrain() {
        guard !drainScheduled else { return }
        drainScheduled = true
        writingQueue.asyncAfter(deadline: .now() + .milliseconds(5)) { [weak self] in
            guard let self else { return }
            self.drainScheduled = false
            self.drainPending()
        }
    }

    private func append(_ frame: BufferedFrame) {
        guard let adaptor else { return }
        let pts = CMTimeSubtract(frame.timestamp, clipStartTime)
        if adaptor.append(frame.pixelBuffer, withPresentationTime: pts) {
            stats.appended += 1
        } else {
            stats.failedAppends += 1
        }
    }

    /// No more frames belong to this clip.
    private func beginFinishing() {
        guard state == .preparing || state == .streaming else { return }
        state = .finishing
        drainPending()   // completes now if the writer is ready and nothing is queued
    }

    /// If the camera stops mid-clip (pause, leaving the screen) no frame past the end
    /// arrives; close the clip anyway with what we have.
    private func scheduleWatchdog(for id: Int) {
        let limit = config.postTriggerDuration + 3
        writingQueue.asyncAfter(deadline: .now() + limit) { [weak self] in
            guard let self, id == self.clipID,
                  self.state == .preparing || self.state == .streaming else { return }
            Telemetry.shared.event("clip_watchdog", "closing early")
            self.beginFinishing()
        }
    }

    private func completeClip() {
        guard let writer = assetWriter, let input = videoInput, let outURL = currentClipURL else {
            failWrite("Writer missing at finish"); return
        }
        input.markAsFinished()
        audioInput?.markAsFinished()
        let stats = self.stats
        lastSetupMs = stats.setupMs
        let id = clipID
        let finalURL = clipFinalURL ?? Self.nextClipURL()
        clipFinalURL = nil
        let nearMiss = clipNearMissURL != nil
        clipNearMissURL = nil
        let scores = clipScores
        let resolution = clipResolution, frameRate = clipFrameRate
        assetWriter = nil
        videoInput = nil
        adaptor = nil
        audioInput = nil
        currentClipURL = nil
        clipID &+= 1   // anything still scheduled for the old clip is ignored

        writer.finishWriting { [weak self] in
            guard let self else { return }
            var err = writer.error
            // Written to a temporary file; give it the clip's name in Documents.
            var savedURL = outURL
            if err == nil {
                do {
                    try? FileManager.default.removeItem(at: finalURL)
                    try FileManager.default.moveItem(at: outURL, to: finalURL)
                    savedURL = finalURL
                } catch {
                    err = error
                }
            }
            let detail = "pre=\(stats.preFrames) post=\(stats.postFrames) written=\(stats.appended) "
                + "failed=\(stats.failedAppends) maxQueue=\(stats.maxPending) setup=\(stats.setupMs)ms"
                + (stats.audioAppended + stats.audioFailed > 0
                   ? " audio=\(stats.audioAppended) audioFailed=\(stats.audioFailed)" : "")
            self.writingQueue.async {
                self.state = .buffering
                self.ring.removeAll()
                self.pending.removeAll()
                self.audioRing.removeAll()
                self.pendingAudio.removeAll()
                self.setArmed(false)
                // A near-miss wasn't a delivery: watch again at once.
                let cooldown = nearMiss ? 0 : self.config.cooldownDuration
                self.cooldownEndTime = Date().addingTimeInterval(cooldown)
                Telemetry.shared.event(err == nil ? (nearMiss ? "near_miss_saved" : "clip_saved") : "clip_failed", detail)
                let triggerOffset = self.clipTriggerOffset
                print("\(err == nil ? "✅" : "❌") [CricReel] clip \(id) \(savedURL.lastPathComponent): \(detail)")
                DispatchQueue.main.async {
                    if err == nil {
                        // For "follow the ball" playback (ClipZoom) and later analysis.
                        MainActor.assumeIsolated {
                            var capture = CaptureSettings.current
                            capture.resolution = resolution.rawValue
                            capture.frameRate = frameRate.rawValue
                            ClipMeta(triggerTime: triggerOffset, stumpBox: StumpBox.load(),
                                     capture: capture, scores: scores.isEmpty ? nil : scores)
                                .save(forClip: savedURL)
                        }
                    }
                    if let err {
                        self.lastError = err.localizedDescription
                    } else if nearMiss {
                        NotificationCenter.default.post(name: .nearMissClipSaved, object: savedURL)
                    } else {
                        self.lastSavedURL = savedURL
                        NotificationCenter.default.post(name: .newClipSaved, object: savedURL)
                    }
                    if nearMiss {
                        self.isRecording = false
                        self.isRecordingNearMiss = false
                    } else {
                        self.beginCooldownUI(duration: cooldown)
                    }
                }
            }
        }
    }

    // MARK: - Arming / cooldown

    /// writingQueue owns `armed`; the UI gets a copy.
    private func setArmed(_ value: Bool) {
        guard armed != value else { return }
        armed = value
        DispatchQueue.main.async { [weak self] in self?.isReadyForTrigger = value }
    }

    /// Main thread: drive the cooldown countdown shown in the UI.
    private func beginCooldownUI(duration: Double) {
        let end = Date().addingTimeInterval(duration)
        isRecording = false
        isCoolingDown = true
        cooldownRemaining = Int(ceil(duration))
        cooldownTimer?.invalidate()
        let timer = Timer(timeInterval: 0.25, repeats: true) { [weak self] timer in
            guard let self else { timer.invalidate(); return }
            let remaining = max(0, end.timeIntervalSinceNow)
            self.cooldownRemaining = Int(ceil(remaining))
            if remaining <= 0 {
                timer.invalidate()
                self.isCoolingDown = false
                // isReadyForTrigger follows once the ring refills with fresh frames.
            }
        }
        RunLoop.main.add(timer, forMode: .common)
        cooldownTimer = timer
    }

    // MARK: - Error Handling

    private enum WriterError: LocalizedError {
        case cannotAddInput, startFailed
        var errorDescription: String? {
            self == .cannotAddInput ? "Cannot add video input" : "startWriting failed"
        }
    }

    /// Runs on writingQueue.
    private func failWrite(_ msg: String) {
        print("❌ [CricReel] VideoWriter: \(msg)")
        Telemetry.shared.event("clip_failed", msg)
        if let writer = assetWriter, writer.status == .writing { writer.cancelWriting() }
        if let url = currentClipURL { try? FileManager.default.removeItem(at: url) }
        clipFinalURL = nil
        clipNearMissURL = nil
        assetWriter = nil
        videoInput = nil
        adaptor = nil
        audioInput = nil
        currentClipURL = nil
        pending.removeAll()
        ring.removeAll()
        pendingAudio.removeAll()
        audioRing.removeAll()
        clipID &+= 1
        state = .buffering
        setArmed(false)
        DispatchQueue.main.async { [weak self] in
            self?.isRecording = false
            self?.isRecordingNearMiss = false
            self?.lastError = msg
        }
    }

    // MARK: - Pixel Buffer Pool

    private func createPool(width: Int, height: Int, format: OSType) -> Bool {
        // Pre-allocate the pre-trigger ring plus a little headroom; the pool grows on demand.
        // (A fixed 60 was ~190 MB at 1080p but ~750 MB at 4K.)
        let poolAttrs  = [kCVPixelBufferPoolMinimumBufferCountKey: preTriggerTarget + 6] as CFDictionary
        let bufAttrs: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: format,
            kCVPixelBufferWidthKey  as String: width,
            kCVPixelBufferHeightKey as String: height,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:]
        ]
        let ret = CVPixelBufferPoolCreate(kCFAllocatorDefault, poolAttrs,
                                          bufAttrs as CFDictionary, &pixelBufferPool)
        return ret == kCVReturnSuccess
    }

    private func copyPixelBuffer(_ src: CVPixelBuffer) -> CVPixelBuffer? {
        guard let pool = pixelBufferPool else { return nil }
        var dst: CVPixelBuffer?
        guard CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &dst) == kCVReturnSuccess,
              let out = dst else { return nil }

        CVPixelBufferLockBaseAddress(src, .readOnly)
        CVPixelBufferLockBaseAddress(out, [])
        defer {
            CVPixelBufferUnlockBaseAddress(src, .readOnly)
            CVPixelBufferUnlockBaseAddress(out, [])
        }

        if CVPixelBufferIsPlanar(src) {
            for plane in 0..<CVPixelBufferGetPlaneCount(src) {
                guard let s = CVPixelBufferGetBaseAddressOfPlane(src, plane),
                      let d = CVPixelBufferGetBaseAddressOfPlane(out, plane) else { return nil }
                let height = CVPixelBufferGetHeightOfPlane(src, plane)
                let srcBPR = CVPixelBufferGetBytesPerRowOfPlane(src, plane)
                let dstBPR = CVPixelBufferGetBytesPerRowOfPlane(out, plane)
                if srcBPR == dstBPR {
                    memcpy(d, s, srcBPR * height)
                } else {
                    let rowBytes = min(srcBPR, dstBPR)
                    for row in 0..<height {
                        memcpy(d + row * dstBPR, s + row * srcBPR, rowBytes)
                    }
                }
            }
        } else if let s = CVPixelBufferGetBaseAddress(src),
                  let d = CVPixelBufferGetBaseAddress(out) {
            let height = CVPixelBufferGetHeight(src)
            let srcBPR = CVPixelBufferGetBytesPerRow(src)
            let dstBPR = CVPixelBufferGetBytesPerRow(out)
            if srcBPR == dstBPR {
                memcpy(d, s, srcBPR * height)
            } else {
                let rowBytes = min(srcBPR, dstBPR)
                for row in 0..<height {
                    memcpy(d + row * dstBPR, s + row * srcBPR, rowBytes)
                }
            }
        }
        return out
    }

    // MARK: - Helpers

    /// ~0.2 bits per pixel per frame — generous enough that a 150 km/h ball stays
    /// crisp instead of smearing into macroblocks. 1080p30 ≈ 12 Mbps, 1080p60 ≈ 25 Mbps,
    /// 4K30 ≈ 50 Mbps, 4K60 ≈ 100 Mbps.
    /// H.264 fallback bitrate (devices without HEVC encode).
    private func targetBitRate() -> Int {
        let bitsPerPixel = 0.2
        let rate = Double(videoWidth * videoHeight) * config.frameRate.value * bitsPerPixel
        return max(8_000_000, Int(rate))
    }

    /// Runs on writingQueue.
    private func cleanup() {
        if let writer = assetWriter, writer.status == .writing { writer.cancelWriting() }
        if let url = currentClipURL { try? FileManager.default.removeItem(at: url) }
        clipFinalURL = nil
        clipNearMissURL = nil
        assetWriter = nil
        videoInput = nil
        adaptor = nil
        audioInput = nil
        currentClipURL = nil
        ring.removeAll()
        pending.removeAll()
        audioRing.removeAll()
        pendingAudio.removeAll()
        lastFrameTime = nil
        clipID &+= 1
        state = .buffering
        setArmed(false)
        DispatchQueue.main.async { [weak self] in
            self?.isRecording = false
            self?.isRecordingNearMiss = false
        }
    }
}
