 //
//  VideoWriterTests.swift
//  CricReelTests
//
//  Feeds synthetic 30 fps frames to the clip writer: a clip must contain every frame
//  across the pre/post-trigger join with continuous timestamps, and a pause in capture
//  must never splice stale frames into a clip (a trigger right after a restart records
//  with a short pre-roll of fresh frames instead). With sound on, the clip gets an AAC
//  track covering the same span as the video.
//

import XCTest
import AVFoundation
@testable import CricReel

final class VideoWriterTests: XCTestCase {

    private let fps = 30.0
    private var formatDescription: CMVideoFormatDescription?
    private var savedURLs: [URL] = []

    override func tearDown() {
        savedURLs.forEach { try? FileManager.default.removeItem(at: $0) }
        super.tearDown()
    }

    private func makeWriter(pre: Double = 1, post: Double = 1, cooldown: Double = 0.5,
                            resolution: VideoResolution = .hd1080) -> VideoWriter {
        let writer = VideoWriter()
        writer.updateConfiguration(RecordingConfiguration(resolution: resolution, frameRate: .fps30,
                                                          preTriggerDuration: pre, postTriggerDuration: post,
                                                          cooldownDuration: cooldown))
        writer.startCamera()
        return writer
    }

    /// A small NV12 frame (the camera's pixel format) stamped at `index / fps` + `offset`.
    private var frameSize = (width: 320, height: 568)

    private func frame(_ index: Int, offset: Double = 0) -> CMSampleBuffer {
        var pb: CVPixelBuffer?
        CVPixelBufferCreate(kCFAllocatorDefault, frameSize.width, frameSize.height,
                            kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                            [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &pb)
        let buffer = pb!
        if formatDescription == nil {
            CMVideoFormatDescriptionCreateForImageBuffer(allocator: kCFAllocatorDefault, imageBuffer: buffer,
                                                         formatDescriptionOut: &formatDescription)
        }
        var timing = CMSampleTimingInfo(duration: CMTime(value: 1, timescale: 30),
                                        presentationTimeStamp: CMTime(seconds: Double(index) / fps + offset,
                                                                      preferredTimescale: 600),
                                        decodeTimeStamp: .invalid)
        var sb: CMSampleBuffer?
        CMSampleBufferCreateReadyWithImageBuffer(allocator: kCFAllocatorDefault, imageBuffer: buffer,
                                                 formatDescription: formatDescription!, sampleTiming: &timing,
                                                 sampleBufferOut: &sb)
        return sb!
    }

    /// Let the writer's queues and the main queue catch up.
    private func settle(_ seconds: Double = 0.2) {
        let e = expectation(description: "settle")
        DispatchQueue.main.asyncAfter(deadline: .now() + seconds) { e.fulfill() }
        wait(for: [e], timeout: seconds + 2)
    }

    /// Fill the ring, wait out the 0.5 s start-up guard, then one more frame arms it.
    private func arm(_ writer: VideoWriter, upTo last: Int, offset: Double = 0) {
        for i in 0..<last { writer.addFrame(frame(i, offset: offset)) }
        settle(0.7)
        writer.addFrame(frame(last, offset: offset))
        settle()
        // Copying 4K frames in the simulator can lag behind on a busy machine: give the
        // ring time to catch up rather than failing on a fixed wait.
        for _ in 0..<25 where !writer.isReadyForTrigger { settle(0.2) }
        XCTAssertTrue(writer.isReadyForTrigger, "ring should be armed")
    }

    private func frameTimes(of url: URL) throws -> [Double] {
        let asset = AVURLAsset(url: url)
        let track = asset.tracks(withMediaType: .video).first!
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: nil)
        reader.add(output)
        reader.startReading()
        var times: [Double] = []
        while let sb = output.copyNextSampleBuffer() {
            if CMSampleBufferGetNumSamples(sb) > 0 { times.append(CMSampleBufferGetPresentationTimeStamp(sb).seconds) }
        }
        return times.sorted()
    }

    func testClipHasEveryFrameAcrossTheTrigger() throws {
        let writer = makeWriter()
        arm(writer, upTo: 30)                         // ring = frames 1...30 (1 s)

        let saved = expectation(forNotification: .newClipSaved, object: nil) { note in
            if let url = note.object as? URL { self.savedURLs.append(url) }
            return true
        }
        writer.triggerRecording()
        // Post-trigger: frames 31...59 are inside the 1 s window, 60 closes the clip.
        // Fed in a burst, i.e. while the encoder is still being set up.
        for i in 31...60 { writer.addFrame(frame(i)) }
        wait(for: [saved], timeout: 10)

        let times = try frameTimes(of: XCTUnwrap(savedURLs.first))
        XCTAssertEqual(times.count, 59, "30 pre-trigger + 29 post-trigger frames")
        let gaps = zip(times.dropFirst(), times).map { $0 - $1 }
        XCTAssertEqual(gaps.max() ?? 0, 1 / fps, accuracy: 0.002, "no missing frames")
        // Span of 59 frames at 30 fps (the absolute start carries the encoder's one-frame
        // B-frame reorder offset, so check the span rather than the first timestamp).
        XCTAssertEqual((times.last ?? 0) - (times.first ?? 0), 58 / fps, accuracy: 0.002)
    }

    /// 4K: the encoder is started while waiting for a delivery, so a trigger streams
    /// straight in and no frame is lost after it (on a phone, starting it at the trigger
    /// took 5 s and dropped most post-trigger frames).
    func testFourKClipHasEveryFrameAcrossTheTrigger() throws {
        frameSize = (2160, 3840)
        let writer = makeWriter(resolution: .uhd4k)
        arm(writer, upTo: 30)
        // Waiting for the ball: the spare encoder starts (slower when the machine is busy).
        for _ in 0..<100 where !writer.hasSpareWriter { settle(0.1) }
        XCTAssertTrue(writer.hasSpareWriter, "encoder started while waiting")

        let saved = expectation(forNotification: .newClipSaved, object: nil) { note in
            if let url = note.object as? URL { self.savedURLs.append(url) }
            return true
        }
        writer.triggerRecording()
        for i in 31...60 { writer.addFrame(frame(i)) }
        // Encoding 4K in the simulator next to other tests can take a while (the phone's
        // hardware encoder is far faster).
        wait(for: [saved], timeout: 90)

        XCTAssertEqual(writer.lastSetupMs, 0, "the encoder started before the trigger was used")
        let url = try XCTUnwrap(savedURLs.first)
        XCTAssertEqual(url.deletingLastPathComponent().standardizedFileURL,
                       ClipStore.documentsDirectory.standardizedFileURL, "moved into Documents")
        XCTAssertTrue(url.lastPathComponent.hasPrefix("criclip_"))
        let track = try XCTUnwrap(AVURLAsset(url: url).tracks(withMediaType: .video).first)
        XCTAssertEqual(track.naturalSize.width, 2160)
        let times = try frameTimes(of: url)
        XCTAssertEqual(times.count, 59, "30 pre-trigger + 29 post-trigger frames")
        let gaps = zip(times.dropFirst(), times).map { $0 - $1 }
        XCTAssertEqual(gaps.max() ?? 0, 1 / fps, accuracy: 0.002, "no missing frames")
    }

    func testCapturePauseNeverSplicesStaleFrames() throws {
        let writer = makeWriter(cooldown: 0.2)
        arm(writer, upTo: 30)
        let saved = expectation(forNotification: .newClipSaved, object: nil) { note in
            if let url = note.object as? URL { self.savedURLs.append(url) }
            return true
        }
        writer.triggerRecording()
        for i in 31...60 { writer.addFrame(frame(i)) }
        wait(for: [saved], timeout: 10)
        settle(0.4)                                   // cooldown over

        // A few frames, then the camera pauses for 3 s and resumes: the frames from before
        // the pause must not count towards a full ring…
        for i in 61...85 { writer.addFrame(frame(i)) }
        for i in 0..<10 { writer.addFrame(frame(i, offset: 6)) }
        settle()
        XCTAssertFalse(writer.isReadyForTrigger, "ring restarts after a capture gap")

        // …but a delivery straight after the restart is still recorded, with the short
        // pre-roll of fresh frames only (no jump back to before the pause).
        let second = expectation(forNotification: .newClipSaved, object: nil) { note in
            if let url = note.object as? URL { self.savedURLs.append(url) }
            return true
        }
        writer.triggerRecording()
        for i in 10..<40 { writer.addFrame(frame(i, offset: 6)) }
        wait(for: [second], timeout: 10)
        let times = try frameTimes(of: XCTUnwrap(savedURLs.last))
        XCTAssertEqual(times.count, 39, "10 fresh pre-roll frames + 29 post-trigger")
        let gaps = zip(times.dropFirst(), times).map { $0 - $1 }
        XCTAssertEqual(gaps.max() ?? 0, 1 / fps, accuracy: 0.002, "no stale frames spliced in")
    }

    func testTriggerWithTooLittlePreRollIsIgnored() {
        let writer = makeWriter()
        settle(0.6)
        for i in 0..<5 { writer.addFrame(frame(i)) }  // under the ⅓ s partial minimum
        settle()
        let clip = expectation(forNotification: .newClipSaved, object: nil)
        clip.isInverted = true
        writer.triggerRecording()
        for i in 5..<45 { writer.addFrame(frame(i)) }
        wait(for: [clip], timeout: 1.5)
    }

    // MARK: - Sound

    private var audioFormat: CMAudioFormatDescription?
    private let sampleRate = 48_000.0
    private let samplesPerBuffer = 1024

    /// 1024 samples of 16-bit mono LPCM (a quiet tone) starting at `start` seconds.
    private func audio(at start: Double) -> CMSampleBuffer {
        if audioFormat == nil {
            var asbd = AudioStreamBasicDescription(mSampleRate: sampleRate, mFormatID: kAudioFormatLinearPCM,
                                                   mFormatFlags: kLinearPCMFormatFlagIsSignedInteger | kLinearPCMFormatFlagIsPacked,
                                                   mBytesPerPacket: 2, mFramesPerPacket: 1, mBytesPerFrame: 2,
                                                   mChannelsPerFrame: 1, mBitsPerChannel: 16, mReserved: 0)
            CMAudioFormatDescriptionCreate(allocator: kCFAllocatorDefault, asbd: &asbd, layoutSize: 0, layout: nil,
                                           magicCookieSize: 0, magicCookie: nil, extensions: nil,
                                           formatDescriptionOut: &audioFormat)
        }
        let bytes = samplesPerBuffer * 2
        var block: CMBlockBuffer?
        CMBlockBufferCreateWithMemoryBlock(allocator: kCFAllocatorDefault, memoryBlock: nil, blockLength: bytes,
                                           blockAllocator: kCFAllocatorDefault, customBlockSource: nil,
                                           offsetToData: 0, dataLength: bytes, flags: 0, blockBufferOut: &block)
        let samples = (0..<samplesPerBuffer).map { i in
            Int16(sin(Double(i) / 8) * 3000)
        }
        samples.withUnsafeBytes { raw in
            _ = CMBlockBufferReplaceDataBytes(with: raw.baseAddress!, blockBuffer: block!, offsetIntoDestination: 0, dataLength: bytes)
        }
        var sb: CMSampleBuffer?
        CMAudioSampleBufferCreateReadyWithPacketDescriptions(
            allocator: kCFAllocatorDefault, dataBuffer: block!, formatDescription: audioFormat!,
            sampleCount: samplesPerBuffer,
            presentationTimeStamp: CMTime(seconds: start, preferredTimescale: CMTimeScale(sampleRate)),
            packetDescriptions: nil, sampleBufferOut: &sb)
        return sb!
    }

    /// Feed frames `range` with the microphone buffers that fall in the same span.
    private func feed(_ writer: VideoWriter, frames range: ClosedRange<Int>, nextAudio: inout Double) {
        for i in range {
            let frameEnd = Double(i + 1) / fps
            while nextAudio < frameEnd {
                writer.addAudio(audio(at: nextAudio))
                nextAudio += Double(samplesPerBuffer) / sampleRate
            }
            writer.addFrame(frame(i))
        }
    }

    func testClipWithSoundHasAlignedAudioTrack() throws {
        let writer = makeWriter()
        writer.setAudioEnabled(true)
        var nextAudio = 0.0
        feed(writer, frames: 0...29, nextAudio: &nextAudio)
        settle(0.7)
        feed(writer, frames: 30...30, nextAudio: &nextAudio)
        settle()
        XCTAssertTrue(writer.isReadyForTrigger)

        let saved = expectation(forNotification: .newClipSaved, object: nil) { note in
            if let url = note.object as? URL { self.savedURLs.append(url) }
            return true
        }
        writer.triggerRecording()
        feed(writer, frames: 31...60, nextAudio: &nextAudio)
        wait(for: [saved], timeout: 10)

        let asset = AVURLAsset(url: try XCTUnwrap(savedURLs.first))
        let audioTrack = try XCTUnwrap(asset.tracks(withMediaType: .audio).first, "clip should have sound")
        let videoRange = try XCTUnwrap(asset.tracks(withMediaType: .video).first).timeRange
        let audioRange = audioTrack.timeRange
        // Sound covers the clip: starts with the first frame and lasts as long (within an
        // audio buffer or two, plus AAC priming).
        XCTAssertEqual(audioRange.start.seconds, videoRange.start.seconds, accuracy: 0.06)
        XCTAssertEqual(audioRange.duration.seconds, videoRange.duration.seconds, accuracy: 0.1)
        XCTAssertEqual(audioTrack.formatDescriptions.count, 1)

        // Saved compressed as HEVC (H.265), not the old H.264.
        let videoTrack = try XCTUnwrap(asset.tracks(withMediaType: .video).first)
        let videoFormat = try XCTUnwrap(videoTrack.formatDescriptions.first.map { $0 as! CMFormatDescription })
        XCTAssertEqual(CMFormatDescriptionGetMediaSubType(videoFormat), kCMVideoCodecType_HEVC)

        // …and the sound survives into a reel (with silent title cards around it).
        let reelURL = FileManager.default.temporaryDirectory.appendingPathComponent("reel_\(UUID().uuidString).mp4")
        savedURLs.append(reelURL)
        let info = OverlayInfo(left: OverlaySide(title: "KW", chips: [OverlayChip("0/0", "4/0")]), right: .empty,
                               delivery: "A → B", result: "4", accent: .four)
        let cards = ReelCards(title: "Test", teams: "A v B", details: "", scores: [], result: nil)
        let done = expectation(description: "reel")
        Task {
            do {
                _ = try await HighlightBuilder.stitch(clips: [ReelClip(url: asset.url, info: info)],
                                                      outputURL: reelURL, cards: cards)
            } catch { XCTFail("stitch failed: \(error)") }
            done.fulfill()
        }
        wait(for: [done], timeout: 60)
        let reel = AVURLAsset(url: reelURL)
        let reelAudio = try XCTUnwrap(reel.tracks(withMediaType: .audio).first, "reel should keep the clip's sound")
        // The exporter fills the card's gap with silence; the tone must start after the card.
        let reader = try AVAssetReader(asset: reel)
        let out = AVAssetReaderTrackOutput(track: reelAudio, outputSettings: [
            AVFormatIDKey: kAudioFormatLinearPCM, AVLinearPCMBitDepthKey: 16,
            AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: false, AVNumberOfChannelsKey: 1])
        reader.add(out)
        reader.startReading()
        var firstLoud: Double?
        while firstLoud == nil, let sb = out.copyNextSampleBuffer() {
            guard let block = CMSampleBufferGetDataBuffer(sb) else { continue }
            var length = 0
            var ptr: UnsafeMutablePointer<CChar>?
            CMBlockBufferGetDataPointer(block, atOffset: 0, lengthAtOffsetOut: nil, totalLengthOut: &length, dataPointerOut: &ptr)
            let rate = CMAudioFormatDescriptionGetStreamBasicDescription(CMSampleBufferGetFormatDescription(sb)!)!.pointee.mSampleRate
            ptr!.withMemoryRebound(to: Int16.self, capacity: length / 2) { samples in
                if let i = (0..<length / 2).first(where: { abs(Int(samples[$0])) > 1000 }) {
                    firstLoud = CMSampleBufferGetPresentationTimeStamp(sb).seconds + Double(i) / rate
                }
            }
        }
        XCTAssertEqual(try XCTUnwrap(firstLoud), HighlightBuilder.cardDuration, accuracy: 0.15,
                       "sound starts after the opening card")
    }

    func testClipWithoutSoundHasNoAudioTrack() throws {
        let writer = makeWriter()
        var nextAudio = 0.0
        feed(writer, frames: 0...29, nextAudio: &nextAudio)   // sound off: buffers ignored
        settle(0.7)
        feed(writer, frames: 30...30, nextAudio: &nextAudio)
        settle()
        let saved = expectation(forNotification: .newClipSaved, object: nil) { note in
            if let url = note.object as? URL { self.savedURLs.append(url) }
            return true
        }
        writer.triggerRecording()
        feed(writer, frames: 31...60, nextAudio: &nextAudio)
        wait(for: [saved], timeout: 10)
        let asset = AVURLAsset(url: try XCTUnwrap(savedURLs.first))
        XCTAssertTrue(asset.tracks(withMediaType: .audio).isEmpty)
    }
}
