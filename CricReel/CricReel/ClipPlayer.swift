//
//  ClipPlayer.swift
//  CricReel
//
//  Full-screen clip player for reviewing deliveries.
//
//  Gestures on the video:
//    tap                 pause / play (controls fade in)
//    drag sideways       scrub, frame-accurate (pauses while you scrub)
//    swipe up / down     next / previous clip
//    pinch               zoom in on anything; drag to move around; double-tap to reset
//  Controls: timeline with a marker at the release, frame back / forward, speed (1×, ½×, ¼×),
//  "follow the ball" auto-zoom, share. Controls hide themselves while playing.
//

import SwiftUI
import AVFoundation

/// AVPlayer wrapper: loops, plays at a chosen speed, reports time, scrubs and steps frames.
@MainActor
final class LoopingPlayer: ObservableObject {
    let player = AVPlayer()
    @Published private(set) var rate: Float = 1.0
    @Published private(set) var isPlaying = true
    @Published private(set) var currentTime: Double = 0
    @Published private(set) var duration: Double = 0
    /// Increments every time playback wraps — lets overlays re-run their reveal.
    @Published private(set) var loopCount = 0
    private var endObserver: NSObjectProtocol?
    private var timeObserver: Any?
    private var isScrubbing = false

    /// Play `url` looping; with `zoom`, follow the ball (ClipZoom) — the file is untouched.
    func start(url: URL, zoom: Bool = SettingsStore.shared.followBallZoom, preTrigger: Double? = nil) {
        removeObservers()
        // Play clip sound even with the ring/silent switch off (capture is never running
        // here: it stops when the scoring / nets screen goes away).
        try? AVAudioSession.sharedInstance().setCategory(.playback, mode: .moviePlayback)
        let item = AVPlayerItem(url: url)
        player.replaceCurrentItem(with: item)
        currentTime = 0
        duration = 0
        Task {
            if let d = try? await item.asset.load(.duration), d.seconds.isFinite { duration = d.seconds }
        }
        if zoom {
            Task {
                let meta = ClipMeta.load(forClip: url, preTrigger: preTrigger)
                if let composition = await ClipZoom.composition(for: item.asset, meta: meta, config: .current) {
                    item.videoComposition = composition
                }
            }
        }
        player.actionAtItemEnd = .none
        endObserver = NotificationCenter.default.addObserver(
            forName: .AVPlayerItemDidPlayToEndTime, object: item, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self else { return }
                self.player.seek(to: .zero, toleranceBefore: .zero, toleranceAfter: .zero)
                if self.isPlaying { self.player.playImmediately(atRate: self.rate) }
                self.loopCount += 1
            }
        }
        timeObserver = player.addPeriodicTimeObserver(forInterval: CMTime(value: 1, timescale: 60),
                                                      queue: .main) { [weak self] t in
            MainActor.assumeIsolated {
                guard let self, !self.isScrubbing else { return }
                self.currentTime = t.seconds
            }
        }
        if isPlaying { player.playImmediately(atRate: rate) } else { player.pause() }
    }

    func play() {
        // From the very end, start over.
        if duration > 0, currentTime >= duration - 0.05 { seek(to: 0) }
        isPlaying = true
        player.playImmediately(atRate: rate)
    }

    func pause() {
        isPlaying = false
        player.pause()
    }

    func togglePlay() { isPlaying ? pause() : play() }

    func setRate(_ r: Float) {
        rate = r
        if isPlaying { player.playImmediately(atRate: r) }
    }

    /// Frame-accurate jump.
    func seek(to seconds: Double) {
        let t = max(0, duration > 0 ? min(seconds, duration) : seconds)
        currentTime = t
        player.seek(to: CMTime(seconds: t, preferredTimescale: 600), toleranceBefore: .zero, toleranceAfter: .zero)
    }

    func beginScrub() {
        isScrubbing = true
        player.pause()
    }

    func endScrub(resume: Bool) {
        isScrubbing = false
        if resume { play() } else { pause() }
    }

    /// One frame forward / back (pauses).
    func step(_ frames: Int) {
        pause()
        player.currentItem?.step(byCount: frames)
        currentTime = player.currentTime().seconds
    }

    func stop() {
        player.pause()
        removeObservers()
    }

    private func removeObservers() {
        if let endObserver { NotificationCenter.default.removeObserver(endObserver) }
        endObserver = nil
        if let timeObserver { player.removeTimeObserver(timeObserver) }
        timeObserver = nil
    }
}

struct ClipPlayerView: View {
    let items: [ClipItem]
    @State private var index: Int
    @Environment(\.dismiss) private var dismiss
    @StateObject private var controller = LoopingPlayer()
    @ObservedObject private var settings = SettingsStore.shared
    @State private var isPreparingShare = false
    @State private var shareURL: PlayableURL?

    // Chrome
    @State private var controlsVisible = true
    @State private var hideTask: Task<Void, Never>?
    @State private var flash: String?            // big centre icon after tap / step

    // Gestures
    private enum DragAxis { case horizontal, vertical }
    @State private var dragAxis: DragAxis?
    @State private var scrubStart: Double = 0
    @State private var wasPlayingBeforeScrub = false
    @State private var swipeOffset: CGFloat = 0
    @State private var zoom: CGFloat = 1
    @State private var zoomBase: CGFloat = 1
    @State private var pan: CGSize = .zero
    @State private var panBase: CGSize = .zero

    private let speeds: [Float] = [1.0, 0.5, 0.25]

    init(items: [ClipItem], startIndex: Int) {
        self.items = items
        _index = State(initialValue: min(max(0, startIndex), max(0, items.count - 1)))
    }

    private var item: ClipItem { items[index] }

    /// Seconds into the clip where the ball is released (for the timeline marker).
    private var releaseTime: Double {
        ClipMeta.load(forClip: ClipStore.url(forClip: item.filename), preTrigger: item.preTrigger).triggerTime
    }

    var body: some View {
        GeometryReader { geo in
            ZStack {
                Color.black.ignoresSafeArea()
                video(in: geo.size)
                if let flash {
                    Image(systemName: flash)
                        .font(.system(size: 54, weight: .semibold))
                        .foregroundStyle(.white)
                        .padding(26)
                        .background(.ultraThinMaterial.opacity(0.8), in: Circle())
                        .transition(.scale(scale: 0.8).combined(with: .opacity))
                        .allowsHitTesting(false)
                }
                if controlsVisible {
                    VStack(spacing: 0) {
                        topBar
                        Spacer()
                        bottomControls
                    }
                    .transition(.opacity)
                }
            }
        }
        .statusBarHidden(!controlsVisible)
        .persistentSystemOverlays(.hidden)
        .preferredColorScheme(.dark)
        .sheet(item: $shareURL) { ShareSheet(url: $0.url) }
        .onAppear {
            load()
            scheduleHide()
        }
        .onDisappear {
            hideTask?.cancel()
            controller.stop()
        }
        .onChange(of: controller.isPlaying) { _, playing in
            if playing { scheduleHide() } else { showControls(autoHide: false) }
        }
    }

    // MARK: - Video + gestures

    private func video(in size: CGSize) -> some View {
        PlayerLayerView(player: controller.player)
            .overlay {
                // Match clips: score chips + reveal, replayed after every swipe and loop.
                if let info = item.info {
                    ClipOverlayView(info: info,
                                    revealDelay: SettingsStore.shared.overlayRevealDelay / Double(controller.rate))
                        .id("\(index)-\(controller.loopCount)")
                }
            }
            .scaleEffect(zoom)
            .offset(x: pan.width, y: pan.height + swipeOffset)
            .ignoresSafeArea()
            .contentShape(Rectangle())
            .gesture(dragGesture(width: size.width, height: size.height))
            .simultaneousGesture(pinchGesture)
            .onTapGesture(count: 2) {
                guard zoom > 1 else { return }
                withAnimation(.snappy) { zoom = 1; zoomBase = 1; pan = .zero; panBase = .zero }
            }
            .onTapGesture {
                controller.togglePlay()
                flashIcon(controller.isPlaying ? "play.fill" : "pause.fill")
            }
    }

    /// Sideways = scrub, up/down = change clip; once zoomed in, dragging moves the view.
    private func dragGesture(width: CGFloat, height: CGFloat) -> some Gesture {
        DragGesture(minimumDistance: 12)
            .onChanged { v in
                if zoom > 1.01 {
                    pan = clampedPan(CGSize(width: panBase.width + v.translation.width,
                                            height: panBase.height + v.translation.height),
                                     width: width, height: height)
                    return
                }
                if dragAxis == nil {
                    dragAxis = abs(v.translation.width) > abs(v.translation.height) ? .horizontal : .vertical
                    if dragAxis == .horizontal {
                        wasPlayingBeforeScrub = controller.isPlaying
                        scrubStart = controller.currentTime
                        controller.beginScrub()
                        showControls(autoHide: false)
                    }
                }
                switch dragAxis {
                case .horizontal:
                    // The full width of the screen spans the whole clip.
                    let d = controller.duration > 0 ? controller.duration : 4
                    controller.seek(to: scrubStart + Double(v.translation.width / width) * d)
                case .vertical:
                    swipeOffset = v.translation.height * 0.35
                case nil:
                    break
                }
            }
            .onEnded { v in
                if zoom > 1.01 {
                    panBase = pan
                    return
                }
                switch dragAxis {
                case .horizontal:
                    controller.endScrub(resume: wasPlayingBeforeScrub)
                case .vertical:
                    let dy = v.predictedEndTranslation.height
                    withAnimation(.snappy) { swipeOffset = 0 }
                    if abs(dy) > 120 { step(dy < 0 ? 1 : -1) }
                case nil:
                    break
                }
                dragAxis = nil
            }
    }

    private var pinchGesture: some Gesture {
        MagnifyGesture()
            .onChanged { v in
                zoom = min(5, max(1, zoomBase * v.magnification))
                if !controller.isPlaying { showControls(autoHide: false) }
            }
            .onEnded { _ in
                zoomBase = zoom
                if zoom <= 1.01 {
                    withAnimation(.snappy) { zoom = 1; zoomBase = 1; pan = .zero; panBase = .zero }
                }
            }
    }

    private func clampedPan(_ p: CGSize, width: CGFloat, height: CGFloat) -> CGSize {
        let maxX = width * (zoom - 1) / 2, maxY = height * (zoom - 1) / 2
        return CGSize(width: min(maxX, max(-maxX, p.width)), height: min(maxY, max(-maxY, p.height)))
    }

    // MARK: - Chrome

    private var topBar: some View {
        HStack(spacing: 12) {
            CircleButton(systemImage: "xmark") { dismiss() }
                .accessibilityLabel("Close")
            Spacer(minLength: 0)
            if item.info == nil, let caption = item.caption {
                Text(caption)
                    .font(.subheadline.weight(.semibold))
                    .lineLimit(1)
                    .padding(.horizontal, 14).padding(.vertical, 8)
                    .background(.ultraThinMaterial, in: Capsule())
            }
            Spacer(minLength: 0)
            shareMenu
        }
        .foregroundStyle(.white)
        .padding(.horizontal, 16)
        .padding(.top, 8)
    }

    private var shareMenu: some View {
        Menu {
            Button { Task { await prepareShare() } } label: {
                Label(settings.followBallZoom && item.info == nil ? "Share Video (zoomed)" : "Share Video",
                      systemImage: "square.and.arrow.up")
            }
            if let link = item.link {
                ShareLink(item: link) { Label("Share Drive Link", systemImage: "link") }
                Button { UIPasteboard.general.url = link } label: { Label("Copy Drive Link", systemImage: "doc.on.doc") }
            }
        } label: {
            ZStack {
                if isPreparingShare { ProgressView().tint(.white) }
                else { Image(systemName: "square.and.arrow.up").font(.body.weight(.semibold)) }
            }
            .frame(width: 40, height: 40)
            .background(.ultraThinMaterial, in: Circle())
        }
        .disabled(isPreparingShare)
        .accessibilityLabel("Share")
    }

    private var bottomControls: some View {
        VStack(spacing: 14) {
            Timeline(current: controller.currentTime, duration: controller.duration, release: releaseTime,
                     onScrubBegan: {
                         wasPlayingBeforeScrub = controller.isPlaying
                         controller.beginScrub()
                         showControls(autoHide: false)
                     },
                     onScrub: { controller.seek(to: $0) },
                     onScrubEnded: { controller.endScrub(resume: wasPlayingBeforeScrub) })

            HStack(spacing: 0) {
                // Speed
                Menu {
                    Picker("Speed", selection: Binding(get: { controller.rate }, set: { controller.setRate($0) })) {
                        ForEach(speeds, id: \.self) { Text(speedLabel($0)).tag($0) }
                    }
                } label: {
                    Text(speedLabel(controller.rate))
                        .font(.subheadline.weight(.bold)).monospacedDigit()
                        .frame(width: 52, height: 34)
                        .background(.white.opacity(controller.rate == 1 ? 0.12 : 0.9), in: Capsule())
                        .foregroundStyle(controller.rate == 1 ? .white : .black)
                }
                .accessibilityLabel("Speed \(speedLabel(controller.rate))")
                Spacer()
                CircleButton(systemImage: "backward.frame.fill", size: 44) { stepFrame(-1) }
                    .accessibilityLabel("Back one frame")
                Spacer()
                CircleButton(systemImage: controller.isPlaying ? "pause.fill" : "play.fill", size: 64,
                             prominent: true) {
                    controller.togglePlay()
                }
                .accessibilityLabel(controller.isPlaying ? "Pause" : "Play")
                Spacer()
                CircleButton(systemImage: "forward.frame.fill", size: 44) { stepFrame(1) }
                    .accessibilityLabel("Forward one frame")
                Spacer()
                // Follow-the-ball auto zoom
                Button {
                    settings.followBallZoom.toggle()
                    reload()
                } label: {
                    Image(systemName: "scope")
                        .font(.body.weight(.semibold))
                        .frame(width: 52, height: 34)
                        .background(.white.opacity(settings.followBallZoom ? 0.9 : 0.12), in: Capsule())
                        .foregroundStyle(settings.followBallZoom ? .black : .white)
                }
                .accessibilityLabel(settings.followBallZoom ? "Follow the ball: on" : "Follow the ball: off")
            }

            HStack {
                if items.count > 1 {
                    Label("\(index + 1) of \(items.count) · swipe up for next", systemImage: "arrow.up.and.down")
                        .labelStyle(.titleAndIcon)
                }
                Spacer()
                if zoom > 1.01 {
                    Button {
                        withAnimation(.snappy) { zoom = 1; zoomBase = 1; pan = .zero; panBase = .zero }
                    } label: {
                        Label(String(format: "%.1f×  Reset", zoom), systemImage: "arrow.down.right.and.arrow.up.left")
                    }
                }
            }
            .font(.caption)
            .foregroundStyle(.white.opacity(0.7))
        }
        .foregroundStyle(.white)
        .padding(.horizontal, 20)
        .padding(.top, 18)
        .padding(.bottom, 12)
        .background(LinearGradient(colors: [.clear, .black.opacity(0.75)], startPoint: .top, endPoint: .bottom)
            .ignoresSafeArea())
    }

    // MARK: - Actions

    private func load() {
        controller.start(url: ClipStore.url(forClip: item.filename), zoom: settings.followBallZoom,
                         preTrigger: item.preTrigger)
    }

    /// Re-open the current clip (zoom toggled) at the same moment.
    private func reload() {
        let t = controller.currentTime
        load()
        controller.seek(to: t)
    }

    /// Next / previous clip.
    private func step(_ delta: Int) {
        let next = index + delta
        guard items.indices.contains(next) else {
            flashIcon(delta > 0 ? "checkmark" : "arrow.up.to.line")
            return
        }
        zoom = 1; zoomBase = 1; pan = .zero; panBase = .zero
        withAnimation(.easeInOut(duration: 0.15)) { index = next }
        load()
        controller.play()   // a new clip always starts playing, like Photos
    }

    private func stepFrame(_ n: Int) {
        controller.step(n)
        showControls(autoHide: false)
    }

    private func flashIcon(_ name: String) {
        withAnimation(.snappy(duration: 0.15)) { flash = name }
        Task {
            try? await Task.sleep(for: .milliseconds(550))
            withAnimation(.easeOut(duration: 0.25)) { if flash == name { flash = nil } }
        }
        showControls(autoHide: controller.isPlaying)
    }

    private func showControls(autoHide: Bool) {
        withAnimation(.easeOut(duration: 0.2)) { controlsVisible = true }
        if autoHide { scheduleHide() } else { hideTask?.cancel() }
    }

    /// Hide controls after a few seconds of playing.
    private func scheduleHide() {
        hideTask?.cancel()
        hideTask = Task {
            try? await Task.sleep(for: .seconds(3))
            guard !Task.isCancelled, controller.isPlaying else { return }
            withAnimation(.easeOut(duration: 0.3)) { controlsVisible = false }
        }
    }

    private func speedLabel(_ sp: Float) -> String {
        sp == 1.0 ? "1×" : (sp == 0.5 ? "½×" : "¼×")
    }

    private func prepareShare() async {
        let url = ClipStore.url(forClip: item.filename)
        isPreparingShare = true
        defer { isPreparingShare = false }
        if let info = item.info {
            let clip = ReelClip(url: url, info: info)
            if let out = await HighlightBuilder.shared.exportCaptionedClip(clip) { shareURL = PlayableURL(url: out) }
        } else if settings.followBallZoom {
            // Nets clips: as watched (zoomed) when the zoom is on, else as recorded.
            shareURL = PlayableURL(url: await ClipZoom.export(url, preTrigger: item.preTrigger) ?? url)
        } else {
            shareURL = PlayableURL(url: url)
        }
    }
}

// MARK: - Building blocks

/// Round translucent button.
private struct CircleButton: View {
    let systemImage: String
    var size: CGFloat = 40
    var prominent = false
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Image(systemName: systemImage)
                .font(.system(size: size * (prominent ? 0.38 : 0.4), weight: .semibold))
                .frame(width: size, height: size)
                .foregroundStyle(prominent ? .black : .white)
                .background(prominent ? AnyShapeStyle(.white) : AnyShapeStyle(.ultraThinMaterial), in: Circle())
                .contentTransition(.symbolEffect(.replace))
        }
        .buttonStyle(.plain)
    }
}

/// Scrubbable timeline with a tick at the release and the time.
private struct Timeline: View {
    let current: Double
    let duration: Double
    let release: Double
    let onScrubBegan: () -> Void
    let onScrub: (Double) -> Void
    let onScrubEnded: () -> Void

    @State private var dragging = false

    var body: some View {
        VStack(spacing: 6) {
            GeometryReader { geo in
                let w = geo.size.width
                let d = max(duration, 0.01)
                let x = CGFloat(min(1, max(0, current / d))) * w
                ZStack(alignment: .leading) {
                    Capsule().fill(.white.opacity(0.25)).frame(height: dragging ? 8 : 5)
                    Capsule().fill(.white).frame(width: x, height: dragging ? 8 : 5)
                    // Release marker
                    if duration > 0, release > 0, release < duration {
                        Capsule().fill(Color(red: 0.78, green: 0.96, blue: 0.2))
                            .frame(width: 3, height: 16)
                            .offset(x: CGFloat(release / d) * w - 1.5)
                    }
                    Circle().fill(.white)
                        .frame(width: dragging ? 22 : 14, height: dragging ? 22 : 14)
                        .shadow(radius: 3)
                        .offset(x: x - (dragging ? 11 : 7))
                }
                .frame(height: 24)
                .contentShape(Rectangle())
                .gesture(
                    DragGesture(minimumDistance: 0)
                        .onChanged { v in
                            if !dragging { dragging = true; onScrubBegan() }
                            onScrub(Double(min(w, max(0, v.location.x)) / w) * duration)
                        }
                        .onEnded { _ in
                            dragging = false
                            onScrubEnded()
                        }
                )
                .animation(.snappy(duration: 0.15), value: dragging)
            }
            .frame(height: 24)
            HStack {
                Text(String(format: "%.2f s", current)).monospacedDigit()
                Spacer()
                if duration > 0, release > 0, release < duration {
                    Text(String(format: "release %+.2f s", current - release))
                        .monospacedDigit()
                        .foregroundStyle(Color(red: 0.78, green: 0.96, blue: 0.2))
                }
                Spacer()
                Text(String(format: "%.2f s", duration)).monospacedDigit()
            }
            .font(.caption2.weight(.medium))
            .foregroundStyle(.white.opacity(0.75))
        }
    }
}
