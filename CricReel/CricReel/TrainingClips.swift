//
//  TrainingClips.swift
//  CricReel
//
//  Clips kept to improve detection, outside any session:
//
//    Documents/Maybe/<session id>/     near-misses waiting for review ("possible missed balls")
//      criclip_….mp4 + .json (ClipMeta) + .maybe.json (who was batting / bowling)
//    Documents/Training/not_ball/      triggers that weren't a delivery ("Not a ball")
//    Documents/Training/missed_ball/   near-misses confirmed as balls (the model missed them)
//    Documents/Training/near_miss/     near-misses that weren't balls
//
//  Each training clip keeps its ClipMeta (.json: stump box, trigger time, model scores), so
//  the training crops can be cut from it directly. Pull the folder from the phone with
//  `xcrun devicectl device copy from … --source Documents/Training`, or use the Files app.
//

import Foundation

enum TrainingClips {
    enum Label: String, CaseIterable, Identifiable {
        case notBall = "not_ball"
        case missedBall = "missed_ball"
        case nearMiss = "near_miss"

        var id: String { rawValue }

        var title: String {
            switch self {
            case .notBall:    return "Not a ball"
            case .missedBall: return "Missed balls"
            case .nearMiss:   return "Near misses, not balls"
            }
        }
    }

    static var trainingDirectory: URL {
        ClipStore.documentsDirectory.appendingPathComponent("Training", isDirectory: true)
    }

    static func directory(_ label: Label) -> URL {
        let dir = trainingDirectory.appendingPathComponent(label.rawValue, isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    /// The clip's files: the video and the sidecars that share its name.
    static func companions(of clip: URL) -> [URL] {
        [clip, ClipMeta.url(forClip: clip), MaybeInfo.url(forClip: clip)]
    }

    /// Put a clip (and its sidecars) into Training/<label>. `move` takes it out of where it
    /// was; otherwise it is copied (APFS clones, so no extra space).
    static func keep(_ clip: URL, as label: Label, move: Bool) {
        let fm = FileManager.default
        guard fm.fileExists(atPath: clip.path) else { return }
        let dir = directory(label)
        let name = uniqueName(clip.deletingPathExtension().lastPathComponent, in: dir)
        for src in companions(of: clip) where fm.fileExists(atPath: src.path) {
            let suffix = String(src.lastPathComponent.dropFirst(clip.deletingPathExtension().lastPathComponent.count))
            let dst = dir.appendingPathComponent(name + suffix)
            if move { try? fm.moveItem(at: src, to: dst) } else { try? fm.copyItem(at: src, to: dst) }
        }
        Telemetry.shared.event("training_clip", "\(label.rawValue) \(clip.lastPathComponent)")
    }

    /// Number of clips and bytes per label, for the Developer screen.
    static func summary() -> [(label: Label, clips: Int, bytes: Int64)] {
        Label.allCases.map { label in
            let dir = trainingDirectory.appendingPathComponent(label.rawValue)
            let files = (try? FileManager.default.contentsOfDirectory(
                at: dir, includingPropertiesForKeys: [.fileSizeKey])) ?? []
            let bytes = files.reduce(Int64(0)) {
                $0 + Int64((try? $1.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
            }
            return (label, files.filter { $0.pathExtension == "mp4" }.count, bytes)
        }
    }

    static func deleteAll() {
        try? FileManager.default.removeItem(at: trainingDirectory)
    }

    // MARK: - Near-misses waiting for review

    static var maybeRoot: URL {
        ClipStore.documentsDirectory.appendingPathComponent("Maybe", isDirectory: true)
    }

    static func maybeDirectory(session: UUID) -> URL {
        maybeRoot.appendingPathComponent(session.uuidString, isDirectory: true)
    }

    /// Where the next near-miss clip of a session is written; its MaybeInfo is saved now.
    static func newMaybeURL(session: UUID, info: MaybeInfo) -> URL {
        let dir = maybeDirectory(session: session)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let fmt = DateFormatter()
        fmt.dateFormat = "yyyy-MM-dd_HH-mm-ss"
        let url = dir.appendingPathComponent(uniqueName("criclip_\(fmt.string(from: info.recordedAt))", in: dir) + ".mp4")
        info.save(forClip: url)
        return url
    }

    /// A session's near-miss clips, oldest first (only those whose video was written).
    static func maybeClips(session: UUID) -> [MaybeClip] {
        let dir = maybeDirectory(session: session)
        let files = (try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)) ?? []
        return files.filter { $0.pathExtension == "mp4" }
            .map { MaybeClip(url: $0, info: MaybeInfo.load(forClip: $0)) }
            .sorted { $0.info.recordedAt < $1.info.recordedAt }
    }

    static func deleteMaybeClips(session: UUID) {
        try? FileManager.default.removeItem(at: maybeDirectory(session: session))
    }

    /// `base`, or `base_2`, `base_3`, … if a clip with that name is already in `dir`.
    private static func uniqueName(_ base: String, in dir: URL) -> String {
        var name = base, n = 2
        while FileManager.default.fileExists(atPath: dir.appendingPathComponent(name + ".mp4").path) {
            name = "\(base)_\(n)"; n += 1
        }
        return name
    }
}

/// Who was batting and bowling when a near-miss clip was recorded.
struct MaybeInfo: Codable, Equatable {
    var recordedAt: Date
    var batterID: UUID?
    var bowlerID: UUID?

    static func url(forClip clip: URL) -> URL {
        clip.deletingPathExtension().appendingPathExtension("maybe.json")
    }

    func save(forClip clip: URL) {
        if let data = try? JSONEncoder().encode(self) { try? data.write(to: Self.url(forClip: clip)) }
    }

    static func load(forClip clip: URL) -> MaybeInfo {
        if let data = try? Data(contentsOf: url(forClip: clip)),
           let info = try? JSONDecoder().decode(MaybeInfo.self, from: data) { return info }
        let created = (try? clip.resourceValues(forKeys: [.creationDateKey]).creationDate) ?? .now
        return MaybeInfo(recordedAt: created)
    }
}

struct MaybeClip: Identifiable, Equatable {
    let url: URL
    var info: MaybeInfo
    var id: String { url.lastPathComponent }
}
