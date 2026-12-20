//
//  NetsModels.swift
//  CricReel
//
//  Nets mode data: a session with the players present, and one record per captured
//  delivery tagged with the batter (and optionally the bowler). Kept separate from match
//  `Delivery` so match scorecards and journeys are untouched.
//

import Foundation
import SwiftData

@Model
final class NetSession {
    @Attribute(.unique) var id: UUID
    var date: Date
    var venue: String
    /// Optional name ("Evening nets"). The title joins name and venue; with no name it is
    /// the date (and "#2" when there are several sessions that day).
    var name: String = ""
    /// Players present today (the net squad).
    var squadIDs: [UUID]
    /// When false the session is "batter only": deliveries carry no bowler.
    var tagsBowlers: Bool
    /// Bowlers in rotation order (subset of the squad).
    var bowlerIDs: [UUID]
    /// Move to the next bowler in `bowlerIDs` after each captured delivery.
    var autoAdvanceBowler: Bool
    var currentBatterID: UUID?
    var currentBowlerID: UUID?
    /// Recording settings the session was captured with (`CaptureSettings`, JSON); nil for
    /// sessions recorded before they were saved.
    var captureSettingsData: Data?
    /// Capture with no batter chosen ("No batter — tag later"): clips are saved untagged.
    var capturesWithoutBatter: Bool = false
    var isFinished: Bool

    @Relationship(deleteRule: .cascade, inverse: \NetDelivery.session) var deliveries: [NetDelivery]

    /// Set by "End & Tag Clips" on the capture screen: the session screen opens tag mode
    /// when it comes back into view. Not stored.
    @Transient var wantsTagging = false

    init(id: UUID = UUID(),
         date: Date = .now,
         venue: String = "",
         name: String = "",
         squadIDs: [UUID] = [],
         tagsBowlers: Bool = false,
         bowlerIDs: [UUID] = [],
         autoAdvanceBowler: Bool = true,
         currentBatterID: UUID? = nil,
         currentBowlerID: UUID? = nil,
         isFinished: Bool = false,
         deliveries: [NetDelivery] = []) {
        self.id = id
        self.date = date
        self.venue = venue
        self.name = name
        self.squadIDs = squadIDs
        self.tagsBowlers = tagsBowlers
        self.bowlerIDs = bowlerIDs
        self.autoAdvanceBowler = autoAdvanceBowler
        self.currentBatterID = currentBatterID
        self.currentBowlerID = currentBowlerID
        self.isFinished = isFinished
        self.deliveries = deliveries
    }

    /// Title without the same-day number; use `title(among:)` where all sessions are known.
    var displayName: String { title(among: []) }

    /// "Evening nets · Zurich", or "11 Dec #2 · Zurich" when unnamed.
    func title(among sessions: [NetSession]) -> String {
        NetSessionNaming.title(name: name, venue: venue, date: date,
                               number: NetSessionNaming.sameDayNumber(of: date, among: sessions.map(\.date)))
    }

    var captureSettings: CaptureSettings? {
        get { CaptureSettings.decode(captureSettingsData) }
        set { captureSettingsData = newValue?.encoded }
    }

    /// Last delivery, or the start when nothing was captured.
    var lastActivity: Date { deliveries.map(\.timestamp).max() ?? date }

    /// Capture can be resumed on the day the session started, or within an hour of its
    /// last delivery (a session that runs past midnight). Otherwise start a new session.
    var canResume: Bool { NetSessionNaming.canResume(start: date, lastActivity: lastActivity) }

    var orderedDeliveries: [NetDelivery] {
        deliveries.sorted { $0.sequence < $1.sequence }
    }

    /// The bowler after `current` in the rotation (wraps around).
    func nextBowler(after current: UUID?) -> UUID? {
        guard !bowlerIDs.isEmpty else { return nil }
        guard let current, let i = bowlerIDs.firstIndex(of: current) else { return bowlerIDs.first }
        return bowlerIDs[(i + 1) % bowlerIDs.count]
    }

    // MARK: Squad changes (any time: during capture or afterwards)

    /// Add a player to the squad (no-op if already in it).
    func addToSquad(_ id: UUID) {
        if !squadIDs.contains(id) { squadIDs.append(id) }
    }

    /// Take a player out of the session: their clips become "No batter" / "No bowler".
    /// Returns how many clips were changed.
    @discardableResult
    func removeFromSquad(_ id: UUID) -> Int {
        var changed = 0
        for d in deliveries {
            if d.batterID == id { d.batterID = nil; changed += 1 }
            if d.bowlerID == id { d.bowlerID = nil; changed += 1 }
        }
        squadIDs.removeAll { $0 == id }
        bowlerIDs.removeAll { $0 == id }
        if currentBatterID == id { currentBatterID = nil }
        if currentBowlerID == id { currentBowlerID = nextBowler(after: nil) }
        if bowlerIDs.isEmpty { tagsBowlers = false }
        return changed
    }

    /// Swap one player for another everywhere in the session (squad position, bowling
    /// order, current batter / bowler, every tagged clip). Returns how many clips changed.
    @discardableResult
    func replaceInSquad(_ old: UUID, with new: UUID) -> Int {
        guard old != new else { return 0 }
        var changed = 0
        for d in deliveries {
            if d.batterID == old { d.batterID = new; changed += 1 }
            if d.bowlerID == old { d.bowlerID = new; changed += 1 }
        }
        func swap(_ list: [UUID]) -> [UUID] {
            var out: [UUID] = []
            for id in list {
                let mapped = id == old ? new : id
                if !out.contains(mapped) { out.append(mapped) }
            }
            return out
        }
        squadIDs = swap(squadIDs)
        if !squadIDs.contains(new) { squadIDs.append(new) }
        bowlerIDs = swap(bowlerIDs)
        if currentBatterID == old { currentBatterID = new }
        if currentBowlerID == old { currentBowlerID = new }
        return changed
    }

    /// Put a squad member in or out of the bowling rotation. Turning anyone on switches the
    /// session to tagging bowlers.
    func setBowls(_ id: UUID, _ bowls: Bool) {
        if bowls {
            addToSquad(id)
            if !bowlerIDs.contains(id) { bowlerIDs.append(id) }
            tagsBowlers = true
            if currentBowlerID == nil { currentBowlerID = id }
        } else {
            bowlerIDs.removeAll { $0 == id }
            if currentBowlerID == id { currentBowlerID = nextBowler(after: nil) }
            if bowlerIDs.isEmpty { tagsBowlers = false }
        }
    }

    /// Clips with no batter, or (when bowlers are tagged) no bowler.
    var untaggedCount: Int {
        deliveries.filter { $0.batterID == nil || (tagsBowlers && $0.bowlerID == nil) }.count
    }

    /// Delete the session's clip files, on the phone and in the cloud (call before
    /// deleting the session).
    @MainActor
    func deleteClipFiles() {
        for d in deliveries { d.deleteClipFile() }
        TrainingClips.deleteMaybeClips(session: id)
    }
}

@Model
final class NetDelivery {
    @Attribute(.unique) var id: UUID
    var timestamp: Date
    var sequence: Int
    var batterID: UUID?
    var bowlerID: UUID?
    var clipFilename: String?
    var session: NetSession?

    // Cloud copy (see CloudSync): CricReel/Nets/<date>/<batter>_<bowler>_<id>.mp4
    /// The uploaded file; nil until uploaded.
    var cloudFileID: String?
    /// Name the cloud copy has now; differs from the wanted name after a re-tag → rename.
    var cloudFileName: String?
    /// Folder (key) the cloud copy sits in; differs after a layout change → move.
    var cloudFolderKey: String?
    /// View link to the file.
    var cloudLink: String?
    /// Last sync error for this clip, cleared on success.
    var cloudError: String?

    init(id: UUID = UUID(),
         timestamp: Date = .now,
         sequence: Int,
         batterID: UUID?,
         bowlerID: UUID?,
         clipFilename: String?) {
        self.id = id
        self.timestamp = timestamp
        self.sequence = sequence
        self.batterID = batterID
        self.bowlerID = bowlerID
        self.clipFilename = clipFilename
    }

    /// Remove the clip from the phone and queue its removal from the cloud. Call before
    /// deleting the delivery.
    @MainActor
    func deleteClipFile() {
        if let f = clipFilename {
            try? FileManager.default.removeItem(at: ClipStore.url(forClip: f))
            ClipMeta.delete(forClip: ClipStore.url(forClip: f))
        }
        CloudSync.shared.enqueueDeletion(cloudFileID)
    }

    /// Not a delivery (a false trigger): the clip leaves the session but is kept as a
    /// training example (Training/not_ball). Call before deleting the delivery.
    @MainActor
    func keepAsNotBall() {
        if let f = clipFilename {
            TrainingClips.keep(ClipStore.url(forClip: f), as: .notBall, move: true)
        }
        CloudSync.shared.enqueueDeletion(cloudFileID)
    }
}

/// Session titles and when capture may resume. Pure, unit-tested.
enum NetSessionNaming {
    /// "Evening nets · Zurich"; no name → "11 Dec" or "11 Dec #2", then the venue.
    static func title(name: String, venue: String, date: Date, number: Int?,
                      calendar: Calendar = .current) -> String {
        let n = name.trimmingCharacters(in: .whitespaces)
        let v = venue.trimmingCharacters(in: .whitespaces)
        var first = n
        if first.isEmpty {
            let f = DateFormatter()
            f.timeZone = calendar.timeZone
            f.dateFormat = "d MMM"          // "11 Dec", same order in every locale
            first = f.string(from: date)
            if let number { first += " #\(number)" }
        }
        return v.isEmpty ? first : "\(first) · \(v)"
    }

    /// 1-based position of `date` among sessions on the same calendar day, or nil when it
    /// is the only one that day.
    static func sameDayNumber(of date: Date, among dates: [Date], calendar: Calendar = .current) -> Int? {
        let sameDay = dates.filter { calendar.isDate($0, inSameDayAs: date) }.sorted()
        guard sameDay.count > 1, let i = sameDay.firstIndex(of: date) else { return nil }
        return i + 1
    }

    static func canResume(start: Date, lastActivity: Date, now: Date = .now,
                          calendar: Calendar = .current) -> Bool {
        calendar.isDate(start, inSameDayAs: now) || now.timeIntervalSince(lastActivity) < 3600
    }
}
