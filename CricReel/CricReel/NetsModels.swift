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
    var isFinished: Bool

    @Relationship(deleteRule: .cascade, inverse: \NetDelivery.session) var deliveries: [NetDelivery]

    init(id: UUID = UUID(),
         date: Date = .now,
         venue: String = "",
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
        self.squadIDs = squadIDs
        self.tagsBowlers = tagsBowlers
        self.bowlerIDs = bowlerIDs
        self.autoAdvanceBowler = autoAdvanceBowler
        self.currentBatterID = currentBatterID
        self.currentBowlerID = currentBowlerID
        self.isFinished = isFinished
        self.deliveries = deliveries
    }

    var orderedDeliveries: [NetDelivery] {
        deliveries.sorted { $0.sequence < $1.sequence }
    }

    /// The bowler after `current` in the rotation (wraps around).
    func nextBowler(after current: UUID?) -> UUID? {
        guard !bowlerIDs.isEmpty else { return nil }
        guard let current, let i = bowlerIDs.firstIndex(of: current) else { return bowlerIDs.first }
        return bowlerIDs[(i + 1) % bowlerIDs.count]
    }

    /// Delete the session's clip files, on the phone and in the cloud (call before
    /// deleting the session).
    @MainActor
    func deleteClipFiles() {
        for d in deliveries { d.deleteClipFile() }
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
        if let f = clipFilename { try? FileManager.default.removeItem(at: ClipStore.url(forClip: f)) }
        CloudSync.shared.enqueueDeletion(cloudFileID)
    }
}
