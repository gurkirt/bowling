//
//  CloudStore.swift
//  CricReel
//
//  Provider-neutral cloud storage for nets clips.
//
//  `CloudStore` is the interface a provider implements (Google Drive today, see
//  `GoogleDriveStore`); `CloudLayout` decides where a clip lives and what it is called,
//  from its batter and bowler; `CloudPlan` works out what has to change in the cloud when
//  a clip is re-tagged after the fact. Layout and plan are pure and unit-tested.
//
//  Layout (folder titles follow the players' current names):
//
//      CricReel Nets/                     shared: anyone with the link can view
//        <Batter>/Batting/<clip>.mp4      the file itself
//        <Bowler>/Bowling/<clip>.mp4      a link (Drive shortcut) to the same file
//        Unassigned/Batting/…             clips with no batter
//
//  The account that uploads owns every file and folder (read & write); everyone else
//  views through the link.
//

import Foundation

/// A file or folder in the cloud.
struct CloudItem: Equatable {
    let id: String
    let name: String
    /// Page to open the item in a browser (Drive web view link).
    var webLink: URL?
}

enum CloudError: LocalizedError, Equatable {
    case notConfigured
    case notSignedIn
    case notFound
    case waitingForWiFi
    case cancelled
    case missingLocalFile
    case auth(String)
    case http(Int, String)
    case invalidResponse

    var errorDescription: String? {
        switch self {
        case .notConfigured:      return "Cloud storage isn't set up. Add a client ID in Settings → Cloud Backup."
        case .notSignedIn:        return "Not signed in to cloud storage."
        case .notFound:           return "The item no longer exists in the cloud."
        case .waitingForWiFi:     return "Waiting for Wi‑Fi."
        case .cancelled:          return "Cancelled."
        case .missingLocalFile:   return "The clip file is missing on this phone."
        case .auth(let m):        return "Sign-in failed: \(m)"
        case .http(let code, let m): return "Cloud error \(code): \(m)"
        case .invalidResponse:    return "Unexpected response from the cloud."
        }
    }
}

/// What a cloud provider must offer. Folders are addressed by a stable `key` (stored as an
/// app property) so they survive renames; titles are what people see.
protocol CloudStore: AnyObject {
    /// "Google Drive".
    var providerName: String { get }
    /// The provider has what it needs to sign in (e.g. an OAuth client ID).
    var isConfigured: Bool { get }
    var isSignedIn: Bool { get }
    /// Email or name of the signed-in account, for display.
    var accountName: String? { get }
    /// Allow uploads over cellular data.
    var allowsCellular: Bool { get set }

    @MainActor func signIn() async throws
    func signOut()

    /// The folder with this key under `parentID` (nil = top level), created if missing and
    /// renamed if its title differs.
    func findOrCreateFolder(key: String, title: String, parentID: String?) async throws -> CloudItem
    func uploadFile(at url: URL, name: String, parentID: String,
                    properties: [String: String]) async throws -> CloudItem
    /// Rename and/or move an item, and replace its app properties. nil = leave as is.
    func updateItem(id: String, newName: String?, moveFrom oldParentID: String?, to newParentID: String?,
                    properties: [String: String]?) async throws
    /// A link to `targetID` placed in another folder (Drive: a shortcut).
    func createLink(name: String, targetID: String, parentID: String) async throws -> CloudItem
    /// Remove an item (Drive: move to trash, recoverable for 30 days). Missing items are fine.
    func deleteItem(id: String) async throws
    /// Let anyone with the link view the item (and, for a folder, everything in it).
    /// Returns the link.
    func shareViewOnlyWithAnyone(id: String) async throws -> URL?
}

// MARK: - Layout

/// Where a clip should live, derived from its current tags.
struct CloudClipTarget: Equatable {
    var batterKey: String
    var batterTitle: String
    var bowlerKey: String?
    var bowlerTitle: String?
    var fileName: String
}

enum CloudLayout {
    static let rootKey = "root"
    static let rootTitle = "CricReel Nets"
    static let battingTitle = "Batting"
    static let bowlingTitle = "Bowling"
    static let unassignedTitle = "Unassigned"

    /// Stable key of a player's folder.
    static func playerKey(_ id: UUID?) -> String {
        id.map { "player-\($0.uuidString)" } ?? "unassigned"
    }

    static func battingKey(_ playerKey: String) -> String { playerKey + "/batting" }
    static func bowlingKey(_ playerKey: String) -> String { playerKey + "/bowling" }

    /// "2026-12-09 14.32.05 #7 Virat Kohli v Jasprit Bumrah.mp4". Sorts by time inside a
    /// folder; the sequence number matches the "#7" shown in the app.
    static func fileName(date: Date, sequence: Int, batter: String, bowler: String?,
                         timeZone: TimeZone = .current) -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.timeZone = timeZone
        f.dateFormat = "yyyy-MM-dd HH.mm.ss"
        var name = "\(f.string(from: date)) #\(sequence + 1) \(sanitize(batter))"
        if let bowler { name += " v \(sanitize(bowler))" }
        return name + ".mp4"
    }

    /// Remove characters that break file names on Drive downloads / desktop sync.
    static func sanitize(_ s: String) -> String {
        let bad = CharacterSet(charactersIn: "/\\:*?\"<>|").union(.controlCharacters).union(.newlines)
        let cleaned = s.unicodeScalars.map { bad.contains($0) ? " " : String($0) }.joined()
        let collapsed = cleaned.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        return collapsed.isEmpty ? "Unknown" : String(collapsed.prefix(60))
    }

    static let unknownPlayerTitle = "Unknown player"

    /// Where a clip with these tags belongs. `name` resolves a player ID to a full name
    /// (nil for a player deleted from the pool).
    static func target(date: Date, sequence: Int, batterID: UUID?, bowlerID: UUID?,
                       name: (UUID) -> String?, timeZone: TimeZone = .current) -> CloudClipTarget {
        func title(_ id: UUID?) -> String? {
            guard let id else { return nil }
            return sanitize(name(id) ?? unknownPlayerTitle)
        }
        let batterTitle = title(batterID) ?? unassignedTitle
        let bowlerTitle = title(bowlerID)
        return CloudClipTarget(
            batterKey: playerKey(batterID),
            batterTitle: batterTitle,
            bowlerKey: bowlerID.map { playerKey($0) },
            bowlerTitle: bowlerTitle,
            fileName: fileName(date: date, sequence: sequence, batter: batterTitle, bowler: bowlerTitle,
                               timeZone: timeZone))
    }
}

// MARK: - Plan

/// What the cloud holds for a clip today (mirrors the `cloud*` fields of `NetDelivery`).
struct CloudClipState: Equatable {
    var fileID: String?
    var batterKey: String?
    var bowlerKey: String?
    var fileName: String?
    var shortcutID: String?
}

/// The changes that bring the cloud copy of a clip in line with its tags.
struct CloudPlan: Equatable {
    /// No file yet: upload it (into the batter's folder, with the target name).
    var upload = false
    /// The batter changed: move the file to the new batter's folder.
    var moveFile = false
    /// The name changed (batter, bowler or a player's name was edited).
    var renameFile = false
    /// The bowler changed or was cleared: delete this link.
    var removeShortcutID: String?
    /// A bowler is set and has no link yet: create one in their Bowling folder.
    var addShortcut = false
    /// Same bowler, but the file was renamed: rename the link too.
    var renameShortcut = false

    var isEmpty: Bool { self == CloudPlan() }

    static func make(state: CloudClipState, target: CloudClipTarget) -> CloudPlan {
        var plan = CloudPlan()
        guard state.fileID != nil else {
            plan.upload = true
            plan.addShortcut = target.bowlerKey != nil
            // A stale link from an earlier upload that was lost.
            plan.removeShortcutID = state.shortcutID
            return plan
        }
        plan.moveFile = state.batterKey != target.batterKey
        plan.renameFile = state.fileName != target.fileName
        let bowlerChanged = state.bowlerKey != target.bowlerKey
        if let link = state.shortcutID, bowlerChanged || target.bowlerKey == nil {
            plan.removeShortcutID = link
        }
        if target.bowlerKey != nil {
            if bowlerChanged || state.shortcutID == nil {
                plan.addShortcut = true
            } else if plan.renameFile {
                plan.renameShortcut = true
            }
        }
        return plan
    }
}
