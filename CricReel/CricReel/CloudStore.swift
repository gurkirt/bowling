//
//  CloudStore.swift
//  CricReel
//
//  Provider-neutral cloud storage for clips and match data.
//
//  `CloudStore` is what a provider implements (Google Drive today, see `GoogleDriveStore`);
//  `CloudLayout` decides folder and file names. Pure and unit-tested.
//
//  Layout — one folder the app owns; it can't see anything else in the Drive:
//
//      CricReel/                                   anyone with the link can view
//        Matches/
//          2026-12-09 Kerala Warriors v Gladiators/
//            match.json                            every ball, machine-readable
//            scorecard.txt                         for people
//            1-3.2_Virat-Kohli_Jasprit-Bumrah_1a2b3c4d.mp4
//        Nets/
//          2026-12-09/
//            Evening nets · Zurich/                one folder per session (its share link)
//              Virat-Kohli_Jasprit-Bumrah_1a2b3c4d.mp4
//
//  Clip names are <batter>_<bowler>_<id>: spaces become "-", an untagged player is
//  "No-Batter" / "No-Bowler", and
//  the id (from the clip's record in the app) keeps names unique. Re-tagging a clip only
//  renames it. The account that uploads owns everything (read & write).
//

import Foundation

/// A file or folder in the cloud.
struct CloudItem: Equatable {
    let id: String
    let name: String
    /// Page to open the item in a browser.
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
        case .notConfigured:      return "Google Drive isn't set up in this build of the app."
        case .notSignedIn:        return "Not connected to Google Drive."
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

/// What a cloud provider must offer. Folders are addressed by a stable `key` (stored with
/// the folder) so they survive renames; titles are what people see.
protocol CloudStore: AnyObject {
    /// "Google Drive".
    var providerName: String { get }
    /// The app has what it needs to sign in (e.g. a built-in OAuth client ID).
    var isConfigured: Bool { get }
    var isSignedIn: Bool { get }
    /// Email or name of the signed-in account, for display.
    var accountName: String? { get }
    /// Allow clip uploads over cellular data.
    var allowsCellular: Bool { get set }

    @MainActor func signIn() async throws
    func signOut()

    /// The folder with this key under `parentID` (nil = top level), created if missing and
    /// renamed if its title differs.
    func findOrCreateFolder(key: String, title: String, parentID: String?) async throws -> CloudItem
    /// A file (not a folder) the app made whose name contains `text`, optionally only in
    /// one folder. Lets a sync that lost its local records (reinstall, reset store) find
    /// what is already uploaded instead of uploading it again.
    func findFile(nameContains text: String, parentID: String?) async throws -> CloudItem?
    func uploadFile(at url: URL, name: String, mimeType: String, parentID: String) async throws -> CloudItem
    func uploadData(_ data: Data, name: String, mimeType: String, parentID: String) async throws -> CloudItem
    /// Replace the contents of an existing file.
    func updateData(id: String, data: Data, mimeType: String) async throws
    func rename(id: String, to name: String) async throws
    /// Put an item in `folderID` (taking it out of its other folders). No-op if already there.
    func move(id: String, toFolder folderID: String) async throws
    /// Remove an item (Drive: to the trash, recoverable for 30 days). Missing items are fine.
    func deleteItem(id: String) async throws
    /// Let anyone with the link view the item (for a folder: everything in it). Returns the link.
    func shareViewOnlyWithAnyone(id: String) async throws -> URL?
}

// MARK: - Layout

/// A folder on the path to a file: stable key + visible title.
struct CloudFolder: Equatable {
    let key: String
    let title: String
}

enum CloudLayout {
    static let root = CloudFolder(key: "root", title: "CricReel")
    static let matches = CloudFolder(key: "matches", title: "Matches")
    static let nets = CloudFolder(key: "nets", title: "Nets")
    static let matchDataName = "match.json"
    static let scorecardName = "scorecard.txt"
    static let none = "NA"
    static let noBatter = "No-Batter"
    static let noBowler = "No-Bowler"

    /// CricReel/Nets/2026-12-09/<session> — one folder per session, keyed by the session
    /// so renaming it renames the folder.
    static func netsPath(sessionID: UUID, date: Date, sessionTitle: String,
                         timeZone: TimeZone = .current) -> [CloudFolder] {
        let day = dayString(date, timeZone: timeZone)
        return [root, nets, CloudFolder(key: "nets/\(day)", title: day),
                CloudFolder(key: "nets-session-\(sessionID.uuidString)", title: sanitize(sessionTitle))]
    }

    /// Session folder title inside its day folder: "Evening nets · Zurich", else "Session 2".
    static func sessionFolderTitle(name: String, venue: String, number: Int?) -> String {
        let parts = [name, venue].map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        return parts.isEmpty ? "Session \(number ?? 1)" : parts.joined(separator: " · ")
    }

    /// CricReel/Matches/2026-12-09 Kerala Warriors v Gladiators
    static func matchPath(id: UUID, date: Date, teamA: String, teamB: String,
                          timeZone: TimeZone = .current) -> [CloudFolder] {
        let title = "\(dayString(date, timeZone: timeZone)) \(sanitize(teamA)) v \(sanitize(teamB))"
        return [root, matches, CloudFolder(key: "match-\(id.uuidString)", title: title)]
    }

    /// "Virat-Kohli_Jasprit-Bumrah_1a2b3c4d.mp4"
    static func netClipName(batter: String?, bowler: String?, id: UUID) -> String {
        "\(part(batter, missing: noBatter))_\(part(bowler, missing: noBowler))_\(shortID(id)).mp4"
    }

    /// "1-3.2_Virat-Kohli_Jasprit-Bumrah_1a2b3c4d.mp4": innings-over.ball first so a
    /// match folder lists in playing order.
    static func matchClipName(innings: Int, over: Int, ball: Int, batter: String?, bowler: String?,
                              id: UUID) -> String {
        "\(innings)-\(over).\(ball)_" + netClipName(batter: batter, bowler: bowler, id: id)
    }

    /// One name segment: no "_" (the separator), spaces as "-", `missing` when untagged.
    static func part(_ name: String?, missing: String = none) -> String {
        guard let name else { return missing }
        let s = sanitize(name).replacingOccurrences(of: "_", with: "-")
            .split(separator: " ").joined(separator: "-")
        return s.isEmpty ? missing : s
    }

    /// First 8 hex digits of the record's UUID.
    static func shortID(_ id: UUID) -> String {
        String(id.uuidString.replacingOccurrences(of: "-", with: "").prefix(8)).lowercased()
    }

    /// Remove characters that break file names on Drive downloads / desktop sync.
    static func sanitize(_ s: String) -> String {
        let bad = CharacterSet(charactersIn: "/\\:*?\"<>|").union(.controlCharacters).union(.newlines)
        let cleaned = s.unicodeScalars.map { bad.contains($0) ? " " : String($0) }.joined()
        return String(cleaned.split(whereSeparator: \.isWhitespace).joined(separator: " ").prefix(60))
    }

    static func dayString(_ date: Date, timeZone: TimeZone = .current) -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.timeZone = timeZone
        f.dateFormat = "yyyy-MM-dd"
        return f.string(from: date)
    }
}
