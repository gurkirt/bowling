//
//  Support.swift
//  CricReel
//
//  Small shared helpers: file locations for clips/reels and player-name lookup.
//

import Foundation
import SwiftData
import Photos

extension Notification.Name {
    /// Posted by `VideoWriter` when a triggered clip finishes writing. Object is the file URL.
    static let newClipSaved = Notification.Name("CricReelNewClipSaved")
    /// A near-miss clip was saved for review (object: its URL).
    static let nearMissClipSaved = Notification.Name("CricReelNearMissClipSaved")
}

enum ClipStore {
    static var documentsDirectory: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    }

    /// Full URL for a clip filename stored in the Documents directory.
    static func url(forClip filename: String) -> URL {
        documentsDirectory.appendingPathComponent(filename)
    }

    static func clipExists(_ filename: String?) -> Bool {
        guard let filename else { return false }
        return FileManager.default.fileExists(atPath: url(forClip: filename).path)
    }

    /// Directory where stitched highlight reels are written.
    static var highlightsDirectory: URL {
        let dir = documentsDirectory.appendingPathComponent("Highlights", isDirectory: true)
        if !FileManager.default.fileExists(atPath: dir.path) {
            try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        return dir
    }
}

/// Resolves player names from IDs. Build once per view from a `@Query` of players.
struct PlayerLookup {
    private let namesByID: [UUID: String]
    private let reelByID: [UUID: String]

    init(_ players: [Player]) {
        namesByID = Dictionary(players.map { ($0.id, $0.name) }, uniquingKeysWith: { a, _ in a })
        reelByID = Dictionary(players.map { ($0.id, $0.effectiveReelName) }, uniquingKeysWith: { a, _ in a })
    }

    func name(_ id: UUID?) -> String {
        guard let id else { return "—" }
        return namesByID[id] ?? "Unknown"
    }

    /// Full name, or nil for an unknown / deleted player.
    func fullName(_ id: UUID) -> String? { namesByID[id] }

    /// Short display name for scoreboard / reels.
    func reel(_ id: UUID?) -> String {
        guard let id else { return "—" }
        return reelByID[id] ?? namesByID[id] ?? "?"
    }
}

/// Saves video files to the Photos library (add-only permission).
enum PhotoSaver {
    static func save(_ urls: [URL]) async -> (saved: Int, failed: Int) {
        var saved = 0, failed = 0
        for url in urls {
            do {
                try await PHPhotoLibrary.shared().performChanges {
                    PHAssetChangeRequest.creationRequestForAssetFromVideo(atFileURL: url)
                }
                saved += 1
            } catch {
                failed += 1
            }
        }
        return (saved, failed)
    }
}

// MARK: - Faster setup helpers

/// Default reel names, filled in as you type (still editable).
enum ReelNames {
    /// First name, up to 8 characters: "Jackson Kallickal" → "Jackson".
    static func player(from name: String) -> String {
        let first = name.split(separator: " ").first.map(String.init) ?? name
        return String(first.prefix(8))
    }

    /// Initials of each word, up to 6: "Zurich Mavericks Adliswil" → "ZMA". A single word
    /// gives its first three letters: "Gladiators" → "GLA".
    static func team(from name: String) -> String {
        let words = name.split(whereSeparator: { $0 == " " || $0 == "-" })
        guard words.count > 1 else { return String(name.prefix(3)).uppercased() }
        return String(words.compactMap(\.first).prefix(6)).uppercased()
    }
}

/// Turns a pasted squad list (WhatsApp message, spreadsheet column, …) into names.
///
/// Handles one name per line or comma separated, list numbering ("1.", "2)", "3 -"),
/// bullets, role markers ("(c)", "(wk)", "*"), and two teams side by side separated by
/// ";" with an optional header line "Team Name (ABC); Other Team (XYZ)".
enum SquadParser {
    struct Result {
        var teamName: String?
        var teamReel: String?
        var names: [String] = []
    }

    /// 2 when most lines hold two ";"-separated entries (two teams side by side), else 1.
    static func columnCount(in text: String) -> Int {
        let lines = text.split(separator: "\n").map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
        guard lines.count >= 2 else { return 1 }
        let twoCol = lines.filter { $0.split(separator: ";", omittingEmptySubsequences: false).count == 2 }
        return twoCol.count * 2 >= lines.count ? 2 : 1
    }

    /// Parse the whole text, or one column (0 = left, 1 = right) of a two-team paste.
    static func parse(_ text: String, column: Int? = nil) -> Result {
        var result = Result()
        var seen = Set<String>()
        for rawLine in text.components(separatedBy: .newlines) {
            var line = rawLine
            if let column {
                let parts = rawLine.components(separatedBy: ";")
                guard column < parts.count else { continue }
                line = parts[column]
            }
            // Header "Kerala Warriors (KW)": the team, not a player.
            if let header = teamHeader(line) {
                if result.teamName == nil { (result.teamName, result.teamReel) = header }
                continue
            }
            let entries = column == nil
                ? line.components(separatedBy: CharacterSet(charactersIn: ",;"))
                : line.components(separatedBy: ",")
            for entry in entries {
                let name = clean(entry)
                if !name.isEmpty, seen.insert(name.lowercased()).inserted { result.names.append(name) }
            }
        }
        return result
    }

    private static func teamHeader(_ line: String) -> (String, String)? {
        let s = line.trimmingCharacters(in: .whitespaces)
        guard let m = s.range(of: #"\(([A-Z]{2,6})\)\.?$"#, options: .regularExpression) else { return nil }
        let reel = String(s[m]).trimmingCharacters(in: CharacterSet(charactersIn: "()."))
        // "MS Dhoni (WK)" is a player with a role marker, not a team.
        guard !["WK", "VC", "CAPT"].contains(reel) else { return nil }
        let name = s[..<m.lowerBound].trimmingCharacters(in: .whitespaces)
        return name.isEmpty ? nil : (name, reel)
    }

    private static func clean(_ raw: String) -> String {
        var s = raw.trimmingCharacters(in: .whitespaces)
        // Leading numbering / bullets.
        s = s.replacingOccurrences(of: #"^\s*(\d+\s*[.)\-:]?|[-•*·]+)\s*"#, with: "", options: .regularExpression)
        // Role markers.
        s = s.replacingOccurrences(of: #"\((c|vc|wk|c\s*&\s*wk|capt|captain)\)"#, with: "",
                                   options: [.regularExpression, .caseInsensitive])
        s = s.replacingOccurrences(of: "*", with: "").replacingOccurrences(of: "†", with: "")
        // Collapse internal whitespace.
        return s.split(whereSeparator: \.isWhitespace).joined(separator: " ")
    }
}

extension Player {
    /// Reuse a pool player with the same name (case-insensitive), or create one with a
    /// default reel name.
    static func findOrCreate(named name: String, in pool: [Player], context: ModelContext) -> Player {
        if let existing = pool.first(where: { $0.name.caseInsensitiveCompare(name) == .orderedSame }) {
            return existing
        }
        let player = Player(name: name, reelName: ReelNames.player(from: name))
        context.insert(player)
        return player
    }
}
