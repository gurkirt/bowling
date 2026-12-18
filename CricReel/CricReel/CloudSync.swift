//
//  CloudSync.swift
//  CricReel
//
//  Keeps the app's cloud folder in line with the phone (layout in CloudStore.swift):
//    - uploads new nets clips to CricReel/Nets/<date>/ and match ball clips, match.json
//      and scorecard.txt to CricReel/Matches/<date> <A> v <B>/,
//    - renames a clip when its batter / bowler is changed after the fact or a player is
//      renamed; re-uploads match data when it changes,
//    - moves the cloud copy of a deleted clip / match to the trash.
//
//  Runs on the main actor (it reads and writes SwiftData models through the main
//  context); network calls suspend, so the UI stays responsive. Paused while a capture
//  screen is open so uploads never compete with detection.
//

import Foundation
import SwiftData
import CryptoKit
import UIKit

/// Cloud state of one clip, for the review list.
enum ClipCloudStatus: Equatable {
    /// Not connected to cloud storage.
    case off
    /// Waiting to upload, or re-tagged and waiting to be renamed.
    case pending
    case synced
    case failed(String)
}

/// A record with a clip that is copied to the cloud (nets and match deliveries).
protocol CloudClip: PersistentModel {
    /// Unique part of the clip's cloud name ("1a2b3c4d"), to find it again.
    var cloudKey: String { get }
    var clipFilename: String? { get }
    var cloudFileID: String? { get set }
    var cloudFileName: String? { get set }
    var cloudFolderKey: String? { get set }
    var cloudLink: String? { get set }
    var cloudError: String? { get set }
}

extension NetDelivery: CloudClip {
    var cloudKey: String { CloudLayout.shortID(id) }
}
extension Delivery: CloudClip {
    var cloudKey: String { CloudLayout.shortID(id) }
}

@MainActor
final class CloudSync: ObservableObject {
    static let shared = CloudSync()

    let store: CloudStore

    @Published private(set) var isSignedIn = false
    @Published private(set) var accountName: String?
    @Published private(set) var isSyncing = false
    /// Clips in Drive out of all clips, while a sync runs (counts every clip, so an
    /// interrupted sync carries on from where it was instead of looking like it restarted).
    @Published private(set) var progress: (done: Int, total: Int)?
    /// Clips still to upload / rename.
    @Published private(set) var pendingCount = 0
    @Published private(set) var lastError: String?
    @Published private(set) var lastSyncedAt: Date?
    /// View-only link to the whole "CricReel" folder.
    @Published private(set) var rootLink: URL?

    private var container: ModelContainer?
    /// A capture screen is open (only one can be).
    private var isCapturing = false
    private var syncTask: Task<Void, Never>?
    private var runAgain = false
    private var backgroundTask: UIBackgroundTaskIdentifier = .invalid

    private struct CachedFolder: Codable {
        var id: String
        var title: String
        var link: String?
    }
    /// Folder key → cloud folder; saves a lookup per file.
    private var folders: [String: CachedFolder] {
        didSet { Self.save(folders, key: Self.foldersKey) }
    }
    /// Cloud IDs of deleted clips / matches still to remove.
    private var pendingDeletes: [String] {
        didSet { Self.save(pendingDeletes, key: Self.deletesKey) }
    }
    private static let foldersKey = "cloudFolders"
    private static let deletesKey = "cloudPendingDeletes"
    private static let rootLinkKey = "cloudRootLink"
    private static let installedKey = "cloudInstalled"

    private init() {
        store = GoogleDriveStore(clientID: { SettingsStore.shared.effectiveCloudClientID })
        folders = Self.load(key: Self.foldersKey) ?? [:]
        pendingDeletes = Self.load(key: Self.deletesKey) ?? []
        rootLink = UserDefaults.standard.string(forKey: Self.rootLinkKey).flatMap(URL.init(string:))
        // The Drive sign-in lives in the Keychain, which iOS keeps when the app is deleted.
        // A fresh install (UserDefaults wiped) must not come up connected and start
        // syncing on its own: drop the leftover sign-in once.
        if !UserDefaults.standard.bool(forKey: Self.installedKey) {
            if store.isSignedIn { store.signOut() }
            UserDefaults.standard.set(true, forKey: Self.installedKey)
        }
        refreshAccount()
    }

    /// Call once at launch with the app's model container.
    func attach(_ container: ModelContainer) {
        guard self.container == nil else { return }
        self.container = container
        refreshPendingCount()
        requestSync()
    }

    // MARK: - Account

    func signIn() async {
        lastError = nil
        do {
            try await store.signIn()
            folders = [:]
            refreshAccount()
            requestSync(force: true)
        } catch CloudError.cancelled {
        } catch {
            lastError = error.localizedDescription
        }
    }

    func signOut() {
        syncTask?.cancel()
        store.signOut()
        folders = [:]
        rootLink = nil
        UserDefaults.standard.removeObject(forKey: Self.rootLinkKey)
        refreshAccount()
    }

    private func refreshAccount() {
        isSignedIn = store.isSignedIn
        accountName = store.accountName
    }

    // MARK: - Triggers

    /// A capture screen opened: hold uploads until it closes.
    func captureStarted() { isCapturing = true }

    func captureEnded() {
        isCapturing = false
        requestSync()
    }

    /// Sync soon. Without `force`, only when automatic upload is on.
    func requestSync(force: Bool = false) {
        guard store.isSignedIn, force || SettingsStore.shared.cloudAutoSync else {
            refreshPendingCount()
            return
        }
        if syncTask != nil { runAgain = true; return }
        syncTask = Task { [weak self] in
            // Coalesce bursts (a multi-clip re-tag, several captures).
            try? await Task.sleep(for: .seconds(1))
            await self?.runLoop()
        }
    }

    /// Queue a cloud file (or folder) for removal.
    func enqueueDeletion(_ id: String?) {
        guard let id else { return }
        pendingDeletes.append(id)
        requestSync()
    }

    /// A match was deleted on the phone: trash its folder (or, if the folder isn't known
    /// here, the files the match uploaded).
    func matchDeleted(_ match: Match) {
        if let folder = folders[matchFolderKey(match)] {
            enqueueDeletion(folder.id)
            folders[matchFolderKey(match)] = nil
        } else {
            for id in [match.cloudDataFileID, match.cloudScorecardFileID].compactMap({ $0 })
                + (match.cloudClipFileIDs ?? []) {
                enqueueDeletion(id)
            }
        }
    }

    // MARK: - Status

    func status(of d: NetDelivery, lookup: PlayerLookup) -> ClipCloudStatus {
        guard isSignedIn else { return .off }
        if let e = d.cloudError { return .failed(e) }
        guard d.cloudFileID != nil else { return .pending }
        let inPlace = d.cloudFolderKey == d.session.map { sessionFolderKey($0) }
        return inPlace && d.cloudFileName == netClipName(d, name: lookup.fullName) ? .synced : .pending
    }

    /// View link of a nets session's own Drive folder, looked up or created on demand.
    /// Anyone with it can watch that session's clips, not edit them.
    func sessionFolderLink(for session: NetSession) async -> URL? {
        guard isSignedIn, let context = container?.mainContext else { return nil }
        let path = netsPath(session, all: allSessions(context))
        guard let key = path.last?.key else { return nil }
        if let link = folders[key]?.link.flatMap(URL.init(string:)) { return link }
        do {
            try await withFolderRetry { _ = try await self.folderID(for: path) }
        } catch {
            lastError = error.localizedDescription
        }
        return folders[key]?.link.flatMap(URL.init(string:))
    }

    func refreshPendingCount() {
        guard isSignedIn, let context = container?.mainContext else { pendingCount = 0; return }
        pendingCount = clipJobs(context).count
    }

    // MARK: - Sync

    private func runLoop() async {
        beginBackgroundTime()
        repeat {
            runAgain = false
            await syncOnce()
        } while runAgain && !Task.isCancelled && !isCapturing
        syncTask = nil
        endBackgroundTime()
        refreshPendingCount()
    }

    private func syncOnce() async {
        guard let context = container?.mainContext, store.isSignedIn, !isCapturing else { return }
        store.allowsCellular = !SettingsStore.shared.cloudWiFiOnly
        isSyncing = true
        lastError = nil
        defer { isSyncing = false; progress = nil }

        do {
            try await processDeletes()
            try await withFolderRetry { _ = try await self.folderID(for: [CloudLayout.root]) }
            try await syncMatchData(context)

            let jobs = clipJobs(context)
            let total = clipCount(context)
            let already = max(0, total - jobs.count)
            progress = (already, total)
            for (i, job) in jobs.enumerated() {
                if Task.isCancelled || isCapturing { break }
                guard isAlive(job.clip) else { continue }
                do {
                    try await withFolderRetry { try await self.sync(job) }
                    if isAlive(job.clip) { job.clip.cloudError = nil }
                } catch let e as CloudError where e == .waitingForWiFi || e == .notSignedIn {
                    throw e
                } catch is CancellationError {
                    break
                } catch let e as URLError where e.code == .cancelled {
                    break
                } catch {
                    if isAlive(job.clip) { job.clip.cloudError = error.localizedDescription }
                }
                progress = (already + i + 1, total)
                try? context.save()
            }
            removeOrphanMatchClips(context)
            lastSyncedAt = .now
        } catch {
            if !Task.isCancelled { lastError = error.localizedDescription }
        }
        try? context.save()
        refreshAccount()
    }

    private func processDeletes() async throws {
        while let id = pendingDeletes.first {
            do {
                try await store.deleteItem(id: id)
            } catch CloudError.http(let code, _) where (400..<500).contains(code) && code != 429 {
                // Refused for good (e.g. not ours any more): drop it rather than block the queue.
            }
            pendingDeletes.removeFirst()
        }
    }

    /// A folder deleted in the cloud makes requests fail with "not found": forget the
    /// cached folders (they are found again or re-created) and try once more.
    private func withFolderRetry(_ work: () async throws -> Void) async throws {
        do {
            try await work()
        } catch CloudError.notFound {
            folders = [:]
            try await work()
        }
    }

    // MARK: Clips

    private struct ClipJob {
        let clip: any CloudClip
        let path: [CloudFolder]
        var folderKey: String { path.last?.key ?? "" }
        let name: String
        /// Match the clip belongs to, to remember what was uploaded for it.
        let match: Match?
    }

    /// Every clip that exists on the phone or in Drive (nets and match balls).
    private func clipCount(_ context: ModelContext) -> Int {
        let nets = (try? context.fetch(FetchDescriptor<NetDelivery>())) ?? []
        let balls = (try? context.fetch(FetchDescriptor<Delivery>())) ?? []
        return nets.filter { $0.cloudFileID != nil || ClipStore.clipExists($0.clipFilename) }.count
            + balls.filter { $0.clipFilename != nil && ($0.cloudFileID != nil || ClipStore.clipExists($0.clipFilename)) }.count
    }

    /// Clips that need an upload or a rename, oldest first.
    private func clipJobs(_ context: ModelContext) -> [ClipJob] {
        let names = playerNames(context)
        var jobs: [ClipJob] = []

        let sessions = allSessions(context)
        for session in sessions.sorted(by: { $0.date < $1.date }) {
            let path = netsPath(session, all: sessions)
            for d in session.orderedDeliveries {
                jobs.append(ClipJob(clip: d, path: path, name: netClipName(d, name: { names[$0] }), match: nil))
            }
        }

        let matches = (try? context.fetch(FetchDescriptor<Match>(sortBy: [SortDescriptor(\.date)]))) ?? []
        for m in matches {
            let path = matchPath(m)
            for innings in m.innings.sorted(by: { $0.order < $1.order }) {
                for d in innings.orderedDeliveries where d.clipFilename != nil {
                    jobs.append(ClipJob(clip: d, path: path, name: matchClipName(d, innings: innings, names: names),
                                        match: m))
                }
            }
        }
        return jobs.filter { job in
            if job.clip.cloudFileID == nil { return ClipStore.clipExists(job.clip.clipFilename) }
            return job.clip.cloudFileName != job.name || job.clip.cloudFolderKey != job.folderKey
        }
    }

    private func sync(_ job: ClipJob) async throws {
        let clip = job.clip
        if let fileID = clip.cloudFileID {
            do {
                if clip.cloudFolderKey != job.folderKey {
                    try await store.move(id: fileID, toFolder: try await folderID(for: job.path))
                    guard isAlive(clip) else { return }
                    clip.cloudFolderKey = job.folderKey
                }
                if clip.cloudFileName != job.name {
                    try await store.rename(id: fileID, to: job.name)
                    if isAlive(clip) { clip.cloudFileName = job.name }
                }
                return
            } catch CloudError.notFound {
                // Deleted in the cloud: upload it again below.
                guard isAlive(clip) else { return }
                clip.cloudFileID = nil
                clip.cloudFileName = nil
                clip.cloudLink = nil
            }
        }
        // Already in Drive from an earlier sync whose record was lost: adopt it.
        if let existing = try await store.findFile(nameContains: clip.cloudKey, parentID: nil) {
            guard isAlive(clip) else { return }
            if existing.name != job.name { try await store.rename(id: existing.id, to: job.name) }
            try await store.move(id: existing.id, toFolder: try await folderID(for: job.path))
            guard isAlive(clip) else { return }
            clip.cloudFileID = existing.id
            clip.cloudFileName = job.name
            clip.cloudFolderKey = job.folderKey
            clip.cloudLink = existing.webLink?.absoluteString
            if let m = job.match, !(m.cloudClipFileIDs ?? []).contains(existing.id) {
                m.cloudClipFileIDs = (m.cloudClipFileIDs ?? []) + [existing.id]
            }
            return
        }
        guard let f = clip.clipFilename, ClipStore.clipExists(f) else { throw CloudError.missingLocalFile }
        let parent = try await folderID(for: job.path)
        let item = try await store.uploadFile(at: ClipStore.url(forClip: f), name: job.name,
                                              mimeType: "video/mp4", parentID: parent)
        // Deleted on the phone while uploading: don't leave an orphan behind.
        guard isAlive(clip) else { try? await store.deleteItem(id: item.id); return }
        clip.cloudFileID = item.id
        clip.cloudFileName = job.name
        clip.cloudFolderKey = job.folderKey
        clip.cloudLink = item.webLink?.absoluteString
        if let m = job.match {
            m.cloudClipFileIDs = (m.cloudClipFileIDs ?? []) + [item.id]
        }
    }

    /// Clips uploaded for a ball that has since been undone or replaced.
    private func removeOrphanMatchClips(_ context: ModelContext) {
        let matches = (try? context.fetch(FetchDescriptor<Match>())) ?? []
        for m in matches {
            guard let uploaded = m.cloudClipFileIDs, !uploaded.isEmpty else { continue }
            let live = Set(m.innings.flatMap(\.deliveries).compactMap(\.cloudFileID))
            let gone = uploaded.filter { !live.contains($0) }
            guard !gone.isEmpty else { continue }
            gone.forEach { enqueueDeletion($0) }
            m.cloudClipFileIDs = uploaded.filter { live.contains($0) }
        }
    }

    // MARK: Match data

    /// match.json and scorecard.txt for every started match, uploaded when they change.
    private func syncMatchData(_ context: ModelContext) async throws {
        let players = (try? context.fetch(FetchDescriptor<Player>())) ?? []
        let lookup = PlayerLookup(players)
        let names = playerNames(context)
        let matches = (try? context.fetch(FetchDescriptor<Match>())) ?? []
        for m in matches where m.status != .setup && !m.innings.isEmpty {
            if Task.isCancelled || isCapturing { return }
            let json = MatchDataExport.json(for: m, names: names, clipName: { d, innings in
                d.clipFilename == nil ? nil : self.matchClipName(d, innings: innings, names: names)
            })
            let text = Data(ScorecardShare.text(for: m, lookup: lookup).utf8)
            try await withFolderRetry {
                try await self.put(json, name: CloudLayout.matchDataName, mime: "application/json", in: m,
                                   fileID: \.cloudDataFileID, hash: \.cloudDataHash)
                try await self.put(text, name: CloudLayout.scorecardName, mime: "text/plain", in: m,
                                   fileID: \.cloudScorecardFileID, hash: \.cloudScorecardHash)
            }
            try? context.save()
        }
    }

    private func put(_ data: Data, name: String, mime: String, in m: Match,
                     fileID: ReferenceWritableKeyPath<Match, String?>,
                     hash: ReferenceWritableKeyPath<Match, String?>) async throws {
        let digest = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        guard m[keyPath: hash] != digest else { return }
        if let id = m[keyPath: fileID] {
            do {
                try await store.updateData(id: id, data: data, mimeType: mime)
                if isAlive(m) { m[keyPath: hash] = digest }
                return
            } catch CloudError.notFound {
                // Deleted in the cloud: upload a new one.
            }
        }
        let parent = try await folderID(for: matchPath(m))
        // Already there from a sync whose record was lost: update it instead of adding another.
        if let existing = try await store.findFile(nameContains: name, parentID: parent), existing.name == name {
            try await store.updateData(id: existing.id, data: data, mimeType: mime)
            guard isAlive(m) else { return }
            m[keyPath: fileID] = existing.id
            m[keyPath: hash] = digest
            return
        }
        let item = try await store.uploadData(data, name: name, mimeType: mime, parentID: parent)
        guard isAlive(m) else { try? await store.deleteItem(id: item.id); return }
        m[keyPath: fileID] = item.id
        m[keyPath: hash] = digest
    }

    // MARK: - Folders

    /// ID of the last folder on the path, creating any that are missing. The root is shared
    /// view-only with anyone who has the link when it is first found or created.
    private func folderID(for path: [CloudFolder]) async throws -> String {
        var parent: String?
        for folder in path {
            if let cached = folders[folder.key] {
                if cached.title != folder.title {
                    try await store.rename(id: cached.id, to: folder.title)
                    folders[folder.key]?.title = folder.title
                }
                parent = cached.id
                continue
            }
            let item = try await store.findOrCreateFolder(key: folder.key, title: folder.title, parentID: parent)
            var link = item.webLink
            if folder == CloudLayout.root {
                link = try await store.shareViewOnlyWithAnyone(id: item.id) ?? link
                rootLink = link
                UserDefaults.standard.set(link?.absoluteString, forKey: Self.rootLinkKey)
            }
            folders[folder.key] = CachedFolder(id: item.id, title: folder.title, link: link?.absoluteString)
            parent = item.id
        }
        guard let parent else { throw CloudError.invalidResponse }
        return parent
    }

    // MARK: - Names

    private func netClipName(_ d: NetDelivery, name: (UUID) -> String?) -> String {
        CloudLayout.netClipName(batter: d.batterID.flatMap(name), bowler: d.bowlerID.flatMap(name), id: d.id)
    }

    private func matchClipName(_ d: Delivery, innings: Innings, names: [UUID: String]) -> String {
        CloudLayout.matchClipName(innings: innings.order, over: d.overNumber, ball: d.ballInOver,
                                  batter: names[d.strikerID], bowler: names[d.bowlerID], id: d.id)
    }

    private func allSessions(_ context: ModelContext) -> [NetSession] {
        (try? context.fetch(FetchDescriptor<NetSession>())) ?? []
    }

    private func netsPath(_ s: NetSession, all: [NetSession]) -> [CloudFolder] {
        let number = NetSessionNaming.sameDayNumber(of: s.date, among: all.map(\.date))
        return CloudLayout.netsPath(sessionID: s.id, date: s.date,
                                    sessionTitle: CloudLayout.sessionFolderTitle(name: s.name, venue: s.venue,
                                                                                 number: number))
    }

    private func sessionFolderKey(_ s: NetSession) -> String { "nets-session-\(s.id.uuidString)" }

    private func matchPath(_ m: Match) -> [CloudFolder] {
        CloudLayout.matchPath(id: m.id, date: m.date, teamA: m.teamAName, teamB: m.teamBName)
    }

    private func matchFolderKey(_ m: Match) -> String { matchPath(m).last?.key ?? "" }

    // MARK: - Helpers

    private func playerNames(_ context: ModelContext) -> [UUID: String] {
        let players = (try? context.fetch(FetchDescriptor<Player>())) ?? []
        return Dictionary(players.map { ($0.id, $0.name) }, uniquingKeysWith: { a, _ in a })
    }

    /// False once the record was deleted (possibly while a request was in flight).
    private func isAlive(_ model: any PersistentModel) -> Bool {
        !model.isDeleted && model.modelContext != nil
    }

    private func beginBackgroundTime() {
        guard backgroundTask == .invalid else { return }
        backgroundTask = UIApplication.shared.beginBackgroundTask(withName: "CloudSync") { [weak self] in
            MainActor.assumeIsolated {
                self?.syncTask?.cancel()
                self?.endBackgroundTime()
            }
        }
    }

    private func endBackgroundTime() {
        guard backgroundTask != .invalid else { return }
        UIApplication.shared.endBackgroundTask(backgroundTask)
        backgroundTask = .invalid
    }

    private static func load<T: Decodable>(key: String) -> T? {
        UserDefaults.standard.data(forKey: key).flatMap { try? JSONDecoder().decode(T.self, from: $0) }
    }

    private static func save<T: Encodable>(_ value: T, key: String) {
        UserDefaults.standard.set(try? JSONEncoder().encode(value), forKey: key)
    }
}

// MARK: - match.json

/// Machine-readable copy of a match: setup, lineups and every ball with its clip's name in
/// the match folder. Keys sorted so unchanged matches hash the same and aren't re-uploaded.
enum MatchDataExport {
    struct Ball: Codable {
        var over: String
        var striker: String
        var nonStriker: String
        var bowler: String
        var runsOffBat: Int
        var extra: String?
        var extraRuns: Int
        var wicket: String?
        var dismissed: String?
        var commentary: String
        var clip: String?
    }
    struct InningsData: Codable {
        var order: Int
        var battingTeam: String
        var runs: Int
        var wickets: Int
        var balls: [Ball]
    }
    struct MatchData: Codable {
        var app = "CricReel"
        var format = 1
        var id: String
        var date: Date
        var venue: String
        var status: String
        var teamA: String
        var teamB: String
        var teamAPlayers: [String]
        var teamBPlayers: [String]
        var oversPerInnings: Int
        var ballsPerOver: Int
        var toss: String
        var result: String?
        var innings: [InningsData]
    }

    @MainActor
    static func json(for m: Match, names: [UUID: String],
                     clipName: (Delivery, Innings) -> String?) -> Data {
        func name(_ id: UUID?) -> String { id.flatMap { names[$0] } ?? CloudLayout.none }
        let innings = m.innings.sorted { $0.order < $1.order }.map { inn -> InningsData in
            let state = MatchScoring.state(for: inn, in: m)
            return InningsData(
                order: inn.order,
                battingTeam: m.teamName(isTeamA: inn.battingTeamIsA),
                runs: state.totalRuns,
                wickets: state.wickets,
                balls: inn.orderedDeliveries.map { d in
                    Ball(over: "\(d.overNumber).\(d.ballInOver)",
                         striker: name(d.strikerID), nonStriker: name(d.nonStrikerID), bowler: name(d.bowlerID),
                         runsOffBat: d.runsOffBat,
                         extra: d.extraType == .none ? nil : d.extraType.rawValue,
                         extraRuns: d.extraRuns,
                         wicket: d.isWicket ? d.dismissalType?.rawValue ?? "out" : nil,
                         dismissed: d.isWicket ? name(d.dismissedPlayerID) : nil,
                         commentary: d.commentary,
                         clip: clipName(d, inn))
                })
        }
        let tossWinner = m.teamName(isTeamA: m.tossWinnerIsA)
        let data = MatchData(
            id: m.id.uuidString, date: m.date, venue: m.venue, status: m.status.rawValue,
            teamA: m.teamAName, teamB: m.teamBName,
            teamAPlayers: m.teamALineupIDs.map { name($0) }, teamBPlayers: m.teamBLineupIDs.map { name($0) },
            oversPerInnings: m.oversPerInnings, ballsPerOver: m.ballsPerOver,
            toss: "\(tossWinner) won the toss and chose to \(m.tossDecision.rawValue)",
            result: MatchScoring.result(for: m),
            innings: innings)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        return (try? encoder.encode(data)) ?? Data()
    }
}
