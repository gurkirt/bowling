//
//  CloudSync.swift
//  CricReel
//
//  Keeps the cloud copy of nets clips in line with the phone:
//    - uploads new clips into the batter's folder (with a link in the bowler's folder),
//    - when a clip is re-tagged after the fact, or a player is renamed, moves / renames
//      the file and its link,
//    - when a clip is deleted on the phone, moves the cloud copy to the trash.
//
//  Runs on the main actor (it reads and writes SwiftData models through the main
//  context); the network calls themselves suspend, so the UI stays responsive. Paused
//  while a capture screen is open so uploads never compete with detection.
//

import Foundation
import SwiftData
import UIKit

/// Cloud state of one clip, for the review list.
enum ClipCloudStatus: Equatable {
    /// Not signed in to cloud storage.
    case off
    /// Waiting to upload, or re-tagged and waiting to be moved / renamed.
    case pending
    case synced
    case failed(String)
}

@MainActor
final class CloudSync: ObservableObject {
    static let shared = CloudSync()

    let store: CloudStore

    @Published private(set) var isSignedIn = false
    @Published private(set) var accountName: String?
    @Published private(set) var isSyncing = false
    @Published private(set) var progress: (done: Int, total: Int)?
    /// Clips still to upload / move / rename.
    @Published private(set) var pendingCount = 0
    @Published private(set) var lastError: String?
    @Published private(set) var lastSyncedAt: Date?
    /// View-only link to the whole "CricReel Nets" folder.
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
    /// Folder key → cloud folder; saves a lookup per clip.
    private var folders: [String: CachedFolder] {
        didSet { Self.save(folders, key: Self.foldersKey) }
    }
    /// Cloud IDs of deleted clips / links still to remove.
    private var pendingDeletes: [String] {
        didSet { Self.save(pendingDeletes, key: Self.deletesKey) }
    }
    private static let foldersKey = "cloudFolderCache"
    private static let deletesKey = "cloudPendingDeletes"
    private static let rootLinkKey = "cloudRootLink"

    private init() {
        store = GoogleDriveStore(clientID: { SettingsStore.shared.cloudClientID })
        folders = Self.load(key: Self.foldersKey) ?? [:]
        pendingDeletes = Self.load(key: Self.deletesKey) ?? []
        rootLink = UserDefaults.standard.string(forKey: Self.rootLinkKey).flatMap(URL.init(string:))
        refreshAccount()
    }

    /// Call once at launch with the app's model container.
    func attach(_ container: ModelContainer) {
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

    /// Sync soon. Without `force`, only when automatic sync is on.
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

    /// Queue the cloud copy of a deleted clip for removal.
    func enqueueDeletion(fileID: String?, shortcutID: String?) {
        let ids = [shortcutID, fileID].compactMap { $0 }
        guard !ids.isEmpty else { return }
        pendingDeletes.append(contentsOf: ids)
        requestSync()
    }

    // MARK: - Status

    func status(of d: NetDelivery, lookup: PlayerLookup) -> ClipCloudStatus {
        guard isSignedIn else { return .off }
        if let e = d.cloudError { return .failed(e) }
        return CloudPlan.make(state: d.cloudState, target: target(for: d, name: lookup.fullName)).isEmpty
            ? .synced : .pending
    }

    /// View link of a player's folder, once it exists in the cloud.
    func folderLink(forPlayer id: UUID?) -> URL? {
        folders[CloudLayout.playerKey(id)]?.link.flatMap(URL.init(string:))
    }

    func refreshPendingCount() {
        guard isSignedIn, let context = container?.mainContext else { pendingCount = 0; return }
        let names = playerNames(context)
        pendingCount = ((try? context.fetch(FetchDescriptor<NetDelivery>())) ?? [])
            .filter { needsWork($0, names: names) }.count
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
        guard let context = container?.mainContext, store.isSignedIn else { return }
        guard !isCapturing else { return }
        store.allowsCellular = !SettingsStore.shared.cloudWiFiOnly
        isSyncing = true
        lastError = nil
        defer { isSyncing = false; progress = nil }

        do {
            try await processDeletes()
            _ = try await rootFolder()

            let names = playerNames(context)
            let deliveries = (try? context.fetch(FetchDescriptor<NetDelivery>(
                sortBy: [SortDescriptor(\.timestamp)]))) ?? []
            let work = deliveries.filter { needsWork($0, names: names) }
            progress = (0, work.count)

            for (i, d) in work.enumerated() {
                if Task.isCancelled || isCapturing { break }
                guard isAlive(d) else { continue }
                do {
                    try await syncWithRetry(d, names: names)
                    if isAlive(d) { d.cloudError = nil }
                } catch let e as CloudError where e == .waitingForWiFi || e == .notSignedIn {
                    throw e
                } catch is CancellationError {
                    break
                } catch let e as URLError where e.code == .cancelled {
                    break
                } catch {
                    if isAlive(d) { d.cloudError = error.localizedDescription }
                }
                progress = (i + 1, work.count)
                try? context.save()
            }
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

    /// A move / rename / link can fail because a folder was deleted in the cloud: forget
    /// the cached folders (the root too: it is found again or re-created) and try once
    /// more. Still missing means the file itself went, so upload it again.
    private func syncWithRetry(_ d: NetDelivery, names: [UUID: String]) async throws {
        do {
            try await sync(d, names: names)
        } catch CloudError.notFound {
            folders = [:]
            do {
                try await sync(d, names: names)
            } catch CloudError.notFound {
                guard isAlive(d) else { return }
                enqueueDeletion(fileID: d.cloudFileID, shortcutID: d.cloudShortcutID)
                d.cloudFileID = nil
                d.cloudFolderID = nil
                d.cloudShortcutID = nil
                d.cloudLink = nil
                try await sync(d, names: names)
            }
        }
    }

    /// Apply the plan for one clip.
    private func sync(_ d: NetDelivery, names: [UUID: String]) async throws {
        let t = target(for: d, name: { names[$0] })
        let plan = CloudPlan.make(state: d.cloudState, target: t)
        guard !plan.isEmpty else { return }
        let properties = appProperties(d)
        let root = try await rootFolder()

        let batting = try await playerFolder(key: t.batterKey, title: t.batterTitle, batting: true, root: root)
        guard isAlive(d) else { return }

        if plan.upload {
            guard let f = d.clipFilename, ClipStore.clipExists(f) else {
                throw CloudError.missingLocalFile
            }
            let item = try await store.uploadFile(at: ClipStore.url(forClip: f), name: t.fileName,
                                                  parentID: batting.id, properties: properties)
            // Deleted on the phone while uploading: don't leave an orphan behind.
            guard isAlive(d) else { try? await store.deleteItem(id: item.id); return }
            d.cloudFileID = item.id
            d.cloudLink = item.webLink?.absoluteString
        } else if plan.moveFile || plan.renameFile, let fileID = d.cloudFileID {
            try await store.updateItem(id: fileID,
                                       newName: plan.renameFile ? t.fileName : nil,
                                       moveFrom: plan.moveFile ? d.cloudFolderID : nil,
                                       to: plan.moveFile ? batting.id : nil,
                                       properties: properties)
            guard isAlive(d) else { return }
        }
        d.cloudFolderID = batting.id
        d.cloudBatterKey = t.batterKey
        d.cloudFileName = t.fileName

        if let old = plan.removeShortcutID {
            try await store.deleteItem(id: old)
            guard isAlive(d) else { return }
            d.cloudShortcutID = nil
        }
        if plan.addShortcut, let fileID = d.cloudFileID, let key = t.bowlerKey, let title = t.bowlerTitle {
            let bowling = try await playerFolder(key: key, title: title, batting: false, root: root)
            let link = try await store.createLink(name: t.fileName, targetID: fileID, parentID: bowling.id)
            guard isAlive(d) else { try? await store.deleteItem(id: link.id); return }
            d.cloudShortcutID = link.id
        } else if plan.renameShortcut, let link = d.cloudShortcutID {
            try await store.updateItem(id: link, newName: t.fileName, moveFrom: nil, to: nil, properties: nil)
            guard isAlive(d) else { return }
        }
        d.cloudBowlerKey = t.bowlerKey
    }

    // MARK: - Folders

    private func rootFolder() async throws -> CloudItem {
        if let cached = folders[CloudLayout.rootKey] {
            return CloudItem(id: cached.id, name: cached.title, webLink: cached.link.flatMap(URL.init(string:)))
        }
        let root = try await store.findOrCreateFolder(key: CloudLayout.rootKey, title: CloudLayout.rootTitle,
                                                      parentID: nil)
        // Everything inside inherits this: anyone with a link can view, only the owner edits.
        let link = try await store.shareViewOnlyWithAnyone(id: root.id) ?? root.webLink
        folders[CloudLayout.rootKey] = CachedFolder(id: root.id, title: root.name, link: link?.absoluteString)
        rootLink = link
        UserDefaults.standard.set(link?.absoluteString, forKey: Self.rootLinkKey)
        return CloudItem(id: root.id, name: root.name, webLink: link)
    }

    /// `<Player>/Batting` or `<Player>/Bowling`, renaming the player folder if the player
    /// was renamed.
    private func playerFolder(key: String, title: String, batting: Bool, root: CloudItem) async throws -> CloudItem {
        let player = try await folder(key: key, title: title, parentID: root.id)
        return try await folder(key: batting ? CloudLayout.battingKey(key) : CloudLayout.bowlingKey(key),
                                title: batting ? CloudLayout.battingTitle : CloudLayout.bowlingTitle,
                                parentID: player.id)
    }

    private func folder(key: String, title: String, parentID: String) async throws -> CloudItem {
        if let cached = folders[key] {
            if cached.title != title {
                try await store.updateItem(id: cached.id, newName: title, moveFrom: nil, to: nil, properties: nil)
                folders[key]?.title = title
            }
            return CloudItem(id: cached.id, name: title, webLink: cached.link.flatMap(URL.init(string:)))
        }
        let item = try await store.findOrCreateFolder(key: key, title: title, parentID: parentID)
        folders[key] = CachedFolder(id: item.id, title: title, link: item.webLink?.absoluteString)
        return item
    }

    // MARK: - Helpers

    private func target(for d: NetDelivery, name: (UUID) -> String?) -> CloudClipTarget {
        CloudLayout.target(date: d.timestamp, sequence: d.sequence,
                           batterID: d.batterID, bowlerID: d.bowlerID, name: name)
    }

    private func needsWork(_ d: NetDelivery, names: [UUID: String]) -> Bool {
        // Nothing to upload if the clip never made it to disk.
        guard d.cloudFileID != nil || ClipStore.clipExists(d.clipFilename) else { return false }
        return !CloudPlan.make(state: d.cloudState, target: target(for: d, name: { names[$0] })).isEmpty
    }

    private func playerNames(_ context: ModelContext) -> [UUID: String] {
        let players = (try? context.fetch(FetchDescriptor<Player>())) ?? []
        return Dictionary(players.map { ($0.id, $0.name) }, uniquingKeysWith: { a, _ in a })
    }

    /// Tags stored on the cloud file, so the cloud copy can be matched back to the app.
    private func appProperties(_ d: NetDelivery) -> [String: String] {
        ["cricreelDelivery": d.id.uuidString,
         "cricreelSession": d.session?.id.uuidString ?? "",
         "cricreelBatter": d.batterID?.uuidString ?? "",
         "cricreelBowler": d.bowlerID?.uuidString ?? ""]
    }

    /// False once the delivery was deleted (possibly while a request was in flight).
    private func isAlive(_ d: NetDelivery) -> Bool {
        !d.isDeleted && d.modelContext != nil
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
