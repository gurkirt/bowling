//
//  GoogleDriveStore.swift
//  CricReel
//
//  `CloudStore` on Google Drive, without the Google SDK: OAuth 2.0 with PKCE in the system
//  sign-in sheet (`ASWebAuthenticationSession`) and the Drive v3 REST API.
//
//  Scope is `drive.file`: the app sees only the folders and files it created itself (the
//  "CricReel" folder), never the rest of the user's Drive. The refresh token lives in the
//  Keychain.
//
//  People using the app just tap "Connect Google Drive". The app's OAuth client ID is built
//  in once by the developer (Info.plist key `CricReelGoogleClientID`; steps in
//  CricReel/README.md → Google Drive).
//

import Foundation
import AuthenticationServices
import CryptoKit
import Security
import UIKit

final class GoogleDriveStore: NSObject, CloudStore {
    let providerName = "Google Drive"

    /// OAuth client ID of type iOS. Read on every sign-in / refresh.
    var clientID: () -> String
    var allowsCellular = true

    private static let scopes = "https://www.googleapis.com/auth/drive.file"
    private static let api = URL(string: "https://www.googleapis.com/drive/v3")!
    private static let uploadAPI = URL(string: "https://www.googleapis.com/upload/drive/v3/files")!
    private static let folderMime = "application/vnd.google-apps.folder"
    private static let keyProperty = "cricreelKey"

    private let keychain = Keychain(service: "com.cricreel.cloud.google")
    private let accountDefaultsKey = "cloudGoogleAccount"
    private var accessToken: String?
    private var accessTokenExpiry = Date.distantPast
    /// Keeps the sign-in sheet alive while it is on screen.
    private var authSession: ASWebAuthenticationSession?

    init(clientID: @escaping () -> String) {
        self.clientID = clientID
    }

    var isConfigured: Bool { Self.redirectScheme(for: clientID()) != nil }
    var isSignedIn: Bool { keychain.get("refreshToken") != nil }
    var accountName: String? { UserDefaults.standard.string(forKey: accountDefaultsKey) }

    // MARK: - Sign in

    @MainActor
    func signIn() async throws {
        let id = clientID().trimmingCharacters(in: .whitespacesAndNewlines)
        guard let scheme = Self.redirectScheme(for: id) else { throw CloudError.notConfigured }
        let redirect = "\(scheme):/oauth2redirect"
        let verifier = Self.randomURLSafe(bytes: 48)
        let challenge = Data(SHA256.hash(data: Data(verifier.utf8))).base64URLEncoded
        let state = Self.randomURLSafe(bytes: 16)

        var auth = URLComponents(string: "https://accounts.google.com/o/oauth2/v2/auth")!
        auth.queryItems = [
            .init(name: "client_id", value: id),
            .init(name: "redirect_uri", value: redirect),
            .init(name: "response_type", value: "code"),
            .init(name: "scope", value: Self.scopes),
            .init(name: "code_challenge", value: challenge),
            .init(name: "code_challenge_method", value: "S256"),
            .init(name: "state", value: state),
            .init(name: "prompt", value: "consent"),
        ]

        let callback: URL = try await withCheckedThrowingContinuation { cont in
            let session = ASWebAuthenticationSession(url: auth.url!, callbackURLScheme: scheme) { url, error in
                if let url { cont.resume(returning: url); return }
                if let e = error as? ASWebAuthenticationSessionError, e.code == .canceledLogin {
                    cont.resume(throwing: CloudError.cancelled)
                } else {
                    cont.resume(throwing: CloudError.auth(error?.localizedDescription ?? "no response"))
                }
            }
            session.presentationContextProvider = self
            session.prefersEphemeralWebBrowserSession = false
            authSession = session
            if !session.start() { cont.resume(throwing: CloudError.auth("could not open the sign-in sheet")) }
        }
        authSession = nil

        let items = URLComponents(url: callback, resolvingAgainstBaseURL: false)?.queryItems ?? []
        if let err = items.first(where: { $0.name == "error" })?.value { throw CloudError.auth(err) }
        guard items.first(where: { $0.name == "state" })?.value == state,
              let code = items.first(where: { $0.name == "code" })?.value
        else { throw CloudError.auth("invalid response") }

        let token = try await tokenRequest([
            "code": code, "client_id": id, "redirect_uri": redirect,
            "grant_type": "authorization_code", "code_verifier": verifier,
        ])
        guard let refresh = token.refresh_token else { throw CloudError.auth("no refresh token returned") }
        keychain.set(refresh, for: "refreshToken")
        store(token)

        // Show who is signed in.
        if let about: About = try? await json("GET", Self.api.appending(path: "about")
                                                .appending(queryItems: [.init(name: "fields", value: "user(emailAddress,displayName)")])) {
            UserDefaults.standard.set(about.user.emailAddress ?? about.user.displayName, forKey: accountDefaultsKey)
        }
    }

    func signOut() {
        if let token = keychain.get("refreshToken") {
            // Revoke in the background; local sign-out happens either way.
            var req = URLRequest(url: URL(string: "https://oauth2.googleapis.com/revoke")!)
            req.httpMethod = "POST"
            req.setValue("application/x-www-form-urlencoded", forHTTPHeaderField: "Content-Type")
            req.httpBody = Self.form(["token": token])
            URLSession.shared.dataTask(with: req).resume()
        }
        keychain.delete("refreshToken")
        accessToken = nil
        accessTokenExpiry = .distantPast
        UserDefaults.standard.removeObject(forKey: accountDefaultsKey)
    }

    /// "1234-abc.apps.googleusercontent.com" → "com.googleusercontent.apps.1234-abc".
    static func redirectScheme(for clientID: String) -> String? {
        let suffix = ".apps.googleusercontent.com"
        let id = clientID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard id.hasSuffix(suffix), id.count > suffix.count else { return nil }
        return "com.googleusercontent.apps." + id.dropLast(suffix.count)
    }

    // MARK: - Tokens

    private struct TokenResponse: Decodable {
        let access_token: String
        let expires_in: Double
        let refresh_token: String?
    }

    private struct About: Decodable {
        struct User: Decodable { let emailAddress: String?; let displayName: String? }
        let user: User
    }

    private func store(_ token: TokenResponse) {
        accessToken = token.access_token
        accessTokenExpiry = Date().addingTimeInterval(token.expires_in - 60)
    }

    private func validAccessToken(forceRefresh: Bool = false) async throws -> String {
        if !forceRefresh, let accessToken, Date() < accessTokenExpiry { return accessToken }
        guard let refresh = keychain.get("refreshToken") else { throw CloudError.notSignedIn }
        do {
            let token = try await tokenRequest([
                "client_id": clientID().trimmingCharacters(in: .whitespacesAndNewlines),
                "refresh_token": refresh, "grant_type": "refresh_token",
            ])
            store(token)
            return token.access_token
        } catch CloudError.http(400, let body) where body.contains("invalid_grant") {
            // Revoked or expired: the user has to sign in again.
            signOut()
            throw CloudError.notSignedIn
        }
    }

    private func tokenRequest(_ params: [String: String]) async throws -> TokenResponse {
        var req = URLRequest(url: URL(string: "https://oauth2.googleapis.com/token")!)
        req.httpMethod = "POST"
        req.setValue("application/x-www-form-urlencoded", forHTTPHeaderField: "Content-Type")
        req.httpBody = Self.form(params)
        let (data, response) = try await URLSession.shared.data(for: req)
        try Self.check(response, data)
        return try JSONDecoder().decode(TokenResponse.self, from: data)
    }

    // MARK: - Drive

    private struct File: Decodable {
        let id: String
        let name: String
        let webViewLink: String?
        var item: CloudItem { CloudItem(id: id, name: name, webLink: webViewLink.flatMap(URL.init(string:))) }
    }
    private struct FileList: Decodable { let files: [File] }
    private static let fileFields = "id,name,webViewLink"

    func findOrCreateFolder(key: String, title: String, parentID: String?) async throws -> CloudItem {
        let q = "appProperties has { key='\(Self.keyProperty)' and value='\(key)' } "
            + "and mimeType='\(Self.folderMime)' and trashed=false"
        let list: FileList = try await json("GET", Self.api.appending(path: "files").appending(queryItems: [
            .init(name: "q", value: q),
            .init(name: "fields", value: "files(\(Self.fileFields))"),
            .init(name: "spaces", value: "drive"),
        ]))
        if let existing = list.files.first {
            if existing.name != title {
                try await rename(id: existing.id, to: title)
            }
            return CloudItem(id: existing.id, name: title, webLink: existing.item.webLink)
        }
        var body: [String: Any] = ["name": title, "mimeType": Self.folderMime,
                                   "appProperties": [Self.keyProperty: key]]
        if let parentID { body["parents"] = [parentID] }
        let created: File = try await json("POST", Self.api.appending(path: "files")
            .appending(queryItems: [.init(name: "fields", value: Self.fileFields)]), body: body)
        return created.item
    }

    func findFile(nameContains text: String, parentID: String?) async throws -> CloudItem? {
        let safe = text.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "'", with: "\\'")
        var q = "name contains '\(safe)' and mimeType!='\(Self.folderMime)' and trashed=false"
        if let parentID { q += " and '\(parentID)' in parents" }
        let list: FileList = try await json("GET", Self.api.appending(path: "files").appending(queryItems: [
            .init(name: "q", value: q),
            .init(name: "fields", value: "files(\(Self.fileFields))"),
            .init(name: "spaces", value: "drive"),
            .init(name: "pageSize", value: "10"),
        ]))
        return list.files.first?.item
    }

    func uploadFile(at url: URL, name: String, mimeType: String, parentID: String) async throws -> CloudItem {
        let size = (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? NSNumber)?.intValue ?? 0
        let location = try await startUpload(name: name, mimeType: mimeType, size: size, parentID: parentID)
        var put = URLRequest(url: location)
        put.httpMethod = "PUT"
        put.setValue(mimeType, forHTTPHeaderField: "Content-Type")
        put.allowsCellularAccess = allowsCellular
        put.timeoutInterval = 300
        do {
            let (data, response) = try await URLSession.shared.upload(for: put, fromFile: url)
            try Self.check(response, data)
            return try JSONDecoder().decode(File.self, from: data).item
        } catch let e as URLError where e.networkUnavailableReason == .cellular
                                        || e.networkUnavailableReason == .expensive {
            throw CloudError.waitingForWiFi
        }
    }

    func uploadData(_ data: Data, name: String, mimeType: String, parentID: String) async throws -> CloudItem {
        let location = try await startUpload(name: name, mimeType: mimeType, size: data.count, parentID: parentID)
        var put = URLRequest(url: location)
        put.httpMethod = "PUT"
        put.setValue(mimeType, forHTTPHeaderField: "Content-Type")
        let (body, response) = try await URLSession.shared.upload(for: put, from: data)
        try Self.check(response, body)
        return try JSONDecoder().decode(File.self, from: body).item
    }

    func updateData(id: String, data: Data, mimeType: String) async throws {
        var req = URLRequest(url: Self.uploadAPI.appending(path: id).appending(queryItems: [
            .init(name: "uploadType", value: "media"), .init(name: "fields", value: "id"),
        ]))
        req.httpMethod = "PATCH"
        req.setValue(mimeType, forHTTPHeaderField: "Content-Type")
        req.httpBody = data
        let (body, response) = try await send(req)
        try Self.check(response, body)
    }

    func rename(id: String, to name: String) async throws {
        try await call("PATCH", Self.api.appending(path: "files/\(id)")
            .appending(queryItems: [.init(name: "fields", value: "id")]), body: ["name": name])
    }

    func move(id: String, toFolder folderID: String) async throws {
        struct Parents: Decodable { let parents: [String]? }
        let current: Parents = try await json("GET", Self.api.appending(path: "files/\(id)")
            .appending(queryItems: [.init(name: "fields", value: "parents")]))
        let old = (current.parents ?? []).filter { $0 != folderID }
        guard !old.isEmpty || !(current.parents ?? []).contains(folderID) else { return }
        var query: [URLQueryItem] = [.init(name: "fields", value: "id")]
        if !(current.parents ?? []).contains(folderID) { query.append(.init(name: "addParents", value: folderID)) }
        if !old.isEmpty { query.append(.init(name: "removeParents", value: old.joined(separator: ","))) }
        try await call("PATCH", Self.api.appending(path: "files/\(id)").appending(queryItems: query), body: [:])
    }

    /// Opens a resumable upload session with the file's metadata; returns where to PUT the bytes.
    private func startUpload(name: String, mimeType: String, size: Int, parentID: String) async throws -> URL {
        var start = URLRequest(url: Self.uploadAPI.appending(queryItems: [
            .init(name: "uploadType", value: "resumable"),
            .init(name: "fields", value: Self.fileFields),
        ]))
        start.httpMethod = "POST"
        start.setValue("application/json; charset=UTF-8", forHTTPHeaderField: "Content-Type")
        start.setValue(mimeType, forHTTPHeaderField: "X-Upload-Content-Type")
        start.setValue("\(size)", forHTTPHeaderField: "X-Upload-Content-Length")
        start.httpBody = try JSONSerialization.data(withJSONObject: ["name": name, "parents": [parentID]] as [String: Any])
        let (data, response) = try await send(start)
        try Self.check(response, data)
        guard let location = (response as? HTTPURLResponse)?.value(forHTTPHeaderField: "Location")
            .flatMap(URL.init(string:)) else { throw CloudError.invalidResponse }
        return location
    }

    func deleteItem(id: String) async throws {
        do {
            try await call("PATCH", Self.api.appending(path: "files/\(id)")
                .appending(queryItems: [.init(name: "fields", value: "id")]), body: ["trashed": true])
        } catch CloudError.notFound {
            // Already gone.
        }
    }

    func shareViewOnlyWithAnyone(id: String) async throws -> URL? {
        try await call("POST", Self.api.appending(path: "files/\(id)/permissions")
            .appending(queryItems: [.init(name: "fields", value: "id")]),
            body: ["role": "reader", "type": "anyone", "allowFileDiscovery": false])
        let file: File = try await json("GET", Self.api.appending(path: "files/\(id)")
            .appending(queryItems: [.init(name: "fields", value: Self.fileFields)]))
        return file.item.webLink
    }

    // MARK: - HTTP

    /// Authorised request returning decoded JSON.
    private func json<T: Decodable>(_ method: String, _ url: URL, body: [String: Any]? = nil) async throws -> T {
        let data = try await call(method, url, body: body)
        do { return try JSONDecoder().decode(T.self, from: data) }
        catch { throw CloudError.invalidResponse }
    }

    /// Authorised request; throws on a non-2xx status and returns the body.
    @discardableResult
    private func call(_ method: String, _ url: URL, body: [String: Any]? = nil) async throws -> Data {
        var req = URLRequest(url: url)
        req.httpMethod = method
        if let body {
            req.setValue("application/json; charset=UTF-8", forHTTPHeaderField: "Content-Type")
            req.httpBody = try JSONSerialization.data(withJSONObject: body)
        }
        let (data, response) = try await send(req)
        try Self.check(response, data)
        return data
    }

    /// Adds the bearer token; on 401 refreshes once and retries.
    private func send(_ request: URLRequest) async throws -> (Data, URLResponse) {
        var req = request
        req.setValue("Bearer \(try await validAccessToken())", forHTTPHeaderField: "Authorization")
        var (data, response) = try await URLSession.shared.data(for: req)
        if (response as? HTTPURLResponse)?.statusCode == 401 {
            req.setValue("Bearer \(try await validAccessToken(forceRefresh: true))", forHTTPHeaderField: "Authorization")
            (data, response) = try await URLSession.shared.data(for: req)
        }
        return (data, response)
    }

    private static func check(_ response: URLResponse, _ data: Data) throws {
        guard let http = response as? HTTPURLResponse else { throw CloudError.invalidResponse }
        switch http.statusCode {
        case 200..<300: return
        case 404: throw CloudError.notFound
        default: throw CloudError.http(http.statusCode, String(decoding: data.prefix(500), as: UTF8.self))
        }
    }

    private static func form(_ params: [String: String]) -> Data {
        var allowed = CharacterSet.alphanumerics
        allowed.insert(charactersIn: "-._~")
        return params.map { k, v in
            "\(k)=\(v.addingPercentEncoding(withAllowedCharacters: allowed) ?? v)"
        }.joined(separator: "&").data(using: .utf8) ?? Data()
    }

    private static func randomURLSafe(bytes count: Int) -> String {
        var bytes = [UInt8](repeating: 0, count: count)
        _ = SecRandomCopyBytes(kSecRandomDefault, count, &bytes)
        return Data(bytes).base64URLEncoded
    }
}

extension GoogleDriveStore: ASWebAuthenticationPresentationContextProviding {
    func presentationAnchor(for session: ASWebAuthenticationSession) -> ASPresentationAnchor {
        // ASWebAuthenticationSession asks on the main thread.
        MainActor.assumeIsolated {
            let scenes = UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }
            return scenes.flatMap(\.windows).first(where: \.isKeyWindow) ?? ASPresentationAnchor()
        }
    }
}

private extension Data {
    var base64URLEncoded: String {
        base64EncodedString()
            .replacingOccurrences(of: "+", with: "-")
            .replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: "=", with: "")
    }
}

/// Minimal generic-password Keychain wrapper.
struct Keychain {
    let service: String

    func get(_ account: String) -> String? {
        let query: [String: Any] = [kSecClass as String: kSecClassGenericPassword,
                                    kSecAttrService as String: service,
                                    kSecAttrAccount as String: account,
                                    kSecReturnData as String: true,
                                    kSecMatchLimit as String: kSecMatchLimitOne]
        var out: AnyObject?
        guard SecItemCopyMatching(query as CFDictionary, &out) == errSecSuccess,
              let data = out as? Data else { return nil }
        return String(data: data, encoding: .utf8)
    }

    func set(_ value: String, for account: String) {
        delete(account)
        let query: [String: Any] = [kSecClass as String: kSecClassGenericPassword,
                                    kSecAttrService as String: service,
                                    kSecAttrAccount as String: account,
                                    kSecAttrAccessible as String: kSecAttrAccessibleAfterFirstUnlock,
                                    kSecValueData as String: Data(value.utf8)]
        SecItemAdd(query as CFDictionary, nil)
    }

    func delete(_ account: String) {
        let query: [String: Any] = [kSecClass as String: kSecClassGenericPassword,
                                    kSecAttrService as String: service,
                                    kSecAttrAccount as String: account]
        SecItemDelete(query as CFDictionary)
    }
}
