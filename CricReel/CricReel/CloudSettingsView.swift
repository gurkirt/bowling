//
//  CloudSettingsView.swift
//  CricReel
//
//  Settings → Cloud Backup: connect Google Drive, choose when to upload, share the
//  view-only link, and see sync progress.
//

import SwiftUI

struct CloudSettingsView: View {
    @ObservedObject private var settings = SettingsStore.shared
    @ObservedObject private var cloud = CloudSync.shared
    @State private var signingIn = false
    @State private var copied = false

    var body: some View {
        Form {
            Section {
                if cloud.isSignedIn {
                    LabeledContent("Account", value: cloud.accountName ?? "Signed in")
                    Button("Sign Out", role: .destructive) { cloud.signOut() }
                } else {
                    Button {
                        signingIn = true
                        Task {
                            await cloud.signIn()
                            signingIn = false
                        }
                    } label: {
                        HStack {
                            Label("Sign in to \(cloud.store.providerName)", systemImage: "person.crop.circle.badge.plus")
                            if signingIn { Spacer(); ProgressView() }
                        }
                    }
                    .disabled(!cloud.store.isConfigured || signingIn)
                }
            } header: {
                Text(cloud.store.providerName)
            } footer: {
                Text("Nets clips go to a \u{201C}\(CloudLayout.rootTitle)\u{201D} folder in your Drive: each clip in the batter's Batting folder, with a link in the bowler's Bowling folder. Your account owns them (read & write); the app can only see files it created.")
            }

            if cloud.isSignedIn {
                Section {
                    Toggle("Upload automatically", isOn: $settings.cloudAutoSync)
                    Toggle("Wi‑Fi only", isOn: $settings.cloudWiFiOnly)
                    statusRow
                    Button("Sync Now") { cloud.requestSync(force: true) }
                        .disabled(cloud.isSyncing)
                } header: {
                    Text("Sync")
                } footer: {
                    Text("Uploads wait while a capture screen is open. Changing a clip's batter or bowler, or renaming a player, moves and renames the clip in the cloud.")
                }

                Section {
                    if let link = cloud.rootLink {
                        ShareLink(item: link) { Label("Share View Link", systemImage: "square.and.arrow.up") }
                        Button {
                            UIPasteboard.general.url = link
                            copied = true
                        } label: { Label(copied ? "Copied" : "Copy View Link", systemImage: "link") }
                        Link(destination: link) { Label("Open in Browser", systemImage: "safari") }
                    } else {
                        Text("The link appears after the first sync.").foregroundStyle(.secondary)
                    }
                } header: {
                    Text("Sharing")
                } footer: {
                    Text("Anyone with this link can view every nets clip but cannot change or delete them. Only your account can edit.")
                }
            }

            Section {
                TextField("1234-abc.apps.googleusercontent.com", text: $settings.cloudClientID)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .font(.footnote.monospaced())
                    .disabled(cloud.isSignedIn)
            } header: {
                Text("OAuth client ID")
            } footer: {
                Text("One-time setup in Google Cloud Console: enable the Google Drive API, set up the OAuth consent screen (add yourself as a test user), then create an OAuth client ID of type iOS for bundle ID com.cricreel.app and paste it here.")
            }
        }
        .navigationTitle("Cloud Backup")
        .onAppear { cloud.refreshPendingCount() }
    }

    @ViewBuilder
    private var statusRow: some View {
        if cloud.isSyncing, let p = cloud.progress {
            HStack {
                Text("Syncing \(p.done) of \(p.total)…")
                Spacer()
                ProgressView(value: Double(p.done), total: Double(max(p.total, 1))).frame(width: 100)
            }
        } else if let error = cloud.lastError {
            Label(error, systemImage: "exclamationmark.icloud").foregroundStyle(.orange)
        } else if cloud.pendingCount > 0 {
            LabeledContent("Waiting to sync", value: "\(cloud.pendingCount) clips")
        } else if let at = cloud.lastSyncedAt {
            LabeledContent("Up to date") { Text(at, style: .relative) + Text(" ago") }
        } else {
            LabeledContent("Status", value: "Up to date")
        }
    }
}
