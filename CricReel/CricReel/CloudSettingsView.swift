//
//  CloudSettingsView.swift
//  CricReel
//
//  Settings → Google Drive: connect with one tap, choose when to upload, share the
//  view-only link, see sync progress.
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
                    LabeledContent("Connected", value: cloud.accountName ?? "Google account")
                } else {
                    Button {
                        signingIn = true
                        Task {
                            await cloud.signIn()
                            signingIn = false
                        }
                    } label: {
                        HStack {
                            Label("Connect Google Drive", systemImage: "externaldrive.badge.icloud")
                                .font(.headline)
                            if signingIn { Spacer(); ProgressView() }
                        }
                    }
                    .disabled(!cloud.store.isConfigured || signingIn)
                    if let error = cloud.lastError {
                        Text(error).font(.footnote).foregroundStyle(.orange)
                    }
                }
            } footer: {
                Text("Clips and match data are saved in one \u{201C}CricReel\u{201D} folder in your Drive:\nMatches → one folder per match (scorecard, match data, every ball)\nNets → one folder per day (Batter_Bowler_id.mp4)\nThe app can't see anything else in your Drive.")
            }

            if cloud.isSignedIn {
                Section {
                    Toggle("Upload automatically", isOn: $settings.cloudAutoSync)
                    Toggle("Wi‑Fi only", isOn: $settings.cloudWiFiOnly)
                    statusRow
                    Button("Sync Now") { cloud.requestSync(force: true) }
                        .disabled(cloud.isSyncing)
                } header: {
                    Text("Upload")
                } footer: {
                    Text("Uploads wait until you leave the camera screen. Changing a clip's batter or bowler renames it in Drive.")
                }

                Section {
                    if let link = cloud.rootLink {
                        ShareLink(item: link) { Label("Share View Link", systemImage: "square.and.arrow.up") }
                        Button {
                            UIPasteboard.general.url = link
                            copied = true
                        } label: { Label(copied ? "Copied" : "Copy View Link", systemImage: "link") }
                        Link(destination: link) { Label("Open in Drive", systemImage: "safari") }
                    } else {
                        Text("The link appears after the first upload.").foregroundStyle(.secondary)
                    }
                } header: {
                    Text("Sharing")
                } footer: {
                    Text("Anyone with the link can watch the videos but can't change or delete them. Only you can.")
                }

                Section {
                    Button("Disconnect Google Drive", role: .destructive) { cloud.signOut() }
                } footer: {
                    Text("Files already in Drive stay there.")
                }
            }

            // Only in a build without a built-in client ID (developer setup).
            if SettingsStore.builtInCloudClientID.isEmpty && !cloud.isSignedIn {
                Section {
                    TextField("1234-abc.apps.googleusercontent.com", text: $settings.cloudClientID)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                        .font(.footnote.monospaced())
                } header: {
                    Text("Developer: OAuth client ID")
                } footer: {
                    Text("This build has no Google client ID. Add it to Info.plist (CricReelGoogleClientID) so nobody has to type it; see the README.")
                }
            }
        }
        .navigationTitle("Google Drive")
        .onAppear { cloud.refreshPendingCount() }
    }

    @ViewBuilder
    private var statusRow: some View {
        if cloud.isSyncing, let p = cloud.progress {
            HStack {
                Text("\(p.done) of \(p.total) clips in Drive")
                Spacer()
                ProgressView(value: Double(p.done), total: Double(max(p.total, 1))).frame(width: 100)
            }
        } else if let error = cloud.lastError {
            Label(error, systemImage: "exclamationmark.icloud").foregroundStyle(.orange)
        } else if cloud.pendingCount > 0 {
            LabeledContent("Waiting to upload", value: "\(cloud.pendingCount) clips")
        } else {
            LabeledContent("Status", value: "Up to date")
        }
    }
}
