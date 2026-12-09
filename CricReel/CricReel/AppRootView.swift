//
//  AppRootView.swift
//  CricReel
//
//  Top-level tab navigation.
//

import SwiftUI

struct AppRootView: View {
    @ObservedObject private var settings = SettingsStore.shared
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        TabView {
            MatchListView()
                .tabItem { Label("Home", systemImage: "figure.cricket") }
            PlayerStatsView()
                .tabItem { Label("Journeys", systemImage: "chart.bar") }
            PlayerPoolView()
                .tabItem { Label("Players", systemImage: "person.3") }
            TeamListView()
                .tabItem { Label("Teams", systemImage: "person.3.sequence") }
            SettingsView()
                .tabItem { Label("Settings", systemImage: "gearshape") }
        }
        .preferredColorScheme(settings.appearance.colorScheme)
        // Pick up clips captured, re-tagged or players renamed since the last sync.
        .onChange(of: scenePhase) { _, phase in
            if phase == .active { CloudSync.shared.requestSync() }
        }
    }
}
