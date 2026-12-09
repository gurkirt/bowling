# CricReel

Standalone iOS cricket scoring app. Reuses only the bowling-action **trigger + clip-writing** core from the CriClips app; CriClips is left untouched. Adds local match/team/player management, ball-by-ball scoring, clip↔ball linking, commentary + replay, per-player journeys, and auto/on-demand highlight reels.

Design rationale and roadmap: [../docs/plan.md](../docs/plan.md).

## Requirements
- Xcode 15+ on macOS.
- iOS 17+ device (developed against iPhone 14 Plus). Camera features do not work in the Simulator.
- No third-party dependencies (SwiftUI + SwiftData + AVFoundation + CoreML only).

## Build & run
1. Open `CricReel.xcodeproj` in Xcode.
2. Select the `CricReel` scheme and a real device (camera required).
3. Set your signing team if `9K9Q387VZD` is not yours: target **CricReel** → Signing & Capabilities → Team. Do the same for the `CricReelTests` target.
4. Build & run (⌘R).

## Tests
Pure scoring rules are unit-tested (no device needed):
- Run `CricReelTests` with ⌘U (or Product → Test).
- Covers strike rotation, wides, wickets, all-out / overs-limit completion, and undo.

## How it works (quick tour)
- **Players / Teams tabs** — build a local pool and team squads.
- **Matches tab** — create a match (teams, overs, runs-per-wide, playing XI + batting order, toss), then open it.
- **Score Live** — camera + bowling-action detection at top; scoreboard + controls below.
  - *Auto* mode: a detected delivery records a clip and opens a confirm sheet — save (clip links to the ball) or discard a false trigger.
  - *Manual* mode / **Add Ball**: record a delivery with no clip (for missed detections).
  - Detection is armed only when a bowler is selected and the innings is live. Camera + inference stop when the innings completes or you leave the screen.
- **Ball-by-Ball / Scorecard / Highlights** — replay any clip, view derived stats, and build/share reels (auto per-over + on-demand filters for 4s/6s/wickets).

## Storage
- Ball clips: `criclip_<timestamp>.mp4` in the app's Documents directory.
- Highlight reels: `Documents/Highlights/`.
- Match data: on-device SwiftData store.

## Nets: fix tags afterwards + cloud backup
- **Re-tag clips** in a nets session (swipe right on a clip, long-press, or *Select* → *Tag*):
  change the batter and/or bowler of one clip, a selection, or *Retag From This Ball On…*
  (the batter changed and nobody tapped *Change*). A player who isn't in the pool yet can be
  added from the same sheet.
- **Cloud backup** (Settings → Cloud Backup), Google Drive first; other providers plug in
  behind the `CloudStore` protocol (`CloudStore.swift`). Nets clips are filed by player:

  ```
  CricReel Nets/                        anyone with the link can view
    Virat Kohli/Batting/2026-12-09 14.32.05 #7 Virat Kohli v Jasprit Bumrah.mp4
    Jasprit Bumrah/Bowling/…same name…  (a Drive shortcut to the file above)
  ```

  Your Google account owns every file and folder (read & write); the shared link is
  view-only. Re-tagging a clip moves/renames it (and its shortcut) on the next sync;
  renaming a player renames their folder and clips; deleting a clip on the phone moves the
  Drive copy to the Drive trash. Uploads pause while a capture screen is open and default to
  Wi‑Fi only. The app uses the `drive.file` scope, so it only sees files it created.
- **One-time Google setup**: in Google Cloud Console enable the *Google Drive API*, configure
  the OAuth consent screen (External, add your account as a test user), create an OAuth client
  ID of type **iOS** for bundle ID `com.cricreel.app`, and paste it into Settings → Cloud
  Backup → OAuth client ID. No Xcode URL-scheme setup or SDK is needed.

## Scope (v1)
Runs 0–6, wickets, and wides only. Byes/no-balls/leg-byes/free-hits are intentionally excluded; the data model (`ExtraType` + per-extra run config) is designed to extend later.
