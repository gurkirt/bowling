# CricReel

Standalone iOS cricket scoring app. Reuses only the bowling-action **trigger + clip-writing** core from the CriClips app; CriClips is left untouched. Adds local match/team/player management, ball-by-ball scoring, clip↔ball linking, commentary + replay, per-player journeys, and auto/on-demand highlight reels.

How it's built (main ideas and where they live in the code): [../docs/cricreel-design.md](../docs/cricreel-design.md).
Roadmap and history: [../docs/plan.md](../docs/plan.md).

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

## Fix who batted / bowled afterwards (nets)
In a nets session, swipe right on a clip (or long-press, or *Select* → *Tag*) to change its
batter and/or bowler. *Retag From This Ball On…* fixes every ball after a missed batter
change. A missing player can be added from the same sheet.

## Google Drive
For people using the app: **Settings → Google Drive → Connect Google Drive**, pick the
Google account, done. Everything goes into one folder the app creates; it can't see the
rest of the Drive.

```
CricReel/                                   share link: anyone with it can view
  Matches/
    2026-12-09 Kerala Warriors v Gladiators/
      match.json                            every ball (machine-readable)
      scorecard.txt
      1-3.2_Virat-Kohli_Jasprit-Bumrah_1a2b3c4d.mp4    innings-over.ball_batter_bowler_id
  Nets/
    2026-12-09/
      Evening nets · Zurich/                one folder per session ("Session 2" if unnamed)
        Virat-Kohli_Jasprit-Bumrah_1a2b3c4d.mp4        batter_bowler_id (No-Batter / No-Bowler if untagged)
```

- The signed-in account owns everything (read & write). Links are view-only: *Share View
  Link* (Settings) for everything, *Share Session Link* in a nets session for that session's
  folder, *Share Video Link* on a clip (long-press or swipe right) for one video.
- Uploads start when you leave the camera screen (Wi‑Fi only by default).
- Changing a clip's batter/bowler, or renaming a player, renames the file in Drive.
- Deleting a clip, a nets session or a match on the phone moves its Drive copy to the
  Drive trash (recoverable for 30 days). Match data is re-uploaded when the score changes.

### One-time developer setup (5 minutes, once per app — not per user)
Google requires every app that uses Drive to have its own client ID.
1. Go to <https://console.cloud.google.com>, create a project called *CricReel*.
2. *APIs & Services → Library*: enable **Google Drive API**.
3. *Google Auth Platform*: fill in the app name and your email, audience **External**,
   then **Publish app** (status *In production*). The app only asks for the `drive.file`
   scope (its own files), which needs no Google review, and publishing avoids the 7-day
   sign-in expiry and the test-user list.
4. *Clients → Create client → iOS*, bundle ID `com.cricreel.app`. Copy the client ID
   (`1234-abc.apps.googleusercontent.com`).
5. Paste it into `CricReel/Info.plist` → `CricReelGoogleClientID` and rebuild.

That's all: no SDK, no URL schemes. Other cloud providers can be added behind the
`CloudStore` protocol (`CloudStore.swift`).
