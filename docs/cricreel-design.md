# CricReel — design and implementation

How the CricReel iOS app works: the main ideas behind each part and where they live in
the code. Build steps and Google Drive setup are in [CricReel/README.md](../CricReel/README.md).
The roadmap and history are in [plan.md](plan.md).
The move to our own servers is planned in [deployment-plan.md](deployment-plan.md).

All source files are in `CricReel/CricReel/`. Tests are in `CricReel/CricReelTests/`.

## What the app is

One phone on a tripod behind the bowler's-end stumps does three jobs:

- **Scoring.** Ball-by-ball match scoring with scorecards, commentary and player journeys.
- **Video.** Every delivery is clipped automatically and linked to its ball, then replayed, zoomed, shared and turned into highlight reels.
- **Nets.** No scoring: each detected delivery is saved as a clip tagged with its batter and bowler, to review per player.

Everything runs on the phone: SwiftUI, SwiftData, AVFoundation and CoreML. There are no
third-party dependencies and no server. Clips can be copied to the user's own Google
Drive.

## App map

| Tab | Screen | File |
|---|---|---|
| Home | Matches and nets sessions, the match page | `MatchListView.swift`, `NetsViews.swift`, `NetsReviewView.swift` |
| Journeys | Career figures per player across all matches | `PlayerStatsView.swift`, `Stats.swift` |
| Players | Local player pool | `PlayerPoolView.swift` |
| Teams | Squads; paste a WhatsApp squad list | `TeamSetupView.swift` |
| Settings | Recording, detection, replay, Google Drive, developer | `SettingsView.swift`, `SettingsStore.swift` |

`AppRootView.swift` holds the tabs. `CricReelApp.swift` creates the SwiftData container and
attaches `CloudSync`.

---

## 1. Capture pipeline

The match scoring and nets screens share one pipeline, `CaptureRig` (`CaptureRig.swift`):

```
CameraManager ──frame──▶ VideoWriter.addFrame   (pre-trigger ring, encoder)
              └─frame──▶ ModelProcessor.processFrame ──trigger──▶ VideoWriter.triggerRecording
```

### Camera — `CameraManager.swift`, `RecordingConfiguration.swift`

- **Back wide camera.** It records 1080p or 4K at 30 or 60 fps as YUV 4:2:0, with the microphone optional.
- **Shutter cap (1/500 or 1/1000 s).** This setting is what removes motion blur, not the frame rate: a 130 km/h ball moves about 1.2 m in 1/30 s but about 7 cm in 1/500 s. Auto-exposure stays on and raises ISO to make up the light.
- **HEVC quality presets (Compact, Standard, High).** The bitrate is set for 1080p30 (4, 6 or 10 Mbps). For other sizes and frame rates it scales with (pixels per second)^0.75, not linearly. Standard is about 29 Mbps at 4K60.

### Detection — `ModelProcessor.swift`, `StumpCalibration.swift`

- **Model.** `fastvit_sa12_s04` is a CoreML classifier: action vs no action.
- **Stump-anchored crops.** The user places a box on the bowler's-end stumps once, when positioning the camera. Two crops are cut either side of the stumps, the right one mirrored, each sized in stump heights (`StumpCrops`). This keeps the bowler at the same scale whatever the zoom or distance. The crops are resized to 160×256 and scored as one batch of 2. The frame's score is the higher of the two.
- **Trigger.** The trigger is a sliding window: at least N of the last W frames must favour "action" (default 4 of 8, threshold 0.4). Inference is capped at 30 per second, so at 60 fps every other frame is skipped.
- **Generations.** Every start or stop begins a new generation. Results still in flight from before the change are thrown away, so votes from the last ball never count towards the next trigger.
- **Calibration persistence.** The stump box is saved in UserDefaults with a timestamp. `StumpBox.calibratedRecently` (calibrated less than 3 hours ago) skips calibration when capture is reopened, for example after watching clips.

### Clip writing — `VideoWriter.swift`

- **Pre-trigger ring.** The writer keeps a ring of recent frames (default 1 s). Frames are copied into the writer's own pixel-buffer pool, so the camera's buffers are never held and the camera never runs short of them.
- **Spare writer.** While waiting for a ball, the next clip's HEVC writer is already started (`prepareSpareIfNeeded`). On a trigger, the ring and the live frames stream straight into a running encoder. Without this, starting an encoder at 4K took seconds and the camera dropped frames right after the trigger. Telemetry now shows `failed=0 setup=0ms` at 4K60.
- **States.** buffering → preparing → streaming → finishing. Clips are written to a temporary file, then moved into Documents.
- **Timing.** Clips use the real capture timestamps. The trigger's offset within the clip is saved alongside it (see `ClipMeta`).
- **Partial pre-roll.** A ball bowled right after capture resumes, before the ring has refilled, is still recorded with a shorter pre-roll rather than lost.
- **Gaps.** A pause in frames longer than 0.25 s (cooldown, battery pause, calibration) breaks the ring. Old frames are never spliced onto new ones.
- **Cooldown.** After a clip, a cooldown (default 2 s, set in Settings → Recording) must pass and the ring must refill before the next trigger is armed.

### Power and the live preview — `CaptureRig.apply(capture:calibrating:live:reason:)`

- **Model off when not needed.** The model doesn't run while a clip records, during cooldown, during calibration, or while an entry sheet or clip is open.
- **Camera stops when idle.** Whenever nothing needs it, the camera stops. That is the biggest power saving, at the cost of about 1 s of warm-up when capture resumes.
- **`live: true` during cooldown.** The camera and the preview keep running with the model off, so the screen never goes black after a trigger and the ring is already full when detection returns. A "Detection back in Ns" pill shows on the preview.
- **Preview rendering.** The preview is a downscaled full frame, rendered on its own queue at about 8 fps with a busy flag. It never slows the camera thread.
- **Uploads paused.** Cloud uploads pause while a capture screen is open.

### Keeping detection healthy — `CameraCheck.swift`, `TrainingClips.swift`, `NearMissReviewView.swift`

Added after the 20 Dec 2026 nets session (293 clips). At 4K60 the phone ran hot, dropped a third
of its frames and produced 29 near-misses. At 1080p60 it stayed cool and had 8.

- **Heat guard (`CaptureRig`).** When the phone reaches "serious", 4K steps down to 1080p. At
  "critical", it steps down to 1080p 30 fps. It doesn't step back up while the screen is open, and
  never changes in the middle of a clip. A "Hot · 1080p" pill shows on the preview. Each clip's
  ClipMeta records the size and frame rate actually used.
- **Inference off the camera thread.** Cutting the crops and running the model both happen on the
  model's queue, one frame at a time. A frame that arrives while the model is busy is skipped.
- **Framing hint.** While calibrating, `FramingAdvice` compares the stump box with the training
  videos (stump height 13–21% of the frame height, centre 44–56% across, base 74–92% down) and
  says "move back", "move closer", "turn left", "turn right", "tilt up" or "tilt down".
- **Camera moved.** Saving a calibration also saves a 48×48 grey patch of the stumps
  (`StumpAnchor`). Every 3 s the live frame is searched for it, within half a stump height each
  way, using normalised cross-correlation. Either of these flags "Camera moved · tap to
  recalibrate":
  - the patch found shifted in 3 checks running;
  - nothing like it found for 30 s.

  This matters because calibration is reused for 3 h.
- **Score trace.** Each clip's ClipMeta holds the model's scores from the ~3 s before the trigger,
  on the clip's clock, so the trigger rule can be tuned offline.
- **Near-misses (nets).** In past sessions, a near-miss (one frame short) either became a trigger
  within 0.15 s or never did. So half a second without a trigger makes it a lone near-miss. Its
  clip is saved to `Documents/Maybe/<session>/` with who was batting and bowling. There is no
  cooldown, and at most 40 are kept per screen. The session page offers "N possible missed balls ·
  Review":
  - "It's a ball" adds the clip to the session in time order;
  - "Not a ball" keeps it for training only.

  Setting: Detection → Keep near-misses to review.
- **Training clips.** False triggers can be marked "Not a ball" in four places: capture ("Last
  wasn't a ball"), the session page, tag mode, and the match entry sheet's discard. The clip
  leaves the session but goes to `Documents/Training/not_ball/`. Reviewed near-misses go to
  `missed_ball/` (copied) or `near_miss/`. Each clip keeps its ClipMeta, so the training crops can
  be cut directly. Counts and sizes are shown in Settings → Developer.

### Telemetry — `Telemetry.swift`, `DeveloperView.swift`

- **What it records.** In dev mode, every 10 s it records battery, thermal state, CPU, memory, camera and model state, and capture counters, plus capture events (triggers, clip stats, dropped frames).
- **Where it goes.** CSVs are written to `Documents/Telemetry/<session>/`.
- **Pulling it from a phone:**

  ```
  xcrun devicectl device copy from --device <id> --domain-type appDataContainer \
    --domain-identifier com.cricreel.app --source Documents/Telemetry --destination <dir>
  ```

---

## 2. Replays

### Per-clip facts — `ClipMeta` in `ClipZoom.swift`

Each clip `criclip_….mp4` has a sidecar `criclip_….json` holding:

- the trigger time within the clip;
- the stump box;
- the `CaptureSettings` it was recorded with.

Sessions also store their `CaptureSettings`, so replays and later analysis know how a clip
was shot even after the settings change. Clips from before this was saved are assumed to
have a 1 s pre-trigger and use today's calibration.

### "Follow the ball" zoom — `ClipZoom.swift`

- **Digital and non-destructive.** The zoom is laid over the clip at playback and share time, as an `AVVideoComposition` that crops and scales each frame. The recorded file is never changed.
- **Two styles** (Settings → Replay):
  - *Follow the ball*: full frame until 0.8 s before the trigger, passing the bowler at release (1.3×), then down the pitch to settle on the batter (1.8×) by 1.35 s after.
  - *Batter only*: one slow push-in over the same time.
- **Where to look** comes from the stump box. The batter's position relative to the stumps was measured on 316 hand-labelled deliveries: feet 1.67–1.90 stump heights above the stump base. The batter window is centred to fit all of them.
- **Smooth motion (`ZoomPlan`).** A virtual camera passes through key shots (`Key { t, logZoom, cx, cy }`):
  - quintic Hermite interpolation between keys, so speed and acceleration are continuous with no jolts at the keys;
  - monotone (Fritsch–Carlson) velocities at interior keys, so the camera never overshoots or stops between start and batter;
  - zoom interpolated in log space, so it grows at an even rate.
- **Tests.** `ClipZoomTests` pins this down: full frame before the lead, passes the bowler, never stops, ends on the batter, stays inside the frame, and moves less than 0.015 of the frame per 1/30 s.

### Clip player — `ClipPlayer.swift`

- **Gestures:**
  - tap: pause or play;
  - drag sideways: frame-accurate scrub;
  - swipe up or down: next or previous clip;
  - pinch and drag: manual zoom; double-tap to reset.
- **Controls:** a timeline with a release marker, frame step, ½× and ¼× speed, a follow-the-ball toggle, and share. The controls hide while playing.
- **Where it's used:** ball-by-ball, the match page's key moments, nets review, and the Recent list on the capture screen. Opening a clip from capture pauses detection; returning resumes it without recalibrating.

### Captions, reels and sharing

- `ClipOverlay.swift`: the caption content (`OverlayInfo`), shown live in the app and burned into exports.
- `HighlightBuilder.swift`: stitches ball clips into reels with burned-in captions, off the scoring path.
- `HighlightsView.swift`: a default reel per innings, plus custom reels of 4s, 6s and wickets.
- `MatchSharing.swift`: the result line, the scorecard as text or an image for WhatsApp, and reel title cards.

---

## 3. Match scoring

### Data — `ScoringModels.swift`

SwiftData models: `Player`, `Team`, `Match`, `Innings`, `Delivery`. A `Delivery` links to its
clip by `clipFilename`.

### Engine — `ScoringEngine.swift`, `MatchScoring.swift`

- **Pure state.** The engine never stores the score. State (score, strike, overs, partnerships, who's in) is derived by replaying the ordered deliveries as plain values (`DeliveryData`, `InningsRules`).
- **Why replay.** Undo, editing a past ball, and inserting or deleting a missed ball all stay consistent, because the rest of the innings is simply recomputed (`ScoringCorrections.swift`).
- **Deterministic wickets.** Wickets and corrections carry the striker and non-striker *after* the ball, so run-outs and the placement of the new batter are deterministic.
- **Club rules.** Runs per wide and per no-ball, whether wides and no-balls count as legal balls, overs limit, and players per side.
- **Tests.** `ScoringEngineTests`, `ClubRulesTests` and `BallCorrectionsTests`.

### Screens

- **`ScoringView.swift`.** The innings flow: openers → bowler → score → end of over → innings break → second innings. In Auto mode a detected delivery records a clip and opens `ScoringEntryView` (the looping clip plus `ScoringPad`). Detection and the camera pause while that sheet is open. Manual mode or "Add Ball" records a ball without a clip.
- **`WicketSheet.swift`.** Dismissal details. Strike is asked only for run-out or other.
- **Match page (`MatchHomeView` in `MatchListView.swift`).** A scoreboard card (scores, status, CRR or required rate, batters at the crease, this over), action tiles (Score Live, Ball-by-Ball, Scorecard, Highlights), and a "Key moments" strip. The strip's thumbnails are frames just after release, cropped to the batter with the same zoom maths.
- **Other pages.** `CommentaryView` (ball-by-ball by over), `ScorecardView`, `BallFilter` (filter by innings, batter, bowler and outcome, then play or build a reel).

---

## 4. Nets mode

### Data — `NetsModels.swift`

`NetSession` holds:

- the squad present today, and the batter and bowler in rotation;
- the date, venue and optional name;
- its `CaptureSettings`.

`NetDelivery` is one clip, tagged with a batter and optionally a bowler. Nets data is kept
separate from match `Delivery` so scorecards and journeys aren't affected.

### Naming and resuming — `NetSessionNaming`

- **Title.** "Name · Venue". With no name it is the date, with "#2" when there are several sessions that day.
- **Resume.** Capture may resume on the same day, or within an hour of the last activity.

### Capture — `NetsCaptureView` in `NetsViews.swift`

- **Players.** The batter is on the left and the bowler on the right. The bowler can auto-advance through the rotation after each ball.
- **"No batter."** This option captures untagged clips on purpose, to tag later.
- **Recent clips.** The Recent list plays clips in place.

### Tagging afterwards

- **Tag mode (`NetsTagModeView.swift`).** Batters are on the left, the clip in the middle, bowlers on the right. Tap a name to tag; swipe the middle for the next or previous clip. Each side ends with "No batter" / "No bowler".
- **Re-tagging (`NetsTagSheet.swift`).** Change who batted or bowled on one clip, a selection, or every ball from one point on.
- **Squad editor (`NetSquadEditor.swift`).** Add, replace or remove a player at any time. Replacing moves their clips to the new player. Removing makes their clips "No batter" / "No bowler".
- **Session page (`NetsReviewView.swift`).** Per-batter and per-bowler counts, filters, multi-select, share, save to Photos, and each clip's cloud state.

---

## 5. Cloud storage — Google Drive

### Layout — `CloudStore.swift`

- **Provider-neutral.** `CloudStore` is the interface; `CloudLayout` decides names and is pure and unit-tested (`CloudLayoutTests`).
- **One folder the app owns:**

  ```
  CricReel/
    Matches/<date> <Team A> v <Team B>/   match.json, scorecard.txt, <inn>-<over>_<batter>_<bowler>_<id>.mp4
    Nets/<date>/<session title>/          <batter>_<bowler>_<id>.mp4
  ```

- **Clip names.** Clips are named `<batter>_<bowler>_<id>`: spaces become "-", an untagged player is "No-Batter" or "No-Bowler", and the short id keeps names unique. Re-tagging a clip only renames the file.

### Google Drive without the SDK — `GoogleDriveStore.swift`

- **Sign-in.** OAuth 2.0 with PKCE in the system sign-in sheet (`ASWebAuthenticationSession`), then the Drive v3 REST API. The refresh token is kept in the Keychain.
- **Scope.** The scope is `drive.file`: the app sees only what it created, never the rest of the user's Drive.
- **Sharing.** A folder or file is shared as "anyone with the link can view" (`role: reader, type: anyone`). The uploading account owns everything.
- **Client ID.** One OAuth client ID is built into the app (Info.plist `CricReelGoogleClientID`). Users just tap "Connect Google Drive". Until the app passes Google's verification, only accounts added as test users can sign in.

### Sync — `CloudSync.swift`

- **Runs on the main actor.** It reads SwiftData through the main context. Network calls suspend, so the UI stays responsive.
- **State per clip.** Each clip record (`CloudClip`: `NetDelivery`, `Delivery`) stores `cloudFileID`, `cloudFileName`, `cloudFolderKey`, `cloudLink` and `cloudError`. A sync uploads clips with no file id and renames those whose expected name changed. Match data (`match.json`, `scorecard.txt`) is re-uploaded when it changes.
- **Deletes.** Deleting a clip or match moves the cloud copy to the trash, through a persisted queue.
- **Folder cache.** Folder ids are cached in UserDefaults, which saves a lookup per file.
- **Progress.** Progress counts every clip, so an interrupted sync visibly carries on instead of restarting.
- **Fresh installs.** The Keychain survives deleting the app but UserDefaults doesn't. On a fresh install the leftover sign-in is dropped once, so the app doesn't come up connected and start syncing on its own.
- **Share links.** A whole nets session (its folder) and single clips can be shared by link.

---

## 6. Settings — `SettingsStore.swift`, `SettingsView.swift`

- **Storage.** `SettingsStore.shared` is persisted in UserDefaults.
- **Layout.** The page is laid out like iOS Settings: a summary card ("1080p · 60 fps", shutter, quality, size per clip), then one row per area opening a focused page.
- **Recording.** Presets, resolution, frame rate, shutter, quality, pre- and post-trigger length, cooldown, and sound.
- **Detection.** Threshold and window.
- **Replay.** Zoom on or off, style, bowler and batter zoom.
- **Google Drive, Appearance and Developer** (telemetry and on-device model check).
- **Migrations.** One-time migrations use a flag key, for example `zoomSmoothMigrated`, which moved batter zoom from 2.5 to 1.8.

---

## 7. Brand

- **The icon.** A red cricket ball whose flat seam holds a cream play triangle: "cricket + video".
- **Variants.** White for light mode, a dark tile for dark mode, and a grey tinted version (dark and tinted need iOS 18+).
- **Sources.** The SVG sources are in `docs/brand/` (`app-icon.svg`, `app-icon-dark.svg`, `app-icon-tinted.svg`).
- **Assets.** In `Assets.xcassets`, `AppIcon` has the three appearances. `CricReelLogo` (with a dark variant) is used in the Home top bar, the scorecard share card and reel title cards.

---

## Building and testing

From `CricReel/`:

```
xcodebuild -project CricReel.xcodeproj -scheme CricReel \
  -destination "platform=iOS Simulator,name=iPhone 15 Pro" test
```

Unit tests cover the pure parts:

- scoring engine, club rules and corrections;
- ball filter;
- cloud layout and nets squad changes;
- zoom plan;
- highlight builder;
- the video writer (no dropped frames across the trigger at 1080p and 4K, pauses never splicing stale frames, too little pre-roll ignored, audio alignment).

The camera, detection and recording only work on a real device.
