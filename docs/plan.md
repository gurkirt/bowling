# Plan: CricReel — Cricket Scoring + Nets App

## Goal
**CricReel** is the one app: local cricket scoring with auto-captured delivery clips, ball-by-ball
replay, player journeys and highlight reels — plus (being added now) a **Nets mode** that replaces
the separate CriClips app. Development-mode app: one phone (mine), not shared, not on the App
Store, so schema resets and manual data pulls are acceptable for now. Backend/cloud remains
Phase 2 (design only).

---

# Roadmap (updated 2026-10-23)

**Next (2026-12-20): deployment** — own servers (Supabase + Cloudflare R2 + Worker), web/Android
viewer, upload safety and costs: see [deployment-plan.md](deployment-plan.md).

Rough effort: S = hours, M = a day or two, L = several days.

## NOW — current batch, in order

Status (2026-10-23): all items below are implemented, build and pass unit tests (28), except
J8 (delete `criclips/` after a real nets session). Still to verify on a phone: nets capture with
the camera, telemetry over a full session, reel title cards in an exported reel. Also added:
assign a player to team squads from the Players tab (player edit screen + Add Player sheet).

### 1. J — Fold CriClips into CricReel as Nets mode (top of the pile)
Retire the separate CriClips app. The capture core is already shared code: `CameraManager`,
`ModelProcessor`, `VideoWriter`, `StumpCalibration` and `RecordingConfiguration` exist in both
projects (`StumpCalibration` is byte-identical), so the work is the nets workflow + UI, not the
engine.

Nets session flow:
- [x] J1 (S) Start a **Nets session** from the home screen (alongside Matches). Pick the
  **net squad** — the players present today — from the player pool or by loading a team's squad.
- [x] J2 (M) **Assign the batter** at the crease; change batter at any time (rotation through the
  squad). Every captured delivery is tagged with the current batter.
- [x] J3 (M) **Bowler tagging is optional**, the user decides per session:
  - *Batter only* — no bowler tags (one bowler, or nobody cares who bowled).
  - *Tag bowlers* — select the bowlers in rotation; one-tap chips to set who is bowling next,
    or auto-advance through the bowler list after each delivery (with a quick correction tap).
- [x] J4 (S) Capture loop reuses the match pipeline (stump calibration, trigger, pre/post
  clip, cooldown, pause button, keep-awake). No scoring sheet — clips save straight to the
  session with a beep (also gives us B1 for free).
- [x] J5 (M) **Review**: per session, filter clips by batter / bowler; swipe through with the
  existing replay player (slow motion 0.5× / 0.25×), share, save to Photos, delete
  (port the useful parts of CriClips' `ClipsView`: multi-select, save-to-Photos, share).
- [x] J6 (S) Data model: `NetSession` (date, venue?, squad, bowlerTagging on/off) →
  `NetDelivery` (timestamp, batterID, bowlerID?, clipFilename). Kept separate from match
  `Delivery` so match stats/journeys are untouched.
- [x] J7 (S) Move CriClips' **model parity check** (`TestFramesView`, Python reference scores)
  into a *Developer* section of CricReel Settings — it's our guard on train/deploy parity.
- [ ] J8 (S) Delete `criclips/` once nets mode has been used for a real session on device.
- Open: per-ball quick tags in nets (e.g. "beaten / edged / middled") — later if wanted.

### 2. K — Session telemetry: temperature, battery, usage (dev mode) — NEW
Log how the phone behaves over a real match / nets session, export it, and analyse it here.
- [x] K1 (M) Sampler during Score Live and Nets (every ~10 s, plus on events): session type,
  elapsed time, battery level, charging state, Low Power Mode, `ProcessInfo.thermalState`,
  screen brightness, camera on/off, CNN on/off, capture resolution/fps, frames captured,
  inferences run, triggers, clips saved/discarded, cooldown/pause state, app CPU % and memory
  (`task_info`).
- [x] K2 (S) Event log: trigger, clip saved, clip discarded, cooldown start/end, manual pause,
  thermal-state change, low-battery, app background/foreground.
- [x] K3 (S) Per-session CSV/JSONL saved in Documents; export via share sheet (AirDrop to the Mac)
  and list past sessions in Settings → Developer.
- [x] K4 (S) Enable Finder/Files access to the app's Documents (`UIFileSharingEnabled` +
  `LSSupportsOpeningDocumentsInPlace`) so clips, reels and logs can be pulled off the phone in
  bulk. Note: **not enabled today** in either app — the only way out now is per-clip share.
- Limits to know: iOS gives **no temperature in °C and no power in watts** to apps. We get the
  4-level thermal state (nominal / fair / serious / critical) and battery % at 1 % steps, so drain
  is measured as %/hour over long sessions (test unplugged, ≥ 30 min). Optional extra: MetricKit
  daily payloads (CPU/GPU time, display, energy-related aggregates).
- Feeds G2 later (throttle the model when hot).

### 3. C — Faster setup
- [x] C1 (S) Paste a squad list (one name per line or comma-separated, e.g. from WhatsApp) to
  add many players to a team at once.
- [x] C2 (S) Fill reel names automatically as you type: first name for players (≤ 8–12),
  initials for teams (≤ 6), still editable. Logic exists in `TeamListView.reelName(for:)`.
- [x] C3 (S) Add a new player directly from the lineup picker / team edit screen.
- [x] C4 (S) Remember the last match format (overs, players, extras, bowler quotas) as defaults.
- [x] C5 (S) "Rematch" on a finished match: copies teams, lineups and format into a new match.

### 4. H — Club-cricket rules and corrections
- [x] H5 (S) Enforce "Min bowlers" when picking the next bowler (saved today, not enforced in
  `MatchScoring.eligibleBowlers`).
- [x] H1 (S) Retired hurt (not out, can return) and retired out.
- [x] H4 (S) Change a batter mid-over (injury, wrong batter entered).
- [x] H2 (M) Last-man-stands option.
- [x] H3 (L) Edit any past ball, not just undo the last one.

### 5. F — Sharing
- [x] F1 (S) Share the scorecard as text or an image (for WhatsApp groups).
- [x] F4 (S) Option to save reels to Photos automatically.
- [x] F2 (M) Reel opening card (teams, date, venue) and closing result card, with the app logo.
- [x] F3 (M) Per-player reels from Journeys ("all my boundaries / wickets").

### 6. L — Fix tags afterwards + Google Drive storage — NEW (2026-12)
Status: implemented, not yet built or run on a device (written without Xcode).
- [x] L1 (S) Re-tag nets clips after capture: batter and/or bowler for one clip, a
  multi-selection, or "from this ball on"; add a missing player from the same sheet
  (`NetsTagSheet.swift`).
- [x] L2 (M) One app folder in Drive (`drive.file` scope: the app sees only what it made):
  `CricReel/Matches/<date A v B>/` (match.json, scorecard.txt, every ball clip) and
  `CricReel/Nets/<date>/<batter>_<bowler>_<id>.mp4`. Root shared "anyone with the link:
  viewer"; the uploader owns everything. Layout in `CloudStore.swift` (unit-tested).
- [x] L3 (M) Google Drive without SDK (`GoogleDriveStore.swift`): OAuth PKCE, built-in client
  ID (Info.plist) so users only tap *Connect Google Drive*.
- [x] L4 (M) `CloudSync`: uploads after capture, renames on re-tag / player rename, re-uploads
  match data when it changes, trashes deleted clips / sessions / matches and clips of undone
  balls; Wi‑Fi only option; per-clip status in nets sessions.
- [x] L6 (M) Tag mode (`NetsTagModeView.swift`): batters left, clip in the middle (swipe
  up/down = next/previous), bowlers right; "No batter" / "No bowler" always offered;
  untagged-only filter, auto-next, slow motion. "End & Tag Clips" from the capture menu.
- [x] L7 (S) Edit the squad any time (`NetSquadEditor.swift`): add, replace (tags move to the
  new player), remove (tags become none), choose who bowls. Capture can run with
  "No batter (tag later)". Drive names use No-Batter / No-Bowler.
- [ ] L5 Developer: create the Google client ID once (README → Google Drive) and put it in
  Info.plist. Then verify on device: connect, upload, re-tag → rename, match folder contents,
  view link opens signed out.
- Later: free phone space by removing local copies of uploaded clips; background `URLSession`
  uploads; per-clip status for match balls; other providers behind `CloudStore`.

## LATER — next iterations

### Two-phone setup + never lose a delivery (one project)
These belong together: once the camera phone is separate from the scoring phone, the camera
phone can record continuously and nothing is dropped while a ball is being scored.
- [ ] B2 (L) Second phone as remote score pad (MultipeerConnectivity) or Apple Watch; camera phone
  stays on the tripod.
- [ ] A1 (M) Keep detecting while a ball is being scored; queue unscored clips ("2 balls to
  score") instead of dropping them (today: camera stops while the entry sheet is open —
  `ScoringView.shouldCapture` — and `handleClipSaved` drops a clip that arrives meanwhile).
- [ ] A2 (S) "Clip that" button for deliveries the model misses (saves the ring buffer via
  `VideoWriter.triggerRecording()`).
- [ ] B1 (S) Beep + vibration on capture (arrives early via nets mode, J4).

### I — Use scoring to improve the model
Deferred: while it's one phone in dev mode, videos can be pulled off manually (K4 makes this
bulk). Revisit when misses become frequent.
- [ ] I1 (M) Export labelled clips: scored clips = positives, discarded = false triggers, hand-added
  balls = misses (keep the pre-trigger buffer for those); include the stump box, in a form
  `stump_training_set.py` can take.
- Model ideas parked from the 2026-10 discussion: person-centric pipeline (track people →
  per-track crop + pose features → small temporal head); train on the labelled release frame as
  dense targets; non-bowler tracks as free hard negatives; SAM 3 for track annotation; measure
  per-delivery recall at a fixed false-triggers-per-over budget.

### M — Ball path and speed (planned 2026-12-20)
Track the ball from release to first impact (bat, pad, stumps) on the phone after each clip, and
estimate release speed from a physical fit (gravity + drag) anchored on the bounce point. Gives
line, length and replay zoom that follows the real ball as by-products. Full plan, phases and
targets: [ball-tracking-plan.md](ball-tracking-plan.md). Replaces the earlier "240 fps, time over
pitch length" idea; LiDAR stays ruled out (sunlight, sparse sampling, temporal smoothing).
- [ ] Phase 0 (M1–M4): far-stump calibration, lens data per clip, radar ground-truth session.
- [ ] Phase 1 (M5–M7): ball keyframe labelling.
- [ ] Phase 2 (M8–M11): speed from hand labels in Python — go/no-go before any model.
- [ ] Phase 3 (M12–M15): tiny heatmap ball detector + trajectory selection.
- [ ] Phase 4 (M16–M20): on the phone; speed, pitch map, zoom from the path.
- [ ] Phase 5 (M21–M23): people tracking to refine release.

### Not scheduled
- **D. Calibration that doesn't nag** — D1 calibrate once per match ("camera hasn't moved"),
  D2 warn when stumps are too small, D3 zoom in calibration, D4 tilt level.
- **E. Protect users' data** — E1 versioned SwiftData migrations, E2 export/backup, E3 delete a
  match's clips with the match, E4 storage screen. Needed before anyone else uses the app; not
  now (single dev phone).
- **G. Match-day conditions** — G1 sunlight mode, G2 thermal throttling (after K data),
  G3 dim screen on tripod.

---

# History

## Original goal (Phase 0/1)
Build **CricReel**, a NEW standalone iOS app (separate Xcode project) that reuses only the bowling-action trigger + clip-writing core from CriClips. CriClips stays untouched. CricReel adds full local cricket scoring: create matches, teams from a local player pool, score ball-by-ball, auto-link trigger clips to each ball (graceful FP/FN), browse commentary + replay any ball, track per-player journeys, and async end-of-over + on-demand highlight reels. Backend/cloud is Phase 2 (design for scale, don't build yet).

## Confirmed decisions
- **Trigger↔score**: TWO modes + graceful FP/FN handling.
  - Auto mode: trigger fires → clip records → confirm sheet ("was this a ball?"). Confirm → enter outcome, clip links to ball. Reject (FP) → discard clip.
  - Manual mode / FN: scorer adds a ball with NO clip. Can optionally attach/re-record a clip later.
- **Persistence**: SwiftData; bump min deployment target to iOS 17.
- **Rules scope v1 (minimal)**: runs 0–6, wickets, wides only. Byes/no-balls/leg-byes/free-hit EXCLUDED but data model designed to extend.
- **Accounts**: on-device Player/Team profiles only, no auth/login.
- **Highlights**: auto short reel at end of each over + on-demand full-match filtered reel.

## Existing architecture (source to copy FROM — CriClips, do not modify)
- `criclips/CriClips/CameraManager.swift` — AVCaptureSession, frame callbacks.
- `criclips/CriClips/ModelProcessor.swift` — CoreML inference, `evaluateDecision()`, `onTriggerDetected`, `isReadyForTrigger`.
- `criclips/CriClips/VideoWriter.swift` — records clip on trigger; emits `Notification.Name.newClipSaved`.
- `criclips/CriClips/FrameBufferManager.swift` — pre/post-trigger circular buffers.
- `criclips/CriClips/RecordingConfiguration.swift` — recording settings.
- `.mlpackage` model bundle (fastvit_sa12_exp21).

## Phase 0 — Scaffold CricReel + copy trigger/clip core (build first)
- Create NEW Xcode project `CricReel` at repo root: `/home/gurkirt/data/gurkirt_codepad/cricshorts/CricReel/CricReel.xcodeproj` (SwiftUI, min iOS 17). Bundle id `com.cricreel.app` (CONFIRMED). Portrait; camera + photos permissions in Info.plist.
- COPY (trigger + clip only, strip debug): `CameraManager.swift`, `VideoWriter.swift`, `FrameBufferManager.swift`, `RecordingConfiguration.swift`, and the `.mlpackage`.
- COPY + TRIM `ModelProcessor.swift`: keep inference + `onTriggerDetected` + `isReadyForTrigger`/cooldown; REMOVE debug preview-image publishing (`previewImage`/`bigPreviewImage`) and score-bar/test hooks.
- DO NOT copy: `ContentView.swift` gallery/settings/test UI, `TestFramesView`, parity testing, pinch-zoom big-preview.
- New minimal `CricReelApp.swift` entry with SwiftData `.modelContainer` (replaces CriClipsApp).
- Verify a bare camera→trigger→clip-saved loop works before layering scoring.

## Phase 1 — Local scoring (build now)

### A. Data model (SwiftData @Model) — new `ScoringModels.swift`
- `Player`: id, name, photoData?, battingStyle?, bowlingStyle?.
- `Team`: id, name, logoData?, players [Player] (pool/squad).
- `Match`: id, date, venue, teamA, teamB, config, tossWinnerTeamId, tossDecision, status(setup/live/completed), innings [Innings].
- `MatchConfig`: oversPerInnings, playersPerSide, ballsPerOver(6), runsPerWide(default 1), wideIsLegalBall(false).
- `Lineup`: match↔team playing XI (subset of Team.players) + batting order.
- `Innings`: battingTeamId, bowlingTeamId, deliveries [Delivery], order (1/2). Totals derived.
- `Delivery` (ball): overNo, ballNoInOver, strikerId, nonStrikerId, bowlerId, runsOffBat, extraType(none/wide), extraRuns, isWicket, dismissalType, dismissedPlayerId?, isLegalDelivery(Bool), clipFilename?, commentary, highlightTags [wicket/four/six], timestamp.
- Per-player match/career stats = DERIVED by aggregating Delivery rows (no denormalized store in v1).

### B. Scoring engine — new `ScoringEngine.swift` (pure Swift, unit-tested)
- Applies a `Delivery` to innings state; computes: total runs, wickets, legal-ball count, over completion, strike rotation.
- Strike rotation: odd runsOffBat → swap; end of legal over → swap.
- Wide: +runsPerWide to extras, NOT a legal ball (over not advanced), no ball faced, no strike change.
- Wicket: +1 wicket, prompt next batsman (from batting order), striker replaced.
- Over/innings completion detection; innings switch.

### C. Match setup + player pool UI — new `PlayerPoolView.swift`, `TeamSetupView.swift`, `MatchSetupView.swift`
- Manage local player pool (add/edit/delete).
- Build two teams, pick playing XI + batting order.
- Match config form: overs, runs-per-wide, toss winner/decision.

### D. Live scoring screen — new `ScoringView.swift` + `BallConfirmSheet.swift`
- Top: camera preview (reuse CameraManager/ModelProcessor) with Auto/Manual mode toggle.
- Middle: live scorecard (score/wickets/overs, striker*, non-striker, bowler).
- Bottom: score pad (0–6, W, Wide, undo).
- Auto mode: on `newClipSaved` → present `BallConfirmSheet` (thumbnail + "confirm ball / discard(FP)"). Confirm → score pad → save Delivery with clipFilename.
- Manual mode: score pad directly → Delivery with no clip (FN). Optional "attach clip".
- Undo/edit last ball.

### E. Ball-by-ball + playback — new `CommentaryView.swift`
- Reverse-chronological list of deliveries with generated commentary text and clip indicator.
- Tap a ball → play its clip (AVPlayer); balls without clips show "no clip".

### F. Player journey/stats — new `PlayerStatsView.swift`
- Per match: batting (runs, balls, 4s, 6s, SR), bowling (overs, runs conceded, wickets, econ).
- Career aggregate across all local matches (derived).

### G. Highlights — new `HighlightBuilder.swift` (AVFoundation)
- `AVMutableComposition` stitches selected clip files.
- Auto: at end of each over, build reel from that over's highlight-tagged deliveries (wicket/4/6); save + surface to user.
- On-demand: `HighlightsView` with filters (wickets / 4s / 6s / combos, whole match) → build + share via share sheet.

### H. Wiring — `CricReelApp.swift`, new `AppRootView.swift`
- SwiftData `ModelContainer` in `CricReelApp`.
- Root navigation: Matches list → (setup | live scoring | scorecard/commentary | highlights | stats). No standalone clip-recorder screen (that stays in CriClips).

## Phase 2 — Backend & scale (design only, don't build)
- Auth + shared player pool (players discoverable across users/teams).
- Cloud sync of matches/scorecards; live scorecard sharing (read-only link/stream).
- Media storage/CDN for clips + reels; server-side reel rendering.
- Suggested stack: managed BaaS (Supabase/Firebase) for fastest path, or custom API (Postgres + object storage) for control. Defer choice until local model proven.
- Keep SwiftData models mappable to server schema (stable UUIDs on all entities).

## Verification
0. Phase 0: bare camera→trigger→clip-saved loop works in CricReel (no scoring layered yet).
1. Xcode build of CricReel succeeds (iOS 17 target, SwiftData container); runs on iPhone 14 Plus.
2. Unit tests in CricReelTests for `ScoringEngine`: strike rotation on odd runs, no rotation on wide, over-end swap, wide adds runsPerWide & doesn't advance over, wicket flow, undo.
3. Manual: full 2-over match end-to-end in Auto mode; verify each clip links to correct ball.
4. Manual: FP path (discard trigger clip) and FN path (manual ball, no clip) both produce correct score.
5. Manual: end-of-over auto reel plays and contains only that over's 4s/6s/wickets.
6. Manual: on-demand "sixes only" reel + share sheet works.
7. Manual: player stats totals reconcile with scorecard.
8. Manual: camera + model inference stop (verify CPU/no preview updates) when scoring completes or user leaves live scoring; resume on return.

## Resolved from review
- Byes/strike-change: keep simple. `extraType` enum + `runsPerX` config kept extensible (hooks only), NO byes/no-balls in v1.
- iOS 17 bump approved; must run on iPhone 14 Plus (iOS 17+, fine).
- Highlight reel rendering runs ASYNC (off scoring path, notify when ready).
- NEW: Pause camera capture + model inference (+ any rendering) on the scoring screen when scoring is done / user leaves live scoring, to save battery/CPU. Resume on return.

### Lifecycle pause (add to Section D + H wiring)
- `ScoringView` owns start/stop of `CameraManager.session` and `ModelProcessor` inference.
- Pause triggers: innings/match marked complete, user navigates away from live scoring, app backgrounded.
- On pause: stop AVCaptureSession, halt frame→model pipeline, cancel/skip in-flight reel renders where safe. Resume on re-entry when scoring still live.


Let's keep it as it now, I have few more things to correct in the App
0. Begining of inning still has a problem, at the beigin of inning we should ask who two are batting then go to bowler selection screen directly. And at the end of inning we should wait user to press finish and still have option to press undo. Once done is pressed we go to main scoring screen there should be only miniscorboard and a button to start next inning where similar to first ininnng we ask who two are starting and who is bowling. 

1. There is bug on out selection in score, new screen open when we press one of out but there is still a dropdown to select the out type and often it is not but is pressed in scoring panel. Add two more out type C&B cuaght and bowled. In case of bowled and c&b only show screen to select next player, and ask for strike only in case of runout or others, otherwise in case of bowled, caught,LBW, HItwicket would always be on strike. Change of over only take effect after strike assignment. 

2. Next over should directly take to screen to select the next bowler, and next bowler can not be the same as bowler who just finished the over so selction list should only contain other bowlers. Also have an option to limit the maximum number of over a bowler can bowl in match creation screen and minmum number of bowlers. So use this info show list of selectable bowlers who still have quote of over left. 

3. 
4. Main score looks much better, if pressed manual then we should now see preview but only switch to switch to auto delevey detection

5. Make the size all three button on main screen of the same size for undo, swap strike, Bowler. Few minor things: swap strike shoel only contain strike not swap as we have icon for swap; and Bowler Icon is Wrong, it is using better icon. Same batter icon being used for bowlers and batter have no Icon. 

6. Row with Current over score looks bit too small, make them bigger a bit dynincmicall, add next row if needed in case bowler is bowling to many extras. Maybe this can go below three buttons so buttons are always in same place. 

7. While creating Team, team should also provide a "Reel Name" which must be at most 6 characters long and same for the player creation but at most 12 characters long. We use Reel names in miniscoreboard and reels. 

8. Ball-by-ball looks good. At the end of each over there should a summary like runs/wickets in over scoree of current team in bigger letters and next rwo with required runs or empty with CRR, and RRR if second inning. 

9. Issue in overlay, in highlight we are pasting text on previous text. Also make use of reel name of Team and Players. Show each team score like in miniscoreboard in first line, second line deleivery number and who to whom, next line outcome runs or wicket type. Third line should be number and only type of out, do not add OUT for wicket just the Dismissal type. Maybe we can use more contrast in overlay white is mixing with background which is bright sometimes green or brown or blue for sky. 
 
Status (2026-10-23): items 0–9 above appear implemented in the current code, except that
"Min bowlers" is saved with the match but `MatchScoring.eligibleBowlers` doesn't enforce it (H5 in the roadmap).
