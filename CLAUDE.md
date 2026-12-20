# CLAUDE.md

Context for Claude sessions in this repo, on the Mac (iOS app) or the Linux GPU machine
(data and training).

## What this is

- **The project.** CricShorts / **CricReel**: a phone on a tripod behind the bowler's-end stumps. An on-device classifier spots each delivery and the iOS app cuts a clip of it, for match scoring, nets sessions and highlights.
- **Python side** (labelling, SAM 3 auto-labelling, training-data builders, training, export to CoreML): see [README.md](README.md).
- **iOS app** (SwiftUI, SwiftData, AVFoundation, CoreML): `CricReel/`. See [CricReel/README.md](CricReel/README.md).

## Read first

- [docs/cricreel-design.md](docs/cricreel-design.md): how the app works, part by part, with file names.
- [docs/detection-data.md](docs/detection-data.md): phone data exports, the clip manifest and its label rule, findings so far (overheating at 4K60, near-misses, trigger vs release), and next steps for retraining.
- [docs/plan.md](docs/plan.md): roadmap and history.
- [docs/deployment-plan.md](docs/deployment-plan.md): own servers (Supabase, Cloudflare R2, Worker), web and Android viewer, upload safety, costs.
- [docs/ball-tracking-plan.md](docs/ball-tracking-plan.md): ball path and release speed.

## Data

- **Training videos and labels:** `videos/*.json` (labels; the videos themselves are not in git), `labels/`, `val_videos/`.
- **Phone exports:** `phone_data/<date>/`, not in git (clips, SwiftData store, ClipMeta, telemetry). Copy them over with rsync. A small extract is in git: `phone_exports/<date>/` (manifest.csv, telemetry).
- **Clip labels for nets:** a clip missing a tag its session uses (batter where batters are tagged, bowler where bowlers are tagged) is a false trigger (`fp`). Details in docs/detection-data.md.

## Decisions to respect

- **Ball tracking:** release to first impact only (bat, pad or stumps), to estimate release speed. It must run on the iPhone (processing after the clip is fine). No tracking after impact.
- **Model input:** two stump-anchored crops, 160×256 each, the right one mirrored (`stump_crops.py`, `StumpCrops` in the app). The stump box comes from a one-time calibration in the app.
- **Recording:** 1080p60 is the reliable setting on an iPhone 14. 4K60 overheats within minutes; the app now steps down when hot.
- **Storage:** Google Drive is temporary; the plan is the app's own servers (docs/deployment-plan.md).

## Working conventions

- **Branches.** iOS work goes on the `ui-redesign` branch, which is then fast-forwarded into local `main`. **Ask before pushing to GitHub.**
- **Commit messages** end with the `Co-Authored-By` line given in the session's instructions.
- **Stashes.** Leave the old stash `stash@{0}: WIP on main: 2cbb7ac …` alone. Check `git status` before any stash or pop.
- **Building and testing the app** (Mac, from `CricReel/`):

  ```
  xcodebuild -project CricReel.xcodeproj -scheme CricReel \
    -destination "platform=iOS Simulator,name=iPhone 15 Pro" test
  ```

  New Swift files must be added to `CricReel.xcodeproj/project.pbxproj` by hand: the project doesn't use synchronised folders.
- **The user's style:** they test on a real iPhone at nets and report by voice or short notes. Explain plainly, and say what was verified and what wasn't.
