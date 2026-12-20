# Detection data from the phone: what we have and what to do with it

Handoff for analysing CricReel's delivery detection and preparing the next training round
(written 2026-12-20, on the Mac, for a session on the Linux training machine).

Related:
- How the app detects and records: [cricreel-design.md](cricreel-design.md), section 1.
- The training pipeline: [README](../README.md), "Workflow".
- Ball path and speed, a separate track: [ball-tracking-plan.md](ball-tracking-plan.md).

## 1. The data

### Phone export `phone_data/2026-12-20/` — not in git (10.4 GB)

Pulled from the iPhone app container with `xcrun devicectl` (commands in section 5):

```
phone_data/2026-12-20/
  appsupport/default.store[-wal,-shm]   SwiftData (SQLite): sessions, deliveries, players, matches
  Documents/criclip_*.mp4               810 clips (portrait, 1080×1920 or 2160×3840)
  Documents/criclip_*.json              ClipMeta per clip (see below)
  Documents/Telemetry/<session>/        events.csv, samples.csv, summary.json
  Documents/Highlights/                 stitched reels (ignore)
```

To copy it to the Linux machine (about 10 GB):

```
rsync -av --progress /Users/gurkirt/bowling/phone_data/ <linux-host>:<repo>/phone_data/
```

### In git `phone_exports/2026-12-20/`

- `manifest.csv`: one row per clip (below).
- `telemetry/`: every telemetry session from the phone (small CSVs).

Regenerate the manifest with:

```
python analysis/phone_manifest.py phone_data/2026-12-20 -o phone_exports/2026-12-20/manifest.csv
```

### Manifest columns

| Column | Meaning |
|---|---|
| `kind` | `nets` or `match` |
| `session_id`, `session`, `venue`, `session_date` | Nets session or match |
| `tags_bowlers` | 1 if bowlers are tagged in the session (setting on, or any clip has a bowler) |
| `delivery_id`, `sequence`, `timestamp` | The ball (match: `innings-over.ball`) |
| `clip`, `clip_on_phone` | `criclip_<date>_<time>.mp4` in `Documents/`, and whether the file is there |
| `batter`, `bowler` | Player names (empty = untagged) |
| `label` | `tp` / `fp` / `unknown` (rule below) |
| `resolution`, `frame_rate`, `pre_trigger`, `post_trigger` | From the clip's ClipMeta, else the session's settings |
| `trigger_time` | Seconds from clip start to the trigger (ClipMeta) |
| `stump_cx`, `stump_base`, `stump_h` | Stump calibration (fractions of the portrait frame) |
| `has_scores` | Clip has a model score trace (app builds from 2026-12-20 on) |
| `cloud_name` | Name of the clip's copy in Google Drive, if uploaded |

### Label rule (the user's convention)

- **Nets.** A clip that misses a tag its session uses is a **false trigger** (`fp`): no batter in a session where batters are tagged, or no bowler where bowlers are tagged. A role counts as tagged when any clip in the session has it (or, for bowlers, the session setting is on). Examples: 2026-12-20 was set to batter-only but bowlers were tagged, so both count; 2026-10-25 had no batter on purpose, so only the bowler counts. The scorer leaves false triggers untagged on purpose. Every other nets clip is a real delivery (`tp`).
- **Sessions with neither tag on any clip** would be `unknown`: their clips are unchecked. There are none in this export.
- **Matches.** Clips are kept only for real balls (false triggers were discarded on the entry sheet), so they are `tp`.
- **Newer app builds** keep false triggers under `Documents/Training/not_ball/` ("Not a ball") instead of deleting them. Reviewed near-misses go to `Training/missed_ball/` (real balls the model missed) and `Training/near_miss/`. The 2026-12-20 export predates that build, so it has none.

### ClipMeta (`criclip_*.json`)

```json
{ "triggerTime": 1.5,
  "stumpBox": { "centreX": 0.49, "baseY": 0.82, "height": 0.17, "widthOverHeight": 0.38 },
  "capture": { "resolution": "4K UHD", "frameRate": "60 fps", "preTrigger": 1.5, "postTrigger": 3,
               "scoreThreshold": 0.4, "windowSize": 8, "requiredActionCount": 4, "model": "fastvit_sa12_s04", ... },
  "scores": [ { "t": 0.212, "score": 0.03 }, ... ] }
```

- **stumpBox.** Fractions of the portrait frame: `centreX` and `baseY` (bottom of the stumps), `height` (fraction of the frame height), and `widthOverHeight`. The model's two crops are cut from it with the same geometry as `stump_crops.py` (`StumpCrops` in the app).
- **scores.** Only on clips recorded by builds from 2026-12-20 onward. Each entry is the model's action score for a frame it scored before the trigger, on the clip's clock.

---

## 2. What we know so far

### The 2026-12-20 nets session

About 290 clips over three telemetry sessions. The camera had to be turned left after the first.

| Telemetry session | Settings | Clips | What happened |
|---|---|---|---|
| 09:59, 28 min | 1080p60 | 4 | After the 4th clip, 11 min with nothing close (best 1 of 8 frames): the camera or calibration was off |
| 10:29, 49 min | 1080p60 | 140 | Thermal nominal throughout, 0 dropped frames, 8 near-misses without a trigger |
| 11:18, 59 min | 4K60 | 149 | "serious" from 3½ min, "critical" for the last 26 min. 54,148 frames dropped (34%); about 30 of 60 fps delivered while hot. 29 near-misses without a trigger, many with peak 0.8–0.9: likely the false negatives |

### Labels in this export

772 clips in total (none `unknown`), from `phone_exports/2026-12-20/manifest.csv`:

| Session | Settings | tp | fp | False-trigger share |
|---|---|---|---|---|
| 2026-11-28 nets | 1080p | 156 | 3 | 2% |
| 2026-12-05 nets | 1080p | 180 | 16 | 8% |
| 2026-12-20 nets | 1080p60 | 136 | 7 | 5% |
| 2026-12-20 nets | 4K60 | 132 | 17 | 11% |
| Match (Maverick Practice) | 1080p | 61 | 0 | (discards were deleted) |
| 2026-10-25 nets | bowlers only | 64 | 0 | 0% |

The 2026-12-20 tags are as the database stood when copied (last written on the phone at 21:28 that
day). At 4K60 the share of false triggers was about twice that at 1080p60, in the same session.

### Near-miss timing

Across four nets sessions, a near-miss (3 of 8 frames, one short of a trigger) either became a
trigger within 0.15 s or never did. The app now uses that: a near-miss with no trigger 0.5 s
later is saved as a "possible missed ball" clip for review.

### Where the stumps sit in the training videos

Measured over 148 phone videos (portrait, 1× lens):

| | p10 | median | p90 |
|---|---|---|---|
| Stump height / frame height | 0.140 | 0.170 | 0.194 |
| Stump centre x / frame width | 0.470 | 0.495 | 0.539 |
| Stump base y / frame height | 0.759 | 0.817 | 0.895 |
| Share of the two crops off-frame | 0.12 | 0.28 | 0.37 |

- **Distance.** About 3 m behind the stumps (roughly 2.6–3.7 m), with the iPhone 14's 1× lens in portrait.
- **In the app.** The calibration screen now gives framing hints from these ranges.

### Trigger vs release (reported by the user)

**Symptom.** In 4K60 clips the trigger often does not line up with the actual release of the ball.
In 1080p60 it mostly does. Zoomed replays (ClipZoom) key on the trigger time, so they look wrong
when it's off.

**How the trigger time is set.** `VideoWriter.triggerRecording` takes the trigger as the newest
frame in its pre-trigger ring at the moment the trigger reaches the writer queue.

**Likely causes, all worse at 4K.** All are untested:
1. **Fewer scored frames.** When hot, the model scored about 13 frames/s instead of up to 30, and a third of the camera frames were dropped. "4 of the last 8 scored frames" therefore completes later after the release: about 0.3 s instead of about 0.13 s.
2. **Slower crops.** Cutting crops from a 4K frame takes longer, so each score arrives later.
3. **Writer backlog.** The writer queue is busier at 4K (frame copies), so the trigger job waits behind frames and the "newest frame" is later still.

**What to do:**
- **Measure.** On a sample of tp clips from each resolution, mark the release frame by hand (`labeling/video_labeler.py`) and compare it with `trigger_time`. That gives the offset and its spread per resolution and frame rate.
- **Candidate fix in the app.** Set the clip's trigger from the score trace, not "now": for example, the capture time of the first winning frame of the triggering window, or of the peak score. Clips from new builds carry the trace (`scores`), so the rule can be chosen offline and checked against the hand-marked releases.

### App changes already made from this data

Build of 2026-12-20, commit `7c8065c`:
- heat guard (4K→1080p when hot);
- inference off the camera thread;
- framing hint while calibrating;
- camera-moved warning;
- "Not a ball" keeps the clip for training;
- near-miss clips with review;
- score trace in ClipMeta.

---

## 3. Next steps on the Linux machine

1. **Copy and check the export.** rsync `phone_data/`, then rerun `analysis/phone_manifest.py`. Once the clips are there, `resolution` and `trigger_time` come from each clip's ClipMeta. Check `label` counts per session and resolution.
2. **Look at the false triggers.** Watch the `fp` clips and sort them into kinds: a run-up with no ball, throw-downs or the keeper returning the ball, someone walking past the stumps, the next net, the batter. Each kind needs a different fix: more negatives, a crop change, or a trigger rule.
3. **Trigger vs release.** Do the measurement described above, split by resolution and frame rate.
4. **False negatives.** Old sessions have only telemetry ("lone near-miss" events, timestamps without clips). From the next session on, `Training/missed_ball/` gives real missed-ball clips.
5. **Training data from phone clips.** Turn the clips into the annotation format of `videos/*.json` (see README, "Annotation format"):
   - **stumps:** from `stumpBox`, so no stump labelling is needed;
   - **deliveries:** for `tp` clips, a `bowling` event around the release (hand-marked, or `trigger_time` ± a margin once its offset is known);
   - **bowler side:** needed to tell positive from negative crops; from the bowler box or a quick per-session side label;
   - **negatives:** `fp` clips are all-negative videos (hard negatives).

   Then run `stump_training_set.py` and retrain, and compare with s04 on held-out sessions using per-delivery recall at a fixed number of false triggers per hour.
6. **Trigger rule.** With score traces from new clips, test rules offline, such as time-based windows or "3 of 8 with peak ≥ 0.75", before changing the app.

---

## 4. Conventions

- **Clip files** are named `criclip_YYYY-MM-DD_HH-MM-SS[_n].mp4`, the same as the training videos from the phone.
- **Coordinates.** Stump fractions are of the portrait frame, origin top-left; `baseY` is the bottom of the stumps.
- **Crop geometry.** In stump heights: `OUTER 2.3`, `INNER 0.1` (the app's s04 model), `ABOVE 3.1`, `BELOW 0.9`. Each crop is 160×256; the right crop is mirrored.

## 5. Pulling data from the phone (Mac with Xcode)

```
DEV=<device id from: xcrun devicectl list devices>
OUT=phone_data/$(date +%F)
xcrun devicectl device copy from --device $DEV --domain-type appDataContainer \
  --domain-identifier com.cricreel.app --source "Library/Application Support" --destination $OUT/appsupport
xcrun devicectl device copy from --device $DEV --domain-type appDataContainer \
  --domain-identifier com.cricreel.app --source Documents --destination $OUT/Documents
```

Use a USB cable if you can: over Wi‑Fi the copy is slow and sometimes resets.
