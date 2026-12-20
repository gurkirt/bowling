# Plan: ball path and speed (M)

Track the ball from the bowler's hand to the first thing it hits, and estimate its speed
from that path. Everything runs on the phone. Roadmap entry: [plan.md](plan.md), section M.

Effort: S = hours, M = a day or two, L = several days.

## Scope

**In scope**
- The ball's path from release to first impact (bat, pad, stumps, or the keeper for a leave).
- **Release speed** in km/h: the number broadcasts quote.
- As by-products: release, bounce and impact times; the bounce point in metres (length and line);
  replay zoom that follows the real ball.

**Out of scope**
- Anything after impact: the shot's direction, edges, catches.
- Live speed on the preview. The pass runs on the phone right after the clip is written.
- Speed from clips that weren't shot with CricReel. The YouTube clips in `videos/` have no
  calibration. They are still useful for training the ball detector.

**Why after the clip and not live.** A delivery is 0.5–0.9 s of flight, about 30–55 frames at
60 fps. Processing the finished clip during the 2 s cooldown is quick, and it can look both
forward and backward in time. That makes it much more robust than tracking frame by frame. A live
version can come later from the same parts.

## Facts the design rests on

| Fact | Value | Consequence |
|---|---|---|
| Ball diameter | 72 mm ≈ 0.10 stump heights | The stump box gives the expected ball size in pixels |
| Ball at the far end, iPhone wide, 4K | ~9 px (~4–5 px at 1080p) | Never shrink the whole frame: work in full-resolution crops |
| Blur at 1/1000 s, 130 km/h | 3.6 cm, about half a ball | The ball is a compact blob |
| Travel per frame at 60 fps | ~0.6 m, more than the ball's size | Three stacked frames separate the ball from static clutter |
| Camera | static tripod | Frame differencing is almost free |
| Drag on a cricket ball | k = ½ρ·Cd·A/m ≈ 0.007 /m (ρ=1.2, Cd≈0.45, m=0.16 kg) | ~9 m/s² at 130 km/h, about as large as gravity. It must be in the model |
| Average vs release speed | average ≈ 10–15 % below release | Distance over time under-reads; fit the path |
| Pitch | stumps 20.12 m apart, popping creases 17.68 m apart, stumps 0.711 m tall, 0.2286 m wide | Fixed sizes for calibration |

The drag and average-speed numbers are estimates. The radar session (M3) measures them.

## Pipeline

```
clip + ClipMeta (both stump boxes, lens data per frame, capture timestamps)
  │
  ├─▶ camera pose from the stumps (and crease taps) ─── once per session
  │
  ├─▶ ball candidates: a band from the bowler's side to the far stumps
  │     full-resolution crops along the band → tiny 3-frame heatmap model → top-k points per frame
  │
  ├─▶ trajectory selection: RANSAC / best path over the candidates
  │     → release…bounce…impact segment; drops fielders, the bowler's hand, birds
  │
  └─▶ physical fit (gravity + drag) of the pre-bounce segment
        bounce point held to the ground plane, release near the bowler
        → release speed, bounce (x, y) in metres, timings
```

Coordinates: origin at the base of the bowler's-end middle stump; x down the pitch toward the
batter, y sideways (positive toward off side for a right-hander), z up.

---

## Phase 0: capture what the geometry needs (app)

- [ ] **M1 (M) Far-stump calibration.** A second stump box on the batter's-end stumps, in the same
  calibration screen. Save it in `StumpBox`/UserDefaults and in `ClipMeta` next to the near box.
  Optional extra: tap the four popping-crease corners for a tighter pitch plane.
- [ ] **M2 (S) Lens data per clip.** Turn on `isCameraIntrinsicMatrixDeliveryEnabled` on the video
  connection. Store the matrix (and the zoom factor) in `ClipMeta`. Set video stabilization
  explicitly to `.off`: stabilization moves the image differently every frame, which breaks the
  geometry.
- [ ] **M3 (S) Radar ground truth.** One nets session with a consumer radar gun (Pocket Radar or
  Bushnell) beside the camera, behind the bowler. Write each delivery's reading into nets tags or a
  CSV. Aim for ≥ 50 deliveries across pace and spin. This is the yardstick for every accuracy claim.
- [ ] **M4 (S) Frame-rate test.** In the same session, record some overs at 4K60 and some at 4K120
  (if the phone supports it), to see whether the extra timing precision is worth the power and
  storage.

**Done when:** clips from a session carry both stump boxes, lens data and radar speeds.

## Phase 1: ball labels

- [ ] **M5 (M) Ball keyframe mode in `labeling/video_labeler.py`.** For each delivery, click the
  ball at 4–6 keyframes (first frame it's clearly out of the hand, mid-flight, bounce, just before
  impact). Also mark the bounce frame and the impact frame.
- [ ] **M6 (S) Fill in every frame.** Interpolate between the keyframes, then snap each point to
  the nearest blob in the 3-frame difference, within one ball diameter. Write a per-frame ball
  track to a sidecar `*.ball.json` and flag frames where the snap failed.
- [ ] **M7 (S) Label.** About 100 own-camera deliveries (Phase 0 clips plus existing CricReel
  clips), and about 200 from `videos/` for detector training only. Hold out the radar session
  for evaluation.

**Done when:** every labelled delivery has a ball point per frame from release to impact, checked
by eye in an overlay video.

## Phase 2: is the geometry good enough? (Python, no model yet)

This phase runs on the hand labels, so it measures the speed method alone, without detection
errors. If it can't get close to the radar, stop here and rethink before training anything.

- [ ] **M8 (M) Camera pose.** Use the lens data plus the known 3D positions of points on both
  stump boxes (base centre, top centre, base edges) to solve for where the camera is and how it
  points (PnP). Add the crease taps if present. Check: draw the creases, the return creases and
  the stumps back onto the frame; error should be ≲ 2 px at 4K.
- [ ] **M9 (S) v1: distance over time.** Release-to-crease time with sub-frame times from a
  smooth curve through the track, over the crease distance. Fast and crude; a baseline only.
- [ ] **M10 (M) v2: physical fit.**
  - Model: dv/dt = g − k|v|v. Unknowns: start position and velocity (6), with k fixed at first.
  - Minimise the pixel distance between the projected path and the labelled points over the
    pre-bounce frames (Levenberg–Marquardt, `scipy.optimize.least_squares`).
  - Soft priors: at the bounce frame, height = ball radius; release height 1.8–2.5 m; release
    within about 1 m of the bowler's popping crease.
  - Release speed = speed when the fitted path crosses the release point.
  - Full tosses and yorkers: no clean bounce, so anchor the end of the path at the batter's
    crease instead.
  - Optional check: fit the post-bounce segment as well; its start is the bounce point.
- [ ] **M11 (S) Error study.** Compare v1 and v2 with the radar. Tune k on half the deliveries and
  test on the other half. Report median and 90th-percentile error, split by pace and spin, by
  60 vs 120 fps, and by how much the calibration is off (repeat with the stump boxes jittered by
  ±2 px).

**Done when:** v2's median error is ≤ 3 km/h and 90 % are within 6 km/h on the held-out
deliveries. These targets are a proposal; adjust them once the first numbers are in.

## Phase 3: ball detector

- [ ] **M12 (S) Baseline without learning.** Three-frame differencing inside the band, filtered by
  blob size (from the stump scale) and shape. Measure recall and false positives per frame against
  the labels. This also gives a fallback if the model misses frames.
- [ ] **M13 (L) Tiny heatmap model.**
  - Input: three consecutive full-resolution crops (128–192 px), plus a difference channel.
  - Output: a heatmap of the ball's position.
  - Size: a mini U-Net under 1M parameters, to fit the Neural Engine at 1–2 ms per crop.
  - Training data: Phase 1 labels plus **synthetic deliveries**: ball sprites pasted along
    physical paths into real background clips, at the right size and blur, including hard cases
    (in front of white pads, a white sight-screen, the bowler's shirt).
  - Targets: recall ≥ 95 % of in-flight frames within half a ball diameter; ≤ 1 false positive
    per delivery after trajectory selection.
- [ ] **M14 (M) Trajectory selection.** Keep the top-k candidates per frame. Find the most
  consistent path: RANSAC on curved segments with one bounce, or a best-path search with a motion
  cost. End the path at the first sudden change of direction near the batter (impact). Output the
  frame-by-frame track plus release, bounce and impact frames.
- [ ] **M15 (S) End to end in Python.** Detector → selection → v2 fit on the radar session.
  Compare with Phase 2: the gap is the cost of detection errors.

**Done when:** the full Python pipeline on the held-out radar deliveries is within 1 km/h of the
Phase 2 numbers.

## Phase 4: on the phone

- [ ] **M16 (M) Export the heatmap model** to CoreML (as in [export_coreml.md](export_coreml.md)),
  with a parity check in Settings → Developer like the action model's.
- [ ] **M17 (L) Post-clip pass in Swift.**
  - Read the clip's frames around the trigger with `AVAssetReader`.
  - Cut crops along the band; run the model in batches.
  - Selection and fit: a small Levenberg–Marquardt with Accelerate. About 6 unknowns and
    30 points, well under a millisecond.
  - Run it on a background queue during the cooldown, and never on the camera thread.
  - Record the time it takes and the battery cost in telemetry.
- [ ] **M18 (S) Store the results.** Speed, release/bounce/impact times, bounce (x, y) and the
  track in `ClipMeta`. Copy the speed onto `Delivery` / `NetDelivery`. A confidence flag hides
  doubtful speeds instead of showing a wrong number.
- [ ] **M19 (M) Show it.**
  - Speed on the clip caption and in ball-by-ball.
  - Fastest ball and average speed per bowler in journeys and nets review.
  - A pitch map of bounce points (line and length) per bowler.
- [ ] **M20 (M) Zoom from the real path.** `ZoomPlan` keys taken from the track instead of the
  fixed timings, falling back to today's plan when there is no track.

**Done when:** a nets session on the phone shows speeds within the Phase 3 accuracy of the radar,
with no dropped frames or extra thermal trouble in telemetry.

## Phase 5: people (refines the release point)

The v2 fit only needs a rough release prior, so this comes last.

- [ ] **M21 (M) Small person detector** trained on the SAM 3 tracks, run every 2–4 frames, with an
  IoU tracker. Assign roles by position relative to the two stump sets: bowler running in,
  non-striker by the near stumps, striker at the far stumps.
- [ ] **M22 (S) Bowler's front foot and hand** at release (track box, or Vision body pose)
  feed tighter release priors into the fit, and give no-ball hints as a side benefit.
- [ ] **M23 (S) Striker's position over time** against the far crease, for "came down the track".

---

## Risks and open questions

- **Calibration error is the biggest risk** to speed accuracy. A few pixels off on the far stumps
  moves the bounce point by tens of centimetres. M11's jitter test measures it; D3 (zoom in
  calibration, from [plan.md](plan.md)) may become a must.
- **Camera height.** A higher tripod sees the pitch at a steeper angle and gives better depth along
  it. Worth noting a recommended height in the setup tips once M11 shows how much it matters.
- **The release is hidden** by the arm and body. The fit doesn't need to see it, but the release
  prior matters; check how much speed changes when the prior moves.
- **Spin bowling** is slower, with more drop and more drift. Check spin separately in M11.
- **Second new ball / colour.** Red, white and pink balls and tennis balls look different. The
  synthetic data should cover each colour used in your matches.
- **Earlier idea in plan.md** (240 fps + time over pitch length): replaced by this plan. 240 fps
  is only available at lower resolutions, where the far-end ball becomes too small.
- **Open:** is `line&length/best_model.mlpackage` related to this, and can it be reused?
