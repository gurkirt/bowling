# CricReel — deployment plan

How CricReel moves from "everything on one iPhone, with Google Drive" to its own servers.
Written 2026-12-20. Prices were checked online that day and change often: re-check them
before committing to a provider.

Related: [cricreel-design.md](cricreel-design.md) (how the app works today) and
[plan.md](plan.md) (roadmap).

## Goals

- **Free scoring for everyone.** Scores, scorecards and live score links cost almost nothing to host.
- **Videos on our servers, owned by users.** Users own their videos. CricReel stores and shows them with the user's permission. Google Drive stays only as an optional backup of the originals (it costs us nothing).
- **Originals stay on the phone.** 4K or HD 60 fps originals are never uploaded. Only small share copies go online.
- **Android can view.** Recording and the "super user" features (scoring, tagging, nets) stay on iOS. Android, and anyone with a link, can watch and do the simple user things.
- **Keep costs low for at least a year,** with a clear point where paid storage takes over.

---

## 1. Architecture

```
iPhone (records, scores)                      Cloudflare                         Supabase
  SwiftData (offline, as today)                 Worker  api.cricreel.app           Postgres + Auth
  ├─ sync outbox ──── rows ──────────────────────────────────────────────────────▶ (row-level security)
  └─ 540p clip + thumbnail ──▶ upload slot ──▶  checks, then writes ──▶ R2 bucket
                                                serves signed playback links ◀── viewers
Web app cricreel.app (share pages, viewer) ── also on Google Play as a Trusted Web Activity
```

| Part | Choice | Why |
|---|---|---|
| Database and login | **Supabase** (Postgres, Auth, row-level security) | Postgres with login built in: Sign in with Apple, Google and email. Free for the beta; Pro ($25/month) at launch for no pausing and daily backups |
| Video storage | **Cloudflare R2** | $0.015/GB-month, **no download (egress) fees**, which matters for viewers in India. S3-compatible, so moving to Backblaze B2 later is easy |
| Server | **Cloudflare Worker** | Upload checks, signed playback links, share pages. Native R2 access, free tier, $5/month paid plan |
| Web viewer | **Cloudflare Pages** (static site) | Share pages for WhatsApp links, the Android viewer, desktop. Free |
| Push | Firebase Cloud Messaging | Live score alerts on iOS and Android. Free |

What we don't do:

- **No video processing on servers.** The phone encodes the 540p H.264 share copy and the JPEG thumbnail with its hardware encoder.
- **No adaptive streaming (HLS).** 4–8 s clips play as plain MP4.
- **No stitched reels stored.** Reels play as playlists of clips. A reel file is made only when someone exports one, on the phone.
- **Not Fly Volumes for video.** They cost 10× R2 per GB, are billed by provisioned size, are tied to one machine, and charge $0.12/GB for traffic to India. Fly remains a fine alternative for the server if we outgrow Workers.

### Share copies

| | Original (stays on phone) | Share copy (uploaded) |
|---|---|---|
| Size | 4K or 1080p | 960×540 |
| Frame rate | 30 or 60 fps | same as the original |
| Codec | HEVC | H.264 (plays in every browser and on Android) |
| Bitrate | 6–29 Mbps | about 1.2 Mbps |
| One 4–5 s clip | 3–15 MB | about 0.7 MB, plus a thumbnail of about 30 KB |

---

## 2. Costs

The numbers below assume:

- each active recording phone uploads 6 matches or nets sessions a month;
- about 250 clips per session, or about 175 MB of share copies;
- key moments (4s, 6s, wickets) are about 50 clips, or 35 MB;
- each clip is watched about 5 times.

Storage is R2 at $0.015/GB-month.

| Active phones | Free-plan policy | Stored at month 12 | Video bill in month 12 | Video total for year 1 |
|---|---|---|---|---|
| 50 | keep everything | 0.6 TB | $9 | $60 |
| 500 | keep everything | 6.3 TB | $97 | $640 |
| 500 | key moments kept, other clips deleted after 90 days | 2.5 TB | $40 | $356 |
| 5,000 | keep everything | 63 TB | $1,031 | $7,200 |
| 5,000 | key moments kept, other clips deleted after 90 days | 25 TB | $464 | $4,300 |

- **Per match.** One full match online for a year costs about $0.03; its key moments about $0.006.
- **Fixed costs:**
  - Supabase Pro $25/month from launch;
  - Workers $0–5/month;
  - Apple developer $99/year;
  - Google Play $25 once;
  - domains (cricreel.app and cricreel.in) about $30/year.
- **Year one in total:**
  - under $500 for a beta;
  - about $1,000 for 500 active phones;
  - $2,000–8,000 for 5,000 active phones, depending on the free-plan policy.
- **Watch for:**
  - Third-party reports say R2 storage rises to $0.0185/GB in 2027 (+23%), not yet confirmed by Cloudflare.
  - Past roughly 20 TB, Backblaze B2 behind Cloudflare (about $6.95/TB, free downloads through Cloudflare) roughly halves the storage bill.

### Free and paid

| Free | CricReel Plus (about $3/month) |
|---|---|
| Scoring, live score links, scorecards, stats | Everything in Free |
| Key moments online at 540p | Every ball online, 720p, longer retention |
| Originals on the phone; optional Google Drive backup | Club plan later |

- **Store fees.** Apple and Google each take 15% of subscriptions.
- **Purchases on both platforms.** RevenueCat (free at small revenue) keeps one paid status across iOS, Android and the web.
- **Break-even.** One subscriber pays for about 80 full matches stored for a year.

---

## 3. Platforms

| | iOS app | Web app and Android (Play Store wrapper) |
|---|---|---|
| Record, detect, clip | ✓ | — |
| Score a match, nets, tag clips | ✓ | — at first; manual scoring later (see below) |
| Watch matches, clips, key moments, reels | ✓ | ✓ |
| Live scores and push alerts | ✓ | ✓ |
| Sign in, follow teams and players, claim "this player is me" | ✓ | ✓ |
| Report a clip or match | ✓ | ✓ |

- **Android is the web app.** The share pages we need anyway (for WhatsApp links opened without the app) grow into the full viewer. The same site goes on Google Play as a Trusted Web Activity (built with Bubblewrap). One codebase covers Android, desktop and link previews. A native Kotlin app comes only if Android takes off.
- **No cross-platform rewrite.** The iOS app's value is in AVFoundation and CoreML. Flutter or React Native would mean rewriting it.
- **Login.** Sign in with Apple (required on iOS once Google sign-in is offered), Google, and email links. Avoid SMS one-time codes at first: every message costs money.
- **Manual scoring next.** In India nearly every phone is Android. Manual scoring without video on the web or Android is the most valuable step after the viewer. The scoring rules are pure logic (`ScoringEngine`) and would be ported to TypeScript, with the existing unit tests as the reference.

---

## 4. Data and sync

### Tables (first draft, Postgres)

Every row id is the UUID the iPhone already uses, so sync is an upsert by id.

```
profiles        id (= auth user), display_name, plan (free|plus), trust (new|trusted), created_at
players         id, owner_id, name, claimed_by (profile, nullable)
teams           id, owner_id, name
team_players    team_id, player_id
matches         id, owner_id, team_a, team_b, format (jsonb), status, toss (jsonb),
                visibility (private|link|public), share_slug (random), started_at, updated_at
match_members   match_id, profile_id, role (scorer|viewer)
innings         id, match_id, number, batting_team, updated_at
deliveries      id, innings_id, seq, striker, non_striker, bowler, runs_off_bat, extra_type,
                extra_runs, wicket (jsonb), striker_after, non_striker_after, highlight,
                updated_at, deleted
net_sessions    id, owner_id, date, venue, name, visibility, share_slug, updated_at, deleted
net_deliveries  id, session_id, batter, bowler, recorded_at, updated_at, deleted
clips           id, owner_id, delivery_id | net_delivery_id, state (pending|live|hidden|deleted),
                r2_key, bytes, duration, width, height, sha256, created_at, expires_at
upload_usage    profile_id, day, clips, bytes
reports         id, clip_id | match_id | session_id, reporter, reason, status, created_at
```

- **Row-level security.** Owners and scorers write their own matches and sessions. Anyone can read a match or session when visibility is `public`, or `link` with its slug. Members can read private ones. Clips follow their match or session.

### Sync from the iPhone

- **Offline first.** SwiftData stays the source while offline. Each change is added to an outbox and pushed when online (Wi‑Fi-only for clips stays a setting).
- **Conflicts.** One scorer per match, so the newest `updated_at` wins. Deletes are flags (`deleted`), so they sync too.
- **Live scores.** Viewers subscribe to their match's deliveries through Supabase Realtime.
- **Reusing today's code.** The cloud-state fields on each clip (`cloudFileID` and friends in `CloudSync`) map onto `clips`. `CloudStore` gets a CricReel server provider alongside Google Drive.

---

## 5. Upload safety (layers 1–5)

Goal: make it useless to upload anything except CricReel clips, using free checks only. We
can't make abuse impossible, but we can make CricReel worthless as a free video host.

### Layer 1 — no blank upload links

- **No keys in the app.** Storage keys live only in the Worker.
- **Upload slots.** The app asks the Worker for a slot for **one clip of one existing ball**:

  ```
  POST /v1/clips/slot  { deliveryId | netDeliveryId, sha256, bytes, duration }   + login token
  ```

  The Worker checks the login token and that the ball exists in a match or session this account scores. It then creates the `clips` row (`pending`) and returns a slot id that is valid for 10 minutes.
- **The upload itself:** `PUT /v1/clips/slot/<id>` with the MP4 body. One slot accepts one file, once.
- **No general upload.** There is no "upload a file" endpoint anywhere.

### Layer 2 — only files shaped like our clips

The Worker reads the upload and its MP4 header before writing to R2. It rejects the file
unless all of these hold:

- at most 2 MB;
- the SHA-256 matches what the slot was opened with;
- the MP4 header shows 4–8 s, 960×540 (either orientation), H.264, 24–60 fps;
- one video track and at most one AAC audio track.

Thumbnails go through the same route: a JPEG of at most 60 KB at 320×180.

### Layer 3 — the genuine app

Uploads come only from iPhones, so this uses Apple App Attest, which is free. It comes
before public launch, not in the first build.

- **Registration.** The app registers an App Attest key, and the Worker verifies it once per install.
- **Per upload.** The app signs the clip's SHA-256 plus its ball id with that key, and the Worker checks the signature.
- **What it achieves.** Scripts and modified apps can't upload, and a file can't be swapped between recording and upload.

### Layer 4 — useless for distribution

- **No public listing.** There is no browse or search of videos. A clip is reachable only through its match or session.
- **Signed, expiring playback.** Playback goes through `GET /v1/v/<clipId>?exp=…&sig=…`. The link is signed by the Worker, valid for 6 hours, and issued only to someone allowed to see the match. Copied links expire, and other sites can't embed the files.
- **Private by default.** Matches and sessions start `private` or `link`. The owner can turn sharing off, which also revokes the slug.

### Layer 5 — limits and trust

- **Login required** to upload.
- **Quotas** fit real cricket and are counted in `upload_usage`:

  | | New account | Trusted account |
  |---|---|---|
  | Clips per match or session | 400 | 400 |
  | Uploads per day | 3 matches or sessions | 10 |
  | Upload size per day | 300 MB | 1 GB |

- **Becoming trusted.** An account becomes trusted after 3 scored matches or sessions with real balls, or by paying.
- **Live only when linked.** A clip goes `live` only while its ball exists and isn't deleted. Deleting the ball hides the clip and later deletes it from R2.

### Moderation (free only)

- **Report button.** Every clip, match and session has one, plus an abuse email address. A report hides the clip at once (`hidden`) until reviewed. Repeat abuse freezes the account.
- **CSAM scanning.** Cloudflare's free CSAM Scanning Tool is turned on for the playback domain.
- **Not now.** No paid nudity or content scanning for now. Revisit if reports show it's needed.

### Legal basics before launch

- Terms: users own their videos and grant CricReel a licence to store and show them as they choose. Using clips to train the detection model is a separate opt-in.
- Privacy policy (also needed for the App Store and Google verification). Clips show identifiable people, often under-18s at nets: India's DPDP Act requires parental consent for children's data, and GDPR and Australia's Privacy Act also apply.
- Host duties: a DMCA agent in the US, reporting any child-abuse material to NCMEC, a grievance officer under India's IT Rules, and notice-and-action under the EU DSA.
- A short check with a lawyer before public launch.

---

## 6. Build order

| Step | What | Done when |
|---|---|---|
| 1 | Supabase project, tables, row-level security, Sign in with Apple, Google and email | Unit tests for the access rules pass |
| 2 | Worker: upload slots, MP4 checks (layers 1–2), quotas (layer 5), signed playback (layer 4) | Wrong-size, wrong-length and unslotted uploads are rejected in tests |
| 3 | iOS: sign-in, sync outbox, 540p H.264 export and thumbnail, upload via slots | A scored match appears in the database with its clips playable |
| 4 | Web app: match and session pages, live score, clips, key moments, reels as playlists, report button | A WhatsApp link opens a live match on an Android phone |
| 5 | Play Store wrapper (Trusted Web Activity) | Published to internal testing |
| 6 | App Attest (layer 3), terms, privacy policy, CSAM tool, abuse email | Before public launch |
| 7 | CricReel Plus through RevenueCat; 90-day expiry of non-key clips on the free plan | Purchase on iOS unlocks Plus on the web |
| 8 | Manual scoring on web and Android | Same results as `ScoringEngineTests` |

### Open decisions

- **Free-plan policy:** keep every ball online for free during the beta, or key moments only from the start.
- **Where Postgres runs:** Supabase Mumbai (nearest to most users) or Singapore.
- **When sharing starts:** whether `link` sharing is allowed before App Attest ships, or only after.

---

## Price sources (checked 2026-12-20)

- Fly.io: https://fly.io/pricing?view=full
- Cloudflare R2: https://upstash.com/kb/cloudflare-r2-pricing-in-2026-storage-operations-and-real-monthly-bills
- R2 2027 change (unconfirmed): https://dev.to/alanwest/cloudflare-r2-price-increase-2027-how-to-estimate-your-bill-backups-pay-most-1gj1
- Supabase: https://fastero.com/blog/supabase-pricing
- Neon: https://justinmckelvey.com/blog/neon-pricing
- Backblaze B2: https://shattered.io/backblaze-pricing-b2-vs-wasabi-r2-s3-gcs-2026/
- Hetzner: https://agentdeals.dev/hetzner-pricing-2026
- Bunny: https://bunny.net/pricing/storage/
