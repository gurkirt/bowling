"""phone_manifest.py - One row per clip from a CricReel phone export.

A phone export is a folder pulled from the app's container (see docs/detection-data.md):

    <export>/appsupport/default.store[-wal,-shm]   SwiftData (SQLite) database
    <export>/Documents/criclip_*.mp4               clips
    <export>/Documents/criclip_*.json              ClipMeta: trigger time, stump box, capture
                                                   settings, model scores (newer clips)
    <export>/Documents/Telemetry/<session>/        events.csv, samples.csv, summary.json

Labels (nets): a clip is a false trigger (fp) when it misses a tag its session uses: no batter
in a session where batters are tagged, or no bowler where bowlers are tagged (the session
setting, or any clip with a bowler). The scorer leaves those untagged on purpose. A session
with neither tag on any clip is "unknown" (never tagged). Match clips are kept only for real
balls (discards were deleted), so they are tp.

    python analysis/phone_manifest.py phone_data/2026-12-20 -o phone_exports/2026-12-20/manifest.csv
"""
import argparse
import csv
import datetime as dt
import json
import os
import shutil
import sqlite3
import tempfile
import uuid

APPLE_EPOCH = dt.datetime(2001, 1, 1, tzinfo=dt.timezone.utc)


def apple_time(seconds):
    return (APPLE_EPOCH + dt.timedelta(seconds=seconds)).isoformat() if seconds is not None else ""


def uid(blob):
    return str(uuid.UUID(bytes=bytes(blob))) if blob else ""


def open_store(export):
    """Copy the store (and its WAL) so reading never modifies the export."""
    tmp = tempfile.mkdtemp()
    src = os.path.join(export, "appsupport")
    for name in os.listdir(src):
        if name.startswith("default.store"):
            shutil.copy(os.path.join(src, name), tmp)
    return sqlite3.connect(os.path.join(tmp, "default.store"))


def clip_meta(docs, filename):
    if not filename:
        return {}
    path = os.path.join(docs, os.path.splitext(filename)[0] + ".json")
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", help="phone export folder (has appsupport/ and Documents/)")
    ap.add_argument("-o", "--out", required=True, help="CSV to write")
    args = ap.parse_args()

    db = open_store(args.export)
    docs = os.path.join(args.export, "Documents")
    players = {uid(r[0]): r[1] for r in db.execute("select ZID, ZNAME from ZPLAYER")}
    name = lambda pid: players.get(pid, "?") if pid else ""

    rows = []
    sessions = {r[0]: r for r in db.execute(
        "select Z_PK, ZID, ZNAME, ZVENUE, ZDATE, ZTAGSBOWLERS, ZCAPTURESETTINGSDATA from ZNETSESSION")}
    for pk, sid, sname, venue, sdate, tags_bowlers, settings in sessions.values():
        settings = json.loads(settings) if settings else {}
        # Each role counts only in a session where it was tagged: 2026-10-25 had bowlers
        # but no batter on purpose. A session with neither says nothing (unknown).
        batters_tagged = db.execute(
            "select count(*) from ZNETDELIVERY where ZSESSION = ? and ZBATTERID is not null", (pk,)).fetchone()[0] > 0
        # Bowlers count when the session tags them, or when anyone tagged a bowler in it
        # anyway (2026-12-20 was set to batter-only but bowlers were tagged).
        bowlers_tagged = bool(tags_bowlers) or db.execute(
            "select count(*) from ZNETDELIVERY where ZSESSION = ? and ZBOWLERID is not null", (pk,)).fetchone()[0] > 0
        for seq, ts, clip, batter, bowler, did, cloud_name in db.execute(
                "select ZSEQUENCE, ZTIMESTAMP, ZCLIPFILENAME, ZBATTERID, ZBOWLERID, ZID, ZCLOUDFILENAME "
                "from ZNETDELIVERY where ZSESSION = ? order by ZSEQUENCE", (pk,)):
            b, w = uid(batter), uid(bowler)
            fp = (batters_tagged and not b) or (bowlers_tagged and not w)
            tagged = batters_tagged or bowlers_tagged
            meta = clip_meta(docs, clip)
            cap = meta.get("capture") or settings
            box = meta.get("stumpBox") or {}
            rows.append({
                "kind": "nets", "session_id": uid(sid), "session": sname or "", "venue": venue or "",
                "session_date": apple_time(sdate), "tags_bowlers": int(bowlers_tagged),
                "delivery_id": uid(did), "sequence": seq, "timestamp": apple_time(ts),
                "clip": clip or "", "clip_on_phone": int(bool(clip) and os.path.exists(os.path.join(docs, clip))),
                "batter": name(b), "bowler": name(w),
                "label": ("fp" if fp else "tp") if tagged else "unknown",
                "resolution": cap.get("resolution", ""), "frame_rate": cap.get("frameRate", ""),
                "pre_trigger": cap.get("preTrigger", ""), "post_trigger": cap.get("postTrigger", ""),
                "trigger_time": meta.get("triggerTime", ""),
                "stump_cx": box.get("centreX", ""), "stump_base": box.get("baseY", ""),
                "stump_h": box.get("height", ""), "has_scores": int(bool(meta.get("scores"))),
                "cloud_name": cloud_name or "",
            })

    matches = {r[0]: r for r in db.execute("select Z_PK, ZID, ZTEAMANAME, ZTEAMBNAME, ZDATE, ZVENUE from ZMATCH")}
    for ipk, mpk, order in db.execute("select Z_PK, ZMATCH, ZORDER from ZINNINGS"):
        m = matches.get(mpk)
        if not m:
            continue
        for seq, ts, clip, striker, bowler, did, over, ball in db.execute(
                "select ZSEQUENCE, ZTIMESTAMP, ZCLIPFILENAME, ZSTRIKERID, ZBOWLERID, ZID, ZOVERNUMBER, ZBALLINOVER "
                "from ZDELIVERY where ZINNINGS = ? and ZCLIPFILENAME is not null order by ZSEQUENCE", (ipk,)):
            meta = clip_meta(docs, clip)
            cap = meta.get("capture") or {}
            box = meta.get("stumpBox") or {}
            rows.append({
                "kind": "match", "session_id": uid(m[1]), "session": f"{m[2]} v {m[3]}", "venue": m[5] or "",
                "session_date": apple_time(m[4]), "tags_bowlers": 1,
                "delivery_id": uid(did), "sequence": f"{order + 1}-{over}.{ball}", "timestamp": apple_time(ts),
                "clip": clip, "clip_on_phone": int(os.path.exists(os.path.join(docs, clip))),
                "batter": name(uid(striker)), "bowler": name(uid(bowler)), "label": "tp",
                "resolution": cap.get("resolution", ""), "frame_rate": cap.get("frameRate", ""),
                "pre_trigger": cap.get("preTrigger", ""), "post_trigger": cap.get("postTrigger", ""),
                "trigger_time": meta.get("triggerTime", ""),
                "stump_cx": box.get("centreX", ""), "stump_base": box.get("baseY", ""),
                "stump_h": box.get("height", ""), "has_scores": int(bool(meta.get("scores"))),
                "cloud_name": "",
            })

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    by = {}
    for r in rows:
        k = (r["kind"], r["session"] or r["session_date"][:10], r["resolution"], r["frame_rate"])
        tp, fp = by.get(k, (0, 0))
        by[k] = (tp + (r["label"] == "tp"), fp + (r["label"] == "fp"))
    unknown = sum(r["label"] == "unknown" for r in rows)
    print(f"{len(rows)} clips -> {args.out} ({unknown} in sessions never tagged: label unknown)")
    for k, (tp, fp) in sorted(by.items(), key=lambda x: x[0][1]):
        print(f"  {k[0]:5} {k[1][:34]:34} {k[2]:9} {k[3]:6} tp {tp:4}  fp {fp:3}")


if __name__ == "__main__":
    main()
