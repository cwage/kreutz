"""How the live watcher did: each alert against what Sungrazer got.

    docker compose run --rm kreutz kreutz.reports 2026-10-01 2026-10-08   # first, to cover the dates
    docker compose run --rm kreutz kreutz.score
    KREUTZ_INSTRUMENT=ccor2 docker compose run --rm kreutz kreutz.score --leads --since 2026-12-01 --until 2026-12-20

For every alert in data/live/log.jsonl (and the older alert files that
predate the log), the matching CCOR-1 report by position, if any has
appeared since, and the earliest Kreutz report from another instrument in
the day before; then our lead or lag in minutes: the report's posting
time minus when the watcher decided. Positive means the watcher was
first. Reports only say someone saw it; whether an other-instrument
report is the same object is for a person to judge.
--leads uses the first actionable decision and ntfy's acceptance time.
It includes silent matches, then lists this camera's Kreutz Potential
Comet reports without a matching alert or shortlist entry in the interval.
Those are reports, possibly duplicates, and can include feed outages.
It also works on a replay with --live-dir. Times are UTC, end exclusive.
"""

import argparse
import json
import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import DATA, audit, comets, live
from .evaluate import amended, matches, point_times, report_points, retracted
from .frames import INSTRUMENT
from .live import LIVE, other_instruments
from .shortlist import all_reports


def alerts():
    seen = set()
    out = []
    confirmed = {}  # alert file name -> when the follow-up confirmed it
    p = LIVE / "log.jsonl"
    if p.exists():
        for ln in open(p):
            r = json.loads(ln)
            if r["kind"] == "confirmed":
                confirmed[r.get("alert", "").rsplit("/", 1)[-1]] = r["decided_utc"]
            if r["kind"] == "alert" or (r["kind"] == "reported" and r.get("alert")):
                out.append(r)
                seen.add(r.get("alert", "").rsplit("/", 1)[-1])
    for r in out:
        r["confirmed_utc"] = confirmed.get(r.get("alert", "").rsplit("/", 1)[-1])
    for f in sorted((LIVE / "alerts").glob("*.json")):
        if f.name in seen or f.name.endswith((".confirmed.json", ".report.json")):
            continue
        d = json.load(open(f))
        track = d["track"] if isinstance(d, dict) else d
        decided = d.get("decided_utc") if isinstance(d, dict) else None
        decided = decided or datetime.fromtimestamp(f.stat().st_mtime, timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds")
        out.append({"kind": "alert", "decided_utc": decided, "first": track[0]["time"],
                    "last": track[-1]["time"], "track": track, "alert": str(f),
                    "x": track[-1]["x"], "y": track[-1]["y"],
                    "vx": track[-1]["vx"], "vy": track[-1]["vy"]})
    return out


def same_arc(a, b):
    """Two reports on this camera agree to 4 px on at least two
    shared frames and don't diverge on any other shared frame."""
    shared = {t: (x, y) for t, x, y in a}
    distances = {t: math.dist((x, y), shared[t]) for t, x, y in b if t in shared}
    return len(distances) >= 2 and max(distances.values()) <= 4


def matching_posts(track, history, reports):
    """Firm matches, including an earlier camera or a correction's
    original report. A coincident report by time alone never sets the clock."""
    times = [datetime.fromisoformat(c["time"]) for c in track]
    dated = [dict(c, t=t) for c, t in zip(track, times)]
    by_id = {r["id"]: r for r in reports}
    points = {r["id"]: (r, pts) for r, pts, _ in report_points(reports, times[-1].date()) if len(pts) >= 2}
    roots = amended(points)
    ids = {rid for rid, (_, pts) in points.items() if matches(dated, pts)}
    # A silent rejection only counts on direct overlap or a match the
    # watcher actually recorded. Avoid extrapolating every streak for hours.
    known = None
    if any(audit.action(r) for r in history):
        known = live.matched_report(track, reports, held=any(r["kind"] == "confirmed" for r in history))
    for k in [known] + [r.get("known") for r in history]:
        if k and k.get("how") in comets.MATCHED and k.get("id"):
            ids.add(k["id"])
    # The original search arc can stop several windows before the
    # confirmation. Its logged endpoint is a measurement, even on older
    # watchers that saved only the search arc in the confirmation file.
    if INSTRUMENT.source == "lasco":
        # leads() has already removed withdrawals from the full archive.
        entries = [r for r in reports if r.get("kind") == "Known Comet Now Entering"]
        for rec in history:
            if rec["kind"] == "confirmed" and rec.get("last") and all(k in rec for k in ("x", "y", "vx", "vy")):
                entry = live.entering_at(utc(rec["last"]), rec["x"], rec["y"], rec["vx"], rec["vy"], entries)
                if entry:
                    ids.add(entry["id"])
    # The watcher names one report. Another observer can post the same
    # arc later, hours before our own first detection (CCOR-2, Dec 17).
    arcs = [points[i][1] for i in ids if i in points]
    ids.update(rid for rid, (_, pts) in points.items() if any(same_arc(pts, arc) for arc in arcs))
    return sorted((by_id[rid] for rid in {roots.get(i, i) for i in ids} if rid in by_id),
                  key=lambda r: r["posted_utc"])


def leads(directory, since, until, reports):
    """Score opportunities, not every link or later upgrade on one object.
    Match after the fact, never feed these results back into detection."""
    gone = retracted(reports)
    reports = [r for r in reports if r["id"] not in gone and r.get("kind") != "Retracting Report"]
    remaining = {r["id"]: r for r in reports if r.get("telescope") == INSTRUMENT.telescope
                 and r.get("group") == "Kreutz" and r.get("kind") == "Potential Comet"
                 and len(r.get("points") or []) >= 2 and since <= utc(r["posted_utc"]) < until}
    histories: dict[str, list] = defaultdict(list)
    for rec in audit.decisions(directory, include_quiet=True):
        if rec.get("alert"):
            histories[audit._stem(rec["alert"])].append(rec)
        elif rec["kind"] == "shortlist":
            histories["shortlist/" + rec["name"]].append(rec)
    groups: dict[str, list] = defaultdict(list)
    found = {}
    reviews = unmatched = 0
    for name, hist in histories.items():
        decisions = [r for r in hist if r["kind"] in ("alert", "shortlist", "reported", "report", "confirmed")
                     and since <= utc(r["decided_utc"]) < until]
        if not decisions:
            continue
        track = hist[0].get("track")
        if not track:
            path = directory / "alerts" / f"{name}.json"
            data = json.loads(path.read_text()) if path.exists() else {}
            track = data.get("track") if isinstance(data, dict) else data
        if not track:
            track = [dict(c, time=c["t"].isoformat()) for c in audit.as_track(hist[0])]
        posts = matching_posts(track, hist, reports)
        for post in posts:
            remaining.pop(post["id"], None)
        match = posts[0] if posts else None
        if not match and not any(audit.action(r) for r in decisions):
            continue
        key = match["id"] if match else name
        found[key] = match
        groups[key].extend(decisions)
        n = sum(audit.action(r) == "review" for r in decisions)
        reviews += n
        if not match:
            unmatched += n
    matched = early = review_only = accepted = with_receipts = 0
    for key, decisions in sorted(groups.items(), key=lambda kv: min(a["decided_utc"] for a in kv[1])):
        first = min(utc(a["decided_utc"]) for a in decisions)
        actions = [r for r in decisions if audit.action(r)]
        r = found[key]
        posted = None
        if r and r.get("kind") == "Potential Comet":
            matched += 1
            posted = utc(r["posted_utc"])
            before = {audit.action(a) for a in actions if utc(a["decided_utc"]) < posted}
            early += bool(before)
            review_only += before == {"review"}
            receipts = [utc(a["accepted_utc"]) for a in actions if a.get("accepted_utc")]
            if receipts:
                with_receipts += 1
                accepted += min(receipts) < posted
        label = f"{r['telescope']} {r['reporter']} {r['posted_utc']}" if r else "unmatched"
        if not r:
            prior = next((a["possible_return"] for a in decisions if a.get("possible_return")), None)
            if prior:
                label += f" (check earlier {prior['id']}, trial RMS {prior['rms_px']} px)"
        if r and not posted:
            label += f" ({r['kind']}, no discovery credit)"
        lag = f" ({(posted - first).total_seconds() / 60:+.0f} min)" if posted else ""
        yield f"{first:%Y-%m-%d} {key} {label}  first detection {first:%H:%M}{lag}, {audit.lead(actions, posted)}"
    delayed = 0
    for r in sorted(remaining.values(), key=lambda r: r["posted_utc"]):
        times = point_times(r)
        note = ""
        if times and utc(r["posted_utc"]) - max(times) >= timedelta(days=1):
            delayed += 1
            note = f" (late post, last exposure {max(times):%Y-%m-%d %H:%M})"
        yield f"{r['posted_utc']} {r['id']} {r['reporter']}  no matching alert or shortlist entry in interval{note}"
    days = (until - since) / timedelta(days=1)
    # Extrapolating an hour picked around a discovery to a full day
    # turns a single successful review into a misleading burden estimate.
    def count(n):
        return f"{n} ({n / days:.2f}/day)" if days >= 1 else str(n)

    timing = "no matched first posts"
    if matched:
        timing = f"decisions before first post {early}/{matched}"
        if reviews:
            timing += f" ({review_only} from review alone)"
        timing += ", "
        if with_receipts:
            timing += f"ntfy receipts before first post {accepted}/{with_receipts} with receipts"
        else:
            timing += "no ntfy receipts for matched objects"
    yield (f"{INSTRUMENT.label} {days:.2f} days, reviews {count(reviews)}, "
           f"unmatched reviews {count(unmatched)}, {timing}, "
           f"unmatched Kreutz reports {len(remaining)}" + (f" including {delayed} late" if delayed else ""))


def utc(s):
    """The logs use naive UTC. Accept a UTC suffix or an explicit offset too."""
    t = datetime.fromisoformat(s)
    return t.astimezone(timezone.utc).replace(tzinfo=None) if t.tzinfo else t


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leads", action="store_true", help="score review and report decisions against first posts")
    ap.add_argument("--since", type=utc)
    ap.add_argument("--until", type=utc)
    ap.add_argument("--live-dir", type=Path, default=LIVE, help="watcher or replay output for --leads")
    args = ap.parse_args()
    if args.leads:
        if not args.since or not args.until or args.since >= args.until:
            ap.error("--leads requires --since and a later --until")
        if not (args.live_dir / "log.jsonl").exists():
            ap.error(f"no watcher log in {args.live_dir}")
        for line in leads(args.live_dir, args.since, args.until, all_reports()):
            print(line)
        return
    if args.since or args.until or args.live_dir != LIVE:
        ap.error("--since, --until and --live-dir require --leads")
    reps = [json.loads(l) for p in sorted((DATA / "reports").glob("*.jsonl")) for l in open(p)]
    byid = {}
    for r in reps:
        byid[r["id"]] = r  # later files override earlier scrapes of the same report
    reps = list(byid.values())
    rows = []
    for a in alerts():
        track = a.get("track")
        if track is None:  # from the log: reconstruct a two-point track from first/last
            track = [{"time": a["first"], "x": a["x"] - a["vx"] * 2, "y": a["y"] - a["vy"] * 2,
                      "vx": a["vx"], "vy": a["vy"]},
                     {"time": a["last"], "x": a["x"], "y": a["y"], "vx": a["vx"], "vy": a["vy"]}]
        if (LIVE / "alerts" / a["alert"].rsplit("/", 1)[-1]).exists():
            d = json.load(open(LIVE / "alerts" / a["alert"].rsplit("/", 1)[-1]))
            track = d["track"] if isinstance(d, dict) else d
        tt = [dict(c, t=datetime.fromisoformat(c["time"])) for c in track]
        t = tt[-1]["t"]
        decided = datetime.fromisoformat(a["decided_utc"])
        ccor1 = None
        for r, pts, posted in report_points(reps, t.date()):
            if matches(tt, pts) and (ccor1 is None or posted < ccor1[1]):
                ccor1 = (f"{r['reporter']} {r['id']}", posted)
        others = other_instruments(track, reps)
        first_other = min(others, key=lambda o: o["posted_utc"]) if others else None
        rows.append((a, ccor1, first_other, decided))

    def lead(posted):
        return f"{(posted - decided).total_seconds() / 60:+.0f} min"

    def lead_text(posted, a):
        """lead at the candidate stage, and at the confirmed stage if there was one"""
        s = lead(posted)
        if a.get("confirmed_utc"):
            s += f" / {(posted - datetime.fromisoformat(a['confirmed_utc'])).total_seconds() / 60:+.0f} confirmed"
        return s

    print("lead: minutes between our alert and the report's posting (+ means we were first), "
          "candidate stage / confirmed stage")
    print(f"{'alert (last frame)':22} {'decided':17} {'confirmed':11} {INSTRUMENT.label + ' report':40} {'lead':24} other instrument")
    for a, ccor1, other, decided in rows:
        conf = a["confirmed_utc"][5:16] if a.get("confirmed_utc") else "-"
        c1 = f"{ccor1[0][:38]:40} {lead_text(ccor1[1], a):24}" if ccor1 else f"{'-':40} {'':24}"
        if other:
            op = datetime.strptime(other["posted_utc"], "%Y-%m-%dT%H:%M:%SZ")
            ot = f"{other['reporter']} {other['telescope']} {lead_text(op, a)}"
        else:
            ot = "-"
        print(f"{a['last'][:16]:22} {a['decided_utc'][5:16]:17} {conf:11} {c1} {ot}")


if __name__ == "__main__":
    main()
