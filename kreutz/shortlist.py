"""Turn an archive run into a shortlist of candidate unreported comets.

    docker compose run --rm kreutz kreutz.shortlist /data/runs/archive/n8/*.jsonl

Tracks fired by the search (as in evaluate.py) are scored for persistence
(persist.py: do they keep going in the frames after?), and anything near
a reported comet's path is set aside as known. Reports only cover the
stretch the reporter measured, and a comet stays visible for hours after,
so the comparison extrapolates each report's straight-line motion with a
tolerance that widens with time (Kreutz comets speed up as they near the
Sun). On the July 2025 benchmark every persistent "unexplained" track
turned out to be a confirmed comet seen after its report ended.

Writes data/shortlist/<first day>_<last day>.json, sorted most
persistent first; look.py renders a vetting strip for any of them.
"""

import argparse
import json
from datetime import timedelta

import numpy as np

from . import DATA
from .frames import INSTRUMENT
from .evaluate import FRAME, load, other_kreutz, point_times, report_points, tracks
from .lane import _flow_at, field_or_none, in_lane

THRESHOLD = 6.0
LINK = 3
# Persistence: >= STRONG was only ever real comets on the benchmark; the
# MAYBE..STRONG band holds faint short-lived comets (0075 scored 1.3) and a
# few noise tracks, worth a look by eye.
STRONG = 3.0
MAYBE = 1.5
# Report extrapolation: allowed miss = KNOWN_PX + KNOWN_GROW * frames
# outside the reported span, up to KNOWN_HOURS after the report's last
# point and KNOWN_BACK_HOURS before its first (a comet is in the field for
# hours before anyone measures it; Ruan's 2026-10-02 comet was tracked
# from 16:45, his first point was 18:30).
KNOWN_PX = 10
KNOWN_GROW = 1.5
KNOWN_HOURS = 12
KNOWN_BACK_HOURS = 12
PER_HOUR = timedelta(hours=1) / FRAME  # frames
# Kreutz comets speed up toward the Sun, so a straight line backward from
# a report overshoots (a comet at 12 px/frame when measured was doing 9
# seven hours earlier). For Kreutz reports the backward extrapolation
# follows the lane flow field (lane.py) instead, with a slower-growing
# tolerance.
KNOWN_FLOW_GROW = 0.75


def all_reports():
    byid = {}
    for p in sorted((DATA / "reports").glob("*.jsonl")):
        for l in open(p):
            r = json.loads(l)
            byid[r["id"]] = r
    return list(byid.values())


def report_tracks(days, reps=None):
    """Group by observed dates once, preserving day and report order.
    report_points accepts measurements on the requested day or either
    neighbor. A late post can describe exposures from years earlier."""
    by_day: dict = {d: [] for d in days}
    if not by_day:
        return []
    for r in reps if reps is not None else all_reports():
        if r.get("telescope") != INSTRUMENT.telescope or not r.get("points"):
            continue
        observed = {t.date() for t in point_times(r)}
        for d in {day + timedelta(days=i) for day in observed for i in (-1, 0, 1)}:
            if d in by_day:
                by_day[d].append(r)
    out = {}
    for d, nearby in by_day.items():
        for r, pts, posted in report_points(nearby, d):
            if r["kind"] in ("Potential Comet", "Additional Observations",
                             "Possible Fragment/Companion", "Known Comet Now Entering") \
                    and len(pts) >= 2:
                out[r["id"]] = (r, pts)
    return list(out.values())


FRAME_ROWS, FRAME_COLS = INSTRUMENT.shape  # for report y <-> row, and the lane's field


def known_as(track, reps, others=None, field=None):
    """(report, how) for the report this track is, or None: by position
    along a CCOR-1 report's extrapolated path, or by time+lane for a
    Kreutz report from another instrument (evaluate.other_kreutz)."""
    r = _known_by_position(track, reps, field)
    if r:
        return r, "position"
    if others and field is not None:
        c = track[-1]
        t0, t1 = track[0]["t"], track[-1]["t"]
        if in_lane(field, c["x"], c["y"], c["vx"], c["vy"], FRAME_ROWS):
            hits = other_kreutz(others, t0, t1)
            if hits:
                o = hits[0]
                return {"reporter": o["reporter"], "id": f"{o['id']} ({o['telescope']})"}, "time+lane"
    return None


def _flow_back(field, x, y, frames):
    """Positions (report coords) 1..frames frames before (x, y), following
    the lane flow backward."""
    out = []
    r, c = FRAME_ROWS - 1 - y, x
    for _ in range(frames):
        fr, fc = _flow_at(field, np.array([r]), np.array([c]))
        r, c = r - float(fr[0]), c - float(fc[0])
        out.append((c, FRAME_ROWS - 1 - r))
    return out


def _known_by_position(track, reps, field=None):
    for r, pts in reps:
        (t0, x0, y0), (t1, x1, y1) = pts[0], pts[-1]
        n = (t1 - t0) / FRAME
        if n <= 0:
            continue
        vx, vy = (x1 - x0) / n, (y1 - y0) / n
        back = None  # lane-flow path before the report, computed on demand
        for c in track:
            k = (c["t"] - t1) / FRAME
            if not -n - KNOWN_BACK_HOURS * PER_HOUR <= k <= KNOWN_HOURS * PER_HOUR:
                continue
            gap = max(0.0, k, -n - k)  # frames outside the reported span
            if k < -n and field is not None and r.get("group") == "Kreutz":
                if back is None:
                    back = _flow_back(field, x0, y0, round(KNOWN_BACK_HOURS * PER_HOUR))
                j = int(round(-n - k)) - 1
                if j < 0 or j >= len(back):
                    continue
                px, py = back[j]
                tol = KNOWN_PX + KNOWN_FLOW_GROW * gap
            else:
                px, py = x1 + vx * k, y1 + vy * k
                tol = KNOWN_PX + KNOWN_GROW * gap
            if np.hypot(c["x"] - px, c["y"] - py) <= tol:
                return r
    return None


def shortlist(runs, threshold=THRESHOLD, link=LINK, start=None, end=None):
    """Fired tracks in the runs, each as a record with the firing window's
    position and velocity, marked "known" (reporter and report id) or
    scored for persistence. Tracks firing outside [start, end) are left
    out when those are given."""
    from .evaluate import _persist  # shares Sequences per day

    by_time = load(runs)
    if start or end:
        by_time = {t: v for t, v in by_time.items()
                   if (start is None or t >= start) and (end is None or t < end)}
    if not by_time:
        return []
    days = sorted({t.date() for t in by_time})
    all_reps = all_reports()
    reps = report_tracks(days, all_reps)
    field = field_or_none((FRAME_ROWS, FRAME_COLS), when=days[len(days) // 2])
    out = []
    for tr in tracks(by_time, threshold, link):
        fire = tr[link - 1]
        k = known_as(tr, reps, all_reps, field)
        rec = {"time": fire["time"], "x": fire["x"], "y": fire["y"],
               "vx": fire["vx"], "vy": fire["vy"], "windows": len(tr),
               "scores": [c["score"] for c in tr]}
        if k:
            k, how = k
            rec["known"] = f"{k['reporter']} {k['id']}"
            rec["known_how"] = how
        else:
            rec["persistence"] = _persist(tr, link)
        out.append(rec)
    return out


def candidates(out):
    """The unexplained, persistent records, most persistent first."""
    cands = [r for r in out if "known" not in r and np.isfinite(r["persistence"])
             and r["persistence"] >= MAYBE]
    return sorted(cands, key=lambda r: -r["persistence"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    ap.add_argument("--link", type=int, default=LINK)
    args = ap.parse_args()

    out = shortlist(args.runs, args.threshold, args.link)
    if not out:
        print("no tracks fired")
        return
    cands = candidates(out)
    days = sorted({r["time"][:10] for r in out})
    dest = DATA / f"shortlist{INSTRUMENT.tag}" / f"{days[0]}_{days[-1]}.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps({"candidates": cands, "all": out}, indent=1, default=str))
    known = [r for r in out if "known" in r]
    print(f"{len(out)} tracks fired; {len(known)} on reported comets; "
          f"{sum(r['persistence'] >= STRONG for r in cands)} strong and "
          f"{sum(r['persistence'] < STRONG for r in cands)} maybe candidates -> {dest}")
    for r in cands:
        print(f"  {'STRONG' if r['persistence'] >= STRONG else 'maybe '} {r['time'][:16]} "
              f"({r['x']:.0f},{r['y']:.0f}) v=({r['vx']:+.1f},{r['vy']:+.1f}) "
              f"windows {r['windows']} persistence {r['persistence']:+.1f}")


if __name__ == "__main__":
    main()
