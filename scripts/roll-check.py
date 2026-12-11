"""Which frame are LASCO reports measured on: ours, turned solar north up
(lasco.load), or the picture as SOHO shows it (evaluate.lasco_rolled_to_report)?
Two tests for this instrument (C2 or C3), neither of them a match the
watcher made:

  tracks   every report since a date whose points lie along one of the
           watcher's own tracks (data/live-<key>/known.jsonl: what it alerted
           on or dropped), moving the same way within DV px/frame: how far
           its last point is from the track as given and converted, by
           reporter
  orbits   every Kreutz report of the archive against the Kreutz family's
           orbits projected for its day (lane.orbit_samples): the median
           distance of its points from them as given and converted, and the
           turn about the Sun that brings them nearest, by half-year (the
           roll changes sign from one half to the other)

    docker compose run --rm -T -e KREUTZ_INSTRUMENT=c2 -w /srv -e PYTHONPATH=/srv --entrypoint python kreutz scripts/roll-check.py tracks 2026-10-20
    docker compose run --rm -T -e KREUTZ_INSTRUMENT=c2 -w /srv -e PYTHONPATH=/srv --entrypoint python kreutz scripts/roll-check.py orbits
"""
import json, sys, warnings
from collections import defaultdict
from datetime import datetime, timedelta
import numpy as np
warnings.simplefilter("ignore")
from kreutz import DATA, lane
from kreutz.evaluate import INSTRUMENT, lasco_roll, lasco_rolled_to_report, soho_flipped
from kreutz.shortlist import all_reports

DV = 2.5 if INSTRUMENT.key == "c2" else 1.0  # px/frame
NEAR = 12.0                                  # px: a report this near a track is on it
SPAN = 10 if INSTRUMENT.key == "c2" else 40  # frames between a report's last point and a track of ours (C3's comets are slow)
FRAME = INSTRUMENT.cadence
SUN = INSTRUMENT.sun_xy


def points(r):
    """[(time, x, y)] as the report gives them, in time order."""
    posted = datetime.strptime(r["posted_utc"], "%Y-%m-%dT%H:%M:%SZ")
    out = []
    for hhmm, x, y in r["points"]:
        hhmm = hhmm.replace(":", "")
        t = posted.replace(hour=int(hhmm[:2]), minute=int(hhmm[2:4]), second=0)
        out.append((t - timedelta(days=1) if t > posted else t, float(x), float(y)))
    return sorted(out)


def converted(pts):
    return [(t,) + lasco_rolled_to_report(t, x, y) for t, x, y in pts]


def turned(pts, deg):
    th = np.radians(-deg)
    return [(t, SUN[0] + (x - SUN[0]) * np.cos(th) - (y - SUN[1]) * np.sin(th),
             SUN[1] + (x - SUN[0]) * np.sin(th) + (y - SUN[1]) * np.cos(th)) for t, x, y in pts]


def tracks(since):
    known = [json.loads(l) for l in open(DATA / f"live{INSTRUMENT.tag}" / "known.jsonl")]
    rows = defaultdict(list)
    for r in sorted(all_reports(), key=lambda r: r["posted_utc"]):
        if r["telescope"] != INSTRUMENT.telescope or len(r["points"]) < 2 or r["posted_utc"][:10] < since:
            continue
        P = points(r)
        if P[-1][0] == P[0][0]:
            continue
        best = {}
        for name, Q in (("given", P), ("converted", converted(P))):
            n = (Q[-1][0] - Q[0][0]) / FRAME
            vx, vy = (Q[-1][1] - Q[0][1]) / n, (Q[-1][2] - Q[0][2]) / n
            for k in known:
                dt = (datetime.fromisoformat(k["time"]) - Q[-1][0]) / FRAME
                if abs(dt) <= SPAN and np.hypot(k["vx"] - vx, k["vy"] - vy) <= DV:
                    d = np.hypot(Q[-1][1] + vx * dt - k["x"], Q[-1][2] + vy * dt - k["y"])
                    best[name] = min(best.get(name, 1e9), d)
        if best and min(best.values()) <= NEAR:
            rows[r.get("reporter", "?")].append(f"{r['posted_utc'][5:10]} given {best.get('given', float('nan')):.0f} converted {best.get('converted', float('nan')):.0f}"
                                                f"{' (flipped)' if soho_flipped(P[0][0]) else ''}")
    print(f"{INSTRUMENT.label}: reports since {since} along one of our tracks, px from it at the report's last point")
    for who, v in sorted(rows.items()):
        print(f"  {who:22s} " + "; ".join(v))


def orbits():
    from scipy.spatial import cKDTree
    trees, rows = {}, defaultdict(list)
    for r in all_reports():
        if r["telescope"] != INSTRUMENT.telescope or r.get("group") != "Kreutz" or len(r["points"]) < 2 \
                or r.get("reporter") == "Chris Wage":
            continue
        P = points(r)
        day = P[0][0].date()
        if day not in trees:
            S = lane.orbit_samples(P[0][0])
            trees[day] = cKDTree(np.array([s[:2] for s in S])) if len(S) else None
        if trees[day] is None:
            continue
        off = lambda Q: float(np.median(trees[day].query(np.array([q[1:] for q in Q]))[0]))
        best = min(np.arange(-12, 12.01, 0.5), key=lambda g: off(turned(P, g)))
        rows[f"{day.year} {'Jan-Jun' if day.month <= 6 else 'Jul-Dec'}"].append((off(P), off(converted(P)), lasco_roll(P[0][0]), best))
    print(f"{INSTRUMENT.label}: Kreutz reports against the family's orbits on their day, median px off them")
    for k in sorted(rows):
        A = np.array(rows[k])
        print(f"  {k}  {len(A):3d} reports  given {np.median(A[:, 0]):5.1f}  converted {np.median(A[:, 1]):5.1f}  nearer converted {100 * (A[:, 1] < A[:, 0]).mean():3.0f}%"
              f"   roll {np.median(A[:, 2]):+.1f} deg, the turn that fits best {np.median(A[:, 3]):+.1f}")


if len(sys.argv) > 1 and sys.argv[1] == "tracks":
    tracks(sys.argv[2] if len(sys.argv) > 2 else "2026-10-20")
elif len(sys.argv) > 1 and sys.argv[1] == "orbits":
    orbits()
else:
    sys.exit(__doc__)
