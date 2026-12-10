"""What the whole-annulus search (scripts/annulus-run.py) finds off the
Kreutz lane: its candidates outside the day's search sector, linked into
tracks as the watcher links them (evaluate.tracks, the CFAR rule over the
off-lane candidates alone, LINK windows), at a few thresholds. Per day:
how many tracks, how many of them match a report from this instrument (any
group), and the rest listed with where they are, how they move and how
long they lasted, to look at.

    docker compose run --rm -T -e KREUTZ_INSTRUMENT=ccor1 -w /srv -e PYTHONPATH=/srv -v $PWD/scripts:/srv/scripts:ro --entrypoint python kreutz scripts/annulus-tracks.py [--n 8] [--thr 6 7 8]
"""
import argparse
import warnings
from collections import defaultdict
from datetime import timedelta

import numpy as np

warnings.simplefilter("ignore")

from kreutz import DATA, lane  # noqa: E402
from kreutz.evaluate import load, matches, report_points, retracted, tracks  # noqa: E402
from kreutz.instrument import CURRENT as INSTRUMENT  # noqa: E402
from kreutz.live import LIVE_SPEED_MIN  # noqa: E402
from kreutz.shortlist import all_reports  # noqa: E402

LINK = 3


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--thr", type=float, nargs="*", default=[6.0, 7.0, 8.0])
    ap.add_argument("--list", type=float, default=7.0, help="list the unmatched tracks at this threshold")
    args = ap.parse_args()
    sx, sy = INSTRUMENT.sun_xy
    paths = sorted((DATA / f"runs{INSTRUMENT.tag}" / f"annulus{args.n}").glob("*.jsonl"))
    by_time = load(paths)
    allr = all_reports()
    gone = retracted(allr)
    sector, off = {}, defaultdict(list)
    n_all = 0
    for t, cs in by_time.items():
        d = t.date()
        if d not in sector:
            sector[d] = lane.season_sector(t.replace(hour=12, minute=0, second=0), (sx, sy))
        c0, half = sector[d]
        for c in cs:
            n_all += 1
            a = np.degrees(np.arctan2(-(c["y"] - sy), c["x"] - sx))
            if abs((a - c0 + 180) % 360 - 180) > half and np.hypot(c["vx"], c["vy"]) >= LIVE_SPEED_MIN:
                off[t].append(c)
    days = sorted({t.date() for t in by_time})
    print(f"{INSTRUMENT.label} annulus{args.n}: {len(by_time)} windows on {len(days)} days, {n_all} candidates, "
          f"{sum(len(v) for v in off.values())} off the lane's sector at {LIVE_SPEED_MIN} px/frame or more")
    reps = {}
    for d in days:
        for r, pts, _ in report_points(allr, d):
            if len(pts) >= 2 and r["id"] not in gone:
                reps[r["id"]] = (r, pts)
    for thr in args.thr:
        trs = tracks(off, thr, LINK)
        per_day = defaultdict(lambda: [0, 0])
        rows = []
        for tr in trs:
            hit = [r for r, pts in reps.values() if matches(tr, pts)]
            d = tr[0]["t"].date()
            per_day[d][0] += 1
            per_day[d][1] += bool(hit)
            rows.append((tr, hit))
        print(f"\nthreshold {thr:g}: {len(trs)} tracks of {LINK}+ windows; per day (tracks, on a report): "
              + ", ".join(f"{d:%m-%d} {a}/{b}" for d, (a, b) in sorted(per_day.items())))
        if thr == args.list:
            for tr, hit in sorted(rows, key=lambda r: r[0][0]["t"]):
                c, e = tr[0], tr[-1]
                to_sun = np.degrees(np.arctan2(sy - c["y"], sx - c["x"]))
                head = (np.degrees(np.arctan2(c["vy"], c["vx"])) - to_sun + 180) % 360 - 180
                who = ", ".join(f"{r.get('reporter')} ({r.get('group') or 'no group'})" for r in hit)
                span = (e["t"] - c["t"]) / timedelta(hours=1)
                print(f"   {c['t']:%m-%d %H:%M} ({c['x']:.0f},{c['y']:.0f})->({e['x']:.0f},{e['y']:.0f}) v ({c['vx']:+.1f},{c['vy']:+.1f}) "
                      f"{head:+.0f} deg off sunward, {len(tr)} windows over {span:.1f} h, best {max(k['score'] for k in tr):.1f}"
                      + (f"  <- {who}" if who else ""))


if __name__ == "__main__":
    main()
