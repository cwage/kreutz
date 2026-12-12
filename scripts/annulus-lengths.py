"""How long do tracks off the Kreutz lane hold together, the comets' and the
rest? From the whole-annulus search (scripts/annulus-run.py): its
candidates that the lane's own pass wouldn't keep as a Kreutz comet's
(outside the day's sector, or in it and heading away from the Sun or more
than lane.FLOW_ANGLE off the lane's flow), thinned by the CFAR rule and
linked window to window as the watcher links, at each threshold and
linking tolerance asked for. Per combination: the tracks of 3, 4, 5 and 6
or more windows on each day, how many of them lie on a report of this
instrument (any group), and at --list the tracks of --min windows or more,
to look at.

    docker compose run --rm -T -e KREUTZ_INSTRUMENT=c2 -w /srv -e PYTHONPATH=/srv -v $PWD/scripts:/srv/scripts:ro --entrypoint python kreutz scripts/annulus-lengths.py --n 4 --thr 5.5 6.5 --link-px 3 5 --list 6.5
"""
import argparse
import warnings
from collections import defaultdict
from datetime import timedelta

import numpy as np

warnings.simplefilter("ignore")

from kreutz import DATA, evaluate, lane, search  # noqa: E402
from kreutz.evaluate import load, matches, report_points, retracted, tracks  # noqa: E402
from kreutz.instrument import CURRENT as INSTRUMENT  # noqa: E402
from kreutz.live import LIVE_SPEED_MIN  # noqa: E402
from kreutz.shortlist import all_reports  # noqa: E402

LENGTHS = (3, 4, 5, 6)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--thr", type=float, nargs="*", default=[6.0, 7.0])
    ap.add_argument("--link-px", type=float, nargs="*", default=[evaluate.LINK_PX])
    ap.add_argument("--link-dv", type=float, nargs="*", default=[evaluate.LINK_DV])
    ap.add_argument("--list", type=float, help="list the tracks at this threshold (and the last tolerances)")
    ap.add_argument("--min", type=int, default=4, help="windows a listed track has at least")
    args = ap.parse_args()
    sx, sy = INSTRUMENT.sun_xy
    H, W = INSTRUMENT.shape
    by_time = load(sorted((DATA / f"runs{INSTRUMENT.tag}" / f"annulus{args.n}").glob("*.jsonl")))
    sector, field, off = {}, {}, defaultdict(list)
    n_all = 0
    for t, cs in by_time.items():
        d = t.date()
        if d not in sector:
            noon = t.replace(hour=12, minute=0, second=0)
            sector[d], field[d] = lane.season_sector(noon, (sx, sy)), lane.build_field((H, W), when=noon)
        c0, half = sector[d]
        for c in cs:
            n_all += 1
            if np.hypot(c["vx"], c["vy"]) < LIVE_SPEED_MIN:
                continue
            a = np.degrees(np.arctan2(-(c["y"] - sy), c["x"] - sx))
            to_sun = np.degrees(np.arctan2(sy - c["y"], sx - c["x"]))
            head = (np.degrees(np.arctan2(c["vy"], c["vx"])) - to_sun + 180) % 360 - 180
            kreutz = abs((a - c0 + 180) % 360 - 180) <= half and search.HEADING_MIN <= head <= search.HEADING_MAX \
                and lane.off_flow(field[d], c["x"], c["y"], c["vx"], c["vy"], H) is None
            if not kreutz:
                off[t].append(c)
    days = sorted({t.date() for t in by_time})
    print(f"{INSTRUMENT.label} annulus{args.n}: {len(by_time)} windows on {len(days)} days, {n_all} candidates, "
          f"{sum(len(v) for v in off.values())} not the lane's at {LIVE_SPEED_MIN} px/frame or more")
    allr = all_reports()
    gone = retracted(allr)
    reps = {}
    for d in days:
        for r, pts, _ in report_points(allr, d):
            if r["id"] not in gone:
                reps[r["id"]] = (r, pts)
    saved = evaluate.LINK_PX, evaluate.LINK_DV
    for thr in args.thr:
        for px in args.link_px:
            for dv in args.link_dv:
                evaluate.LINK_PX, evaluate.LINK_DV = px, dv
                trs = tracks(off, thr, LENGTHS[0])
                rows = [(tr, [r for r, pts in reps.values() if matches(tr, pts)]) for tr in trs]
                print(f"\nthreshold {thr:g}, linking within {px:g} px and {dv:g} px/frame: tracks (on a report) of")
                for k in LENGTHS:
                    per = defaultdict(lambda: [0, 0])
                    for tr, hit in rows:
                        if len(tr) >= k:
                            per[tr[0]["t"].date()][0] += 1
                            per[tr[0]["t"].date()][1] += bool(hit)
                    print(f"  {k}+ windows: " + ", ".join(f"{d:%m-%d} {per[d][0]} ({per[d][1]})" for d in days)
                          + f"; in all {sum(v[0] for v in per.values())} ({sum(v[1] for v in per.values())})")
                if thr == args.list and (px, dv) == (args.link_px[-1], args.link_dv[-1]):
                    for tr, hit in sorted(rows, key=lambda r: r[0][0]["t"]):
                        if len(tr) < args.min and not hit:
                            continue
                        c, e = tr[0], tr[-1]
                        who = ", ".join(sorted({f"{r.get('reporter')} ({r.get('group') or 'no group'})" for r in hit}))
                        span = (e["t"] - c["t"]) / timedelta(hours=1)
                        print(f"   {c['t']:%m-%d %H:%M} ({c['x']:.0f},{c['y']:.0f})->({e['x']:.0f},{e['y']:.0f}) v ({c['vx']:+.1f},{c['vy']:+.1f}), "
                              f"{np.hypot(c['x'] - sx, c['y'] - sy):.0f} px out, {len(tr)} windows over {span:.1f} h, "
                              f"scores {min(k['score'] for k in tr):.1f}-{max(k['score'] for k in tr):.1f}" + (f"  <- {who}" if who else ""))
    evaluate.LINK_PX, evaluate.LINK_DV = saved


if __name__ == "__main__":
    main()
