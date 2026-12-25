"""Measure pixel coverage of CCOR orbit trials, independently of brightness.

    KREUTZ_INSTRUMENT=ccor2 python -m scripts.orbit-coverage --since 2026-10-01 --until 2026-12-20

Each row uses one orbit and one perihelion time across *all* positions of
one non-retracted Kreutz Potential Comet report posted within 24 hours of
its first point. Multiple reports can describe the same object. Dates are
UTC, end exclusive. --measured uses the first eight measured positions of
each rendered track instead. Nothing is downloaded or written.
"""

import argparse
from collections import defaultdict
from datetime import datetime, timedelta

import numpy as np

from kreutz import DATA, orbitsearch
from kreutz.evaluate import report_points, retracted
from kreutz.instrument import CURRENT as INSTRUMENT
from kreutz.shortlist import all_reports


def reported():
    reports = all_reports()
    gone = retracted(reports)
    for r in reports:
        if (r["telescope"] != INSTRUMENT.telescope or r["id"] in gone
                or r.get("group") != "Kreutz" or r["kind"] != "Potential Comet"):
            continue
        for _, pts, posted in report_points([r], datetime.fromisoformat(r["posted_utc"][:19]).date()):
            pts = sorted(pts)
            if len(pts) >= 2 and timedelta(0) <= posted - pts[0][0] < timedelta(days=1):
                yield r["id"], pts


def measured():
    import json
    for path in (DATA / f"render{INSTRUMENT.tag}").glob("*/track.json"):
        pts = sorted((datetime.fromisoformat(p["time"]), p["x"], p["y"])
                     for p in json.loads(path.read_text()) if p.get("sigma") is not None)
        if len(pts) >= 8:
            yield path.parent.name, pts[:8]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--since", type=datetime.fromisoformat, default=datetime.min)
    ap.add_argument("--until", type=datetime.fromisoformat, default=datetime.max)
    ap.add_argument("--measured", action="store_true")
    args = ap.parse_args()
    if INSTRUMENT.key not in ("ccor1", "ccor2"):
        ap.error("requires a CCOR instrument")
    family = orbitsearch.search_family()
    original = len(orbitsearch.family())
    print(f"{INSTRUMENT.label}  {original} original templates, {len(family)} total")
    by_month = defaultdict(list)
    tracks = measured() if args.measured else reported()
    for name, pts in sorted(tracks, key=lambda item: item[1][0][0]):
        t = pts[0][0]
        if not args.since <= t < args.until:
            continue
        rms = orbitsearch.trial_rms(pts, family)
        if not rms:
            print(f"{name} missing frames")
            continue
        i = int(np.argmin(rms))
        e = family[i]
        before = min(rms[:original])
        print(f"{name} {len(pts):2} points  {before:6.2f} -> {rms[i]:6.2f} px  node {e.node:5.1f}  "
              f"peri {e.peri:5.1f}  i {e.i:5.1f}  q {e.q:.5f}", flush=True)
        by_month[t.strftime("%Y-%m")].append((before, rms[i]))
    for month, values in sorted(by_month.items()):
        old, new = np.asarray(values).T
        print(f"{month}  {sum(old <= 4)} -> {sum(new <= 4)} of {len(values)} within 4 px, "
              f"median {np.median(old):.2f} -> {np.median(new):.2f} px, "
              f"{sum(new <= orbitsearch.SEP_PX)} within {orbitsearch.SEP_PX} px")


if __name__ == "__main__":
    main()
