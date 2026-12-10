"""Where does the Kreutz orbit family put the lane in this instrument, day
by day, against where the reports were and the sector the search used?
For each day with a Kreutz report: the position angles (deg
counterclockwise from straight right of the Sun, report coordinates) of
the family's orbits in the search annulus (lane.orbit_samples), the day's
reports' angles (each report's first point inside the annulus), and
lane.season_sector for the day. Then, over the whole span, how far
outside the orbits' range the reports fall, and how many of them each of
a few margins about that range takes in, against the sector's own count.

    docker compose run --rm -T -e KREUTZ_INSTRUMENT=ccor1 -w /srv -e PYTHONPATH=/srv -v $PWD/scripts:/srv/scripts:ro --entrypoint python kreutz scripts/orbit-lane-check.py 2026-11-20 2026-12-10

--quiet prints only the summary. Reports their reporter retracted are
left out. The sector is the one the code makes today for that day, with
every report since in its samples (the day's own included), so its count
flatters what the watcher had at the time.
"""
import argparse
import warnings
from datetime import datetime, timedelta

import numpy as np

warnings.simplefilter("ignore")

from kreutz import lane  # noqa: E402
from kreutz.evaluate import retracted  # noqa: E402
from kreutz.instrument import CURRENT as INSTRUMENT  # noqa: E402
from kreutz.reports import telescope_of  # noqa: E402
from kreutz.shortlist import all_reports  # noqa: E402

MARGINS = (10, 15, 20, 25, 30)


def span(ang):
    """(lo, hi) of angles (deg) about their circular mean."""
    c = np.degrees(np.arctan2(np.sin(np.radians(ang)).mean(), np.cos(np.radians(ang)).mean()))
    dev = (ang - c + 180) % 360 - 180
    return c + dev.min(), c + dev.max()


def outside(a, lo, hi):
    """How far angle a is outside lo..hi, signed (0 inside)."""
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    off = (a - mid + 180) % 360 - 180
    return 0.0 if abs(off) <= half else float(off - np.sign(off) * half)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("start", type=lambda s: datetime.strptime(s, "%Y-%m-%d"))
    ap.add_argument("end", type=lambda s: datetime.strptime(s, "%Y-%m-%d"))
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    sx, sy = INSTRUMENT.sun_xy
    everything = all_reports()
    gone = retracted(everything)
    byday = {}
    for r in everything:
        if (telescope_of(r) != INSTRUMENT.telescope or r.get("group") != "Kreutz" or len(r["points"]) < 2
                or r["id"] in gone or r["kind"] != "Potential Comet"):
            continue
        P = np.array([p[1:] for p in r["points"]], dtype=float)
        rad = np.hypot(P[:, 0] - sx, P[:, 1] - sy)
        ok = (rad >= INSTRUMENT.r_min) & (rad <= INSTRUMENT.r_max)
        if not ok.any():
            continue
        x, y = P[ok][0]
        day = datetime.strptime(r["posted_utc"][:10], "%Y-%m-%d")
        byday.setdefault(day, []).append(float(np.degrees(np.arctan2(-(y - sy), x - sx))))
    outs, in_sector, n_sector, noframe = [], 0, 0, 0
    for d in sorted(byday):
        if not args.start <= d <= args.end:
            continue
        when = d + timedelta(hours=12)
        S = lane.orbit_samples(when)
        if not S:
            noframe += len(byday[d])
            continue
        A = np.array([s[:2] for s in S])
        lo, hi = span(np.degrees(np.arctan2(-(A[:, 1] - sy), A[:, 0] - sx)))
        day_out = [outside(a, lo, hi) for a in byday[d]]
        outs += day_out
        sec = lane.sample_sector(when, (sx, sy))
        if sec:
            n_sector += len(day_out)
            in_sector += sum(abs((a - sec[0] + 180) % 360 - 180) <= sec[1] for a in byday[d])
        if not args.quiet:
            print(f"{d:%Y-%m-%d} orbits {lo:.0f}..{hi:.0f}" + (f" | sector {sec[0]:.0f} +-{sec[1]:.0f}" if sec else "")
                  + f" | reports {sorted(round(a) for a in byday[d])}")
    outs = np.array(outs)
    print(f"{INSTRUMENT.label} {args.start:%Y-%m-%d}..{args.end:%Y-%m-%d}: {len(outs)} reports"
          + (f" ({noframe} more on days with no frame)" if noframe else ""))
    if len(outs):
        print(f"  inside the orbits' range {np.mean(outs == 0):.0%}; outside by (2nd, 50th, 98th percentile of all) "
              + ", ".join(f"{v:+.0f}" for v in np.percentile(outs, [2, 50, 98])) + f"; extremes {outs.min():+.0f}, {outs.max():+.0f}")
        print("  taken in by the range and a margin of " + ", ".join(f"{m}: {np.sum(np.abs(outs) <= m)}" for m in MARGINS)
              + f" of {len(outs)}; by the samples' sector {in_sector} of {n_sector}")


if __name__ == "__main__":
    main()
