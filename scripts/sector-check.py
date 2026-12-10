"""Where is this instrument's search sector today, and did the recent
Kreutz reports fall inside it? Prints the sector (lane.season_sector), what
it's made from (the family's orbits on the day, or how many of the season's
lane samples and their dates), and for each Kreutz report since
--since its points' position angle and distance from the Sun against the
annulus and the sector of the report's own day (as the code makes it now:
a sector from the season's samples has every later report in it).

    docker compose run --rm -T -e KREUTZ_INSTRUMENT=ccor2 -w /srv -e PYTHONPATH=/srv -v $PWD/scripts:/srv/scripts:ro --entrypoint python kreutz scripts/sector-check.py --since 2026-12-01
"""
import argparse
import warnings
from datetime import datetime, timedelta

import numpy as np

warnings.simplefilter("ignore")

from kreutz.instrument import CURRENT as INSTRUMENT  # noqa: E402
from kreutz.lane import lane_samples, orbit_samples, season_samples, season_sector  # noqa: E402
from kreutz.reports import telescope_of  # noqa: E402
from kreutz.shortlist import all_reports  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--since", required=True, type=datetime.fromisoformat)
    ap.add_argument("--at", type=datetime.fromisoformat, default=datetime.utcnow(), help="the sector as of this time (UTC)")
    args = ap.parse_args()
    sx, sy = INSTRUMENT.sun_xy
    near = season_samples(lane_samples(args.at), args.at)
    if INSTRUMENT.angle_center is None:
        center, half = season_sector(args.at, (sx, sy))
        src = ("the family's orbits on the day" if INSTRUMENT.orbit_sector and orbit_samples(args.at)
               else f"season's lane, {len(near)} samples")
    else:
        center, half, src = INSTRUMENT.angle_center, INSTRUMENT.angle_max, "fixed"
    print(f"{INSTRUMENT.label} {args.at:%Y-%m-%d}: sector {center:.0f} +-{half:.0f} deg ({src}), "
          f"{INSTRUMENT.r_min}-{INSTRUMENT.r_max} px from the Sun")
    days = sorted(s[5][:10] for s in near)
    if days and "samples" in src:
        recent = sum(d >= f"{args.since:%Y-%m-%d}" for d in days)
        print(f"  samples dated {days[0]}..{days[-1]}, {recent} since {args.since:%Y-%m-%d}")
    for r in sorted(all_reports(), key=lambda r: r["posted_utc"]):
        if telescope_of(r) != INSTRUMENT.telescope or r.get("group") != "Kreutz" or len(r["points"]) < 2:
            continue
        if datetime.strptime(r["posted_utc"], "%Y-%m-%dT%H:%M:%SZ") < args.since:
            continue
        P = np.array([p[1:] for p in r["points"]], dtype=float)
        ang = np.degrees(np.arctan2(-(P[:, 1] - sy), P[:, 0] - sx))
        rad = np.hypot(P[:, 0] - sx, P[:, 1] - sy)
        c, h = center, half
        if INSTRUMENT.angle_center is None:  # the sector of the report's own day
            c, h = season_sector(datetime.strptime(r["posted_utc"][:10], "%Y-%m-%d") + timedelta(hours=12), (sx, sy))
        off = (ang - c + 180) % 360 - 180
        inside = (np.abs(off) <= h) & (rad >= INSTRUMENT.r_min) & (rad <= INSTRUMENT.r_max)
        print(f"  {r['posted_utc'][5:16]} {r['id']} {r['kind']}: {ang.min():.0f}..{ang.max():.0f} deg "
              f"(sector {c:.0f} +-{h:.0f} that day), {rad.min():.0f}-{rad.max():.0f} px: "
              f"{inside.sum()} of {len(P)} points in the search area")


if __name__ == "__main__":
    main()
