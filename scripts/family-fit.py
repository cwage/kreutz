"""How well does one orbit stand for a sunskirting group's comets? Each
report of the group (orbitsearch.FAMILIES) from this instrument, with
three or more points, fitted with the group's mean orbit and only the
perihelion time free, then with the node and the argument of perihelion
free too: the rms of each fit (arcsec and px), when perihelion fell
against the report's points, and the elements the second fit took. The
spread of the first fit's rms says how wide a lane the mean orbit needs;
the second's elements, how far the group's orbits scatter.

    docker compose run --rm -T -e KREUTZ_INSTRUMENT=c2 -w /srv -e PYTHONPATH=/srv -v $PWD/scripts:/srv/scripts:ro --entrypoint python kreutz scripts/family-fit.py Meyer

LASCO's points go on the sky through its Sun centre and plate scale (no
frames needed, so every year of reports counts; a reporter who measures
on the rolled frame needs the frame and is left out without it), CCOR's
through the WCS of the frame at each point (reports without frames on
disk are left out). Retracted reports are left out.
"""
import argparse
import warnings
from datetime import datetime, timedelta

import numpy as np

warnings.simplefilter("ignore")

from kreutz import orbit  # noqa: E402
from kreutz.evaluate import report_points, retracted  # noqa: E402
from kreutz.instrument import CURRENT as INSTRUMENT  # noqa: E402
from kreutz.orbitsearch import FAMILIES, sky_points  # noqa: E402
from kreutz.reports import telescope_of  # noqa: E402
from kreutz.shortlist import all_reports  # noqa: E402

T_STARTS = (-72, -48, -24, -12, -6, 0, 6, 12, 24, 48, 72)  # h from the first point
WHERE = "earth" if INSTRUMENT.key == "ccor1" else "l1"


def on_sky(pts):
    """(times, Tx, Ty in deg) of [(time, x, y)] in report coordinates."""
    if INSTRUMENT.arcsec_px:
        sx, sy = INSTRUMENT.sun_xy
        k = INSTRUMENT.arcsec_px / 3600.0
        return [p[0] for p in pts], [(p[1] - sx) * k for p in pts], [-(p[2] - sy) * k for p in pts]
    return sky_points(pts)


def best_fit(ts, tx, ty, fam, free):
    best = None
    for dT in T_STARTS:
        e0 = orbit.Elements(T=ts[0] + timedelta(hours=dT), **fam)
        try:
            e, rms = orbit.fit(ts, tx, ty, e0, WHERE, free=free)
        except Exception:
            continue
        if best is None or rms < best[1]:
            best = (e, rms)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("group", choices=sorted(FAMILIES))
    ap.add_argument("--since", type=datetime.fromisoformat, default=datetime(2024, 1, 1))
    args = ap.parse_args()
    fam = FAMILIES[args.group]
    reps = all_reports()
    gone = retracted(reps)
    px = INSTRUMENT.arcsec_px
    rows = []
    for r in sorted(reps, key=lambda r: r["posted_utc"]):
        if (telescope_of(r) != INSTRUMENT.telescope or r.get("group") != args.group or r["id"] in gone
                or len(r["points"]) < 3):
            continue
        posted = datetime.strptime(r["posted_utc"], "%Y-%m-%dT%H:%M:%SZ")
        if posted < args.since:
            continue
        got = report_points([dict(r, telescope=INSTRUMENT.telescope)], posted.date())
        if not got:
            continue
        ts, tx, ty = on_sky(got[0][1])
        if len(ts) < 3:
            continue
        if px is None:  # CCOR: the plate scale from the points themselves
            P = got[0][1]
            d_px = np.hypot(P[-1][1] - P[0][1], P[-1][2] - P[0][2])
            d_as = np.hypot(tx[-1] - tx[0], ty[-1] - ty[0]) * 3600
            px = d_as / d_px if d_px > 2 else 20.0
        one = best_fit(ts, tx, ty, fam, ("T",))
        if one is None:
            continue
        three = best_fit(ts, tx, ty, fam, ("T", "node", "peri")) if len(ts) >= 5 else None
        tau = (ts[0] - one[0].T).total_seconds() / 3600
        line = (f"{r['id']} {r['kind'][:9]:9} {len(ts)} pts {ts[0]:%Y-%m-%d %H:%M}, {(ts[-1] - ts[0]).total_seconds() / 3600:.1f} h: "
                f"mean orbit rms {one[1]:.0f}\" ({one[1] / px:.1f} px), first point {tau:+.1f} h from perihelion")
        if three:
            line += f"; node, peri free: {three[1]:.0f}\" at node {three[0].node:.1f}, peri {three[0].peri:.1f}"
        print(line)
        rows.append((one[1], one[1] / px, tau, three))
    if rows:
        rms = np.array([r[1] for r in rows])
        print(f"{INSTRUMENT.label} {args.group}: {len(rows)} reports; mean orbit rms (px) median {np.median(rms):.1f}, "
              f"75th pct {np.percentile(rms, 75):.1f}, 90th {np.percentile(rms, 90):.1f}, max {rms.max():.1f}; "
              f"first points {min(r[2] for r in rows):+.0f}..{max(r[2] for r in rows):+.0f} h from perihelion")


if __name__ == "__main__":
    main()
