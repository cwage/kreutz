"""Is another coronagraph's track in this instrument's frames? Puts the
track's points on the sky (LASCO through its Sun centre and plate scale,
CCOR through its frame's WCS), fits a straight line on the sky in time,
carries it through this instrument's frames over the span (and on to
--until), and stacks this instrument's significance maps along it
(stackcheck.Stack, the live watcher's own z), at a few search radii since
the two observers' parallax moves a sungrazer a few px between them.

    docker compose run --rm -T -e KREUTZ_INSTRUMENT=ccor1 -w /srv -e PYTHONPATH=/srv -v $PWD/scripts:/srv/scripts:ro --entrypoint python kreutz scripts/cross-check.py --from C2 --date 2026-11-26 2148,369,1008 2200,366,999 2212,363,990

Points are HHMM,x,y in the source's report coordinates (top-left origin,
y down); a point before the first one's HHMM rolls to the next day.
"""
import argparse
import sys
import warnings
from datetime import datetime, timedelta

import numpy as np

warnings.simplefilter("ignore")

from kreutz import stackcheck  # noqa: E402
from kreutz.frames import BG_FRAMES, BG_SKIP, CADENCE, Sequence, frame_paths  # noqa: E402
from kreutz.instrument import CURRENT as INSTRUMENT, INSTRUMENTS  # noqa: E402
from kreutz.live import ARCSEC_PX  # noqa: E402
from kreutz.orbitsearch import _frame_near, _wcs, signed_lon  # noqa: E402


def to_sky(telescope, t, x, y):
    """(Tx, Ty) in arcsec of report position (x, y) on `telescope` at t."""
    inst = next(i for i in INSTRUMENTS.values() if i.telescope == telescope)
    if telescope in ARCSEC_PX:
        sx, sy = inst.sun_xy
        return (x - sx) * ARCSEC_PX[telescope], -(y - sy) * ARCSEC_PX[telescope]
    path = _frame_near(inst, t)
    if path is None:
        return None
    w, H, _ = _wcs(path)
    lon, lat = w.wcs_pix2world([[x, H - 1 - y]], 0)[0]
    return signed_lon(lon) * 3600, float(lat) * 3600


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--from", dest="src", required=True, help="the track's telescope: C2, C3, CCOR1, CCOR2")
    ap.add_argument("--date", required=True, type=lambda s: datetime.strptime(s, "%Y-%m-%d"))
    ap.add_argument("--since", type=datetime.fromisoformat, help="start the line back at this time (UTC)")
    ap.add_argument("--until", type=datetime.fromisoformat, help="carry the line on to this time (UTC)")
    ap.add_argument("points", nargs="+", help="HHMM,x,y")
    args = ap.parse_args()
    pts, day = [], args.date
    for p in args.points:
        hhmm, x, y = p.split(",")
        t = day.replace(hour=int(hhmm[:2]), minute=int(hhmm[2:]))
        if pts and t < pts[-1][0]:
            day += timedelta(days=1)
            t += timedelta(days=1)
        pts.append((t, float(x), float(y)))
    sky = [(t, to_sky(args.src, t, x, y)) for t, x, y in pts]
    sky = [(t, s) for t, s in sky if s is not None]
    if len(sky) < 2:
        sys.exit("fewer than 2 points on the sky")
    t0 = sky[0][0]
    h = np.array([(t - t0).total_seconds() / 3600 for t, _ in sky])
    fx = np.polyfit(h, [s[0] for _, s in sky], 1)
    fy = np.polyfit(h, [s[1] for _, s in sky], 1)
    r0 = np.hypot(*sky[-1][1]) / 960
    print(f"{args.src} track: {len(sky)} points, last at {r0:.2f} Rsun, "
          f"{np.hypot(fx[0], fy[0]) / 960:.2f} Rsun/h")
    start, end = args.since or sky[0][0], args.until or sky[-1][0]
    paths = frame_paths(start - CADENCE * (BG_FRAMES + BG_SKIP + 1), end + timedelta(minutes=1))
    if not paths:
        sys.exit(f"no {INSTRUMENT.label} frames on disk for {start:%Y-%m-%d %H:%M}..{end:%H:%M}")
    seq = Sequence(paths)
    stacks = {r: stackcheck.Stack(r=r) for r in (2, 4, 6)}
    for i, t in enumerate(seq.times):
        if t < start - CADENCE or t > end:
            continue
        k = (t - t0).total_seconds() / 3600
        tx, ty = np.polyval(fx, k), np.polyval(fy, k)
        if INSTRUMENT.telescope in ARCSEC_PX:
            sx, sy = INSTRUMENT.sun_xy
            x, y = sx + tx / ARCSEC_PX[INSTRUMENT.telescope], sy - ty / ARCSEC_PX[INSTRUMENT.telescope]
        else:
            path = _frame_near(INSTRUMENT, t)
            if path is None:
                continue
            w, Hw, _ = _wcs(path)
            px, py = w.wcs_world2pix([[(tx / 3600) % 360.0, ty / 3600]], 0)[0]
            x, y = float(px), float(Hw - 1 - py)
        sig = seq.significance(i)
        vals = [stackcheck.peak(sig, x, y, r) for r in (2, 4, 6)]
        for r in (2, 4, 6):
            stacks[r].add_frame(sig, x, y, t)
        print(f"  {t:%m-%d %H:%M} at ({x:.0f},{y:.0f}): peak within 2/4/6 px "
              + " ".join("off" if not np.isfinite(v) else f"{v:.1f}" for v in vals))
    for r, s in stacks.items():
        print(f"{INSTRUMENT.label} stack within {r} px: {s.summary()}")


if __name__ == "__main__":
    sys.exit(main())
