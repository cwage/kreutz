"""How much earlier could a comet we caught have been caught by stacking
along its own orbit? For each comet a watcher followed (comets.json,
ended, FOLLOWED frames or more): its track is measured from the alert on
(report.measure), a Kreutz orbit fitted to it (perihelion time, node and
argument of perihelion free), and the significance maps stacked along
that orbit backward, in windows of 8, 16 and 24 frames ending at every
frame from BEFORE hours ahead of the alert up to it. Prints when each
window length first reached each threshold, in hours before the alert's
last frame, and the same for NULL copies of the path moved 20-80 px away
(how often noise alone gets there). The orbit is the best any search
could do for that comet, so this is the ceiling on what a shorter,
denser or longer search buys. Read the lead against how long the comet
had been in the field: one alerted far inside it had usually been
alerted before, further out, under another alert's name, and its long
lead is that earlier alert, not a gain. The comets that came in over
the frame's edge are the test: on CCOR-1 those of 2026-10-19, 10-23 and
11-07 stack to 6 in 8 frames 1.8, 2.2 and 0.8 h before their alerts,
bright from their first frames, while the watcher waits for eight.

    docker compose run --rm -T -e KREUTZ_INSTRUMENT=ccor2 -w /srv -e PYTHONPATH=/srv -v $PWD/scripts:/srv/scripts:ro --entrypoint python kreutz scripts/oracle-depth.py
"""
import json
import sys
import warnings
from datetime import datetime, timedelta

import numpy as np

warnings.simplefilter("ignore")

from kreutz import DATA, orbit  # noqa: E402
from kreutz.frames import BG_FRAMES, BG_SKIP, CADENCE, STAR_FRAMES, Sequence, frame_paths  # noqa: E402
from kreutz.instrument import CURRENT as INSTRUMENT  # noqa: E402
from kreutz.orbitsearch import INCLINATION, PERI_A, PERI_B, _wcs, sky_points  # noqa: E402
from kreutz.report import measure  # noqa: E402
from kreutz.search import CLIP_SIGMA  # noqa: E402

FOLLOWED = 20
BEFORE = 10.0   # hours
AHEAD = 24      # frames measured after the alert for the fit
NS = (8, 16, 24)
CUTS = (5.0, 6.0)
NULL = 40
FIT_RMS = 60.0  # arcsec: an orbit that fits the measured track worse than this doesn't follow the comet back
WHERE = "earth" if INSTRUMENT.key == "ccor1" else "l1"
LIVE = DATA / f"live{INSTRUMENT.tag}"


def fit_orbit(ts, tx, ty):
    best = None
    for node in np.arange(-24.0, 18.01, 3.0):
        e0 = orbit.Elements(T=ts[-1] + timedelta(hours=12), node=float(node), peri=float(PERI_A + PERI_B * node), i=INCLINATION)
        try:
            e1, _ = orbit.fit(ts, tx, ty, e0, WHERE, free=("T",))
            e, rms = orbit.fit(ts, tx, ty, e1, WHERE, free=("T", "node", "peri"))
        except Exception:
            continue
        if best is None or rms < best[1]:
            best = (e, rms)
    return best


def along(seq, e, i0, i1, offsets):
    """(len(offsets), i1 - i0 + 1) significance at the orbit's place in each
    frame, best within 1 px, for the path and its moved copies; NaN off the frame."""
    H, W = seq.shape
    out = np.full((len(offsets), i1 - i0 + 1), np.nan)
    for k, i in enumerate(range(i0, i1 + 1)):
        w, _, _ = _wcs(seq.paths[i])
        mx, my = orbit.helioprojective(e, [seq.times[i]], WHERE)
        col, row = w.wcs_world2pix(mx, my, 0)
        sig = np.clip(np.nan_to_num(seq.significance(i), nan=0.0), -CLIP_SIGMA, CLIP_SIGMA)
        for j, (dx, dy) in enumerate(offsets):
            r, c = int(round(row[0] - dy)), int(round(col[0] + dx))
            if 1 <= r < H - 1 and 1 <= c < W - 1:
                out[j, k] = sig[r - 1:r + 2, c - 1:c + 2].max()
    return out


def first_reach(vals, n, cut):
    """Index of the first frame at which the n-frame window ending there
    stacks to cut (frames off the field don't count), or None."""
    for k in range(len(vals)):
        w = vals[max(0, k - n + 1):k + 1]
        w = w[np.isfinite(w)]
        if len(w) >= max(4, n // 2) and w.sum() / np.sqrt(len(w)) >= cut:
            return k
    return None


def main():
    comets = json.load(open(LIVE / "comets.json"))
    comets = comets if isinstance(comets, list) else comets.get("comets", comets)
    rng = np.random.default_rng(1)
    ang, rad = rng.uniform(0, 2 * np.pi, NULL), rng.uniform(20, 80, NULL)
    offsets = [(0.0, 0.0)] + [(float(r * np.cos(a)), float(r * np.sin(a))) for a, r in zip(ang, rad)]
    for c in sorted(comets, key=lambda c: c["first"]):
        if c["kind"] != "ended" or (c.get("frames") or 0) < FOLLOWED:
            continue
        try:
            tr = json.load(open(LIVE / "alerts" / f"{c['name']}.json"))["track"]
        except OSError:
            continue
        a = tr[-1]
        t_alert = datetime.fromisoformat(a["time"])
        warm = CADENCE * (BG_FRAMES + BG_SKIP + STAR_FRAMES + 2)
        paths = frame_paths(t_alert - timedelta(hours=BEFORE) - warm, t_alert + CADENCE * (AHEAD + 1))
        if not paths:
            print(f"{c['name']}: no frames on disk")
            continue
        seq = Sequence(paths)
        i_alert = min(range(len(seq.times)), key=lambda i: abs(seq.times[i] - t_alert))
        pts = measure(seq, i_alert, a["x"], a["y"], a["vx"], a["vy"], back=3, ahead=AHEAD, lost=3)
        ts, tx, ty = sky_points([(t, x, y) for t, x, y, _ in pts])
        if len(ts) < 8:
            print(f"{c['name']}: only {len(ts)} points measured")
            continue
        got = fit_orbit(ts, tx, ty)
        if got is None:
            print(f"{c['name']}: no orbit fits")
            continue
        e, rms = got
        if rms > FIT_RMS:
            print(f"{c['name']}: the orbit through {len(ts)} points fits to {rms:.0f}\" only, not stacked")
            continue
        i0 = next(i for i, t in enumerate(seq.times) if t >= t_alert - timedelta(hours=BEFORE) and i >= BG_FRAMES + BG_SKIP + 1)
        vals = along(seq, e, i0, i_alert, offsets)
        sx, sy = INSTRUMENT.sun_xy
        n_in = int(np.isfinite(vals[0]).sum())
        line = (f"{c['name']} found by {c.get('found_by') or 'search'}, {np.hypot(a['x'] - sx, a['y'] - sy):.0f} px out; orbit through "
                f"{len(ts)} points rms {rms:.0f}\" node {e.node:.1f} peri {e.peri:.1f}; in the field {n_in * CADENCE.total_seconds() / 3600:.1f} h before the alert;")
        for n in NS:
            for cut in CUTS:
                k = first_reach(vals[0], n, cut)
                lead = "never" if k is None else f"{(i_alert - i0 - k) * CADENCE.total_seconds() / 3600:.1f} h"
                nulls = sum(first_reach(v, n, cut) is not None for v in vals[1:])
                line += f" n{n}>={cut:g}: {lead} ({nulls}/{NULL} null);"
        print(line, flush=True)


if __name__ == "__main__":
    sys.exit(main())
