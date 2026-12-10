"""The straight-line search over the whole annulus, in any direction: what
would a search for comets off the Kreutz lane turn up? As kreutz.run, but
with the sector opened to the full circle and no limit on the heading
(search.ANGLE_*, search.HEADING_*), writing every candidate at LOOSE or
better to data/runs<tag>/annulus<N>/<start>_<end>.jsonl with its window's
last frame time and where it is about the Sun.

    docker compose run --rm -T -e KREUTZ_INSTRUMENT=ccor1 -w /srv -e PYTHONPATH=/srv -v $PWD/scripts:/srv/scripts:ro --entrypoint python kreutz scripts/annulus-run.py 2026-08-02 [2026-08-02T12:00] [--n 8]

About six times the sector's pixels, so about six times kreutz.run's
time per window.
"""
import argparse
import json
import sys
import time
import warnings
from dataclasses import asdict
from datetime import datetime, timedelta

import numpy as np

warnings.simplefilter("ignore")

from kreutz import DATA, search  # noqa: E402
from kreutz.frames import BG_FRAMES, BG_SKIP, CADENCE, INSTRUMENT, STAR_FRAMES, Sequence, frame_paths  # noqa: E402

LOOSE = 5.5


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("start", type=datetime.fromisoformat)
    ap.add_argument("end", type=datetime.fromisoformat, nargs="?")
    ap.add_argument("--n", type=int, default=8, help="frames per window")
    args = ap.parse_args()
    search.ANGLE_CENTER, search.ANGLE_MAX = 0.0, 180.0
    search.HEADING_MIN, search.HEADING_MAX = -180.0, 180.0
    end = args.end or args.start + timedelta(days=1)
    warm = CADENCE * (BG_FRAMES + BG_SKIP + STAR_FRAMES + args.n)
    seq = Sequence(frame_paths(args.start - warm, end))
    sx, sy = INSTRUMENT.sun_xy
    out = DATA / f"runs{INSTRUMENT.tag}" / f"annulus{args.n}" / f"{args.start:%Y%m%dT%H%M}_{end:%Y%m%dT%H%M}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    n_win = n_cand = 0
    t0 = time.time()
    with out.open("w") as fh:
        for last, t in enumerate(seq.times):
            if not args.start <= t < end or last < BG_FRAMES + BG_SKIP + args.n:
                continue
            try:
                cands = search.search(seq, last, args.n, LOOSE)
            except (ValueError, OSError) as e:
                print(f"{t:%Y-%m-%d %H:%M}: skipped ({e})", file=sys.stderr)
                continue
            n_win += 1
            for c in cands:
                d = asdict(c)
                d["time"] = t.isoformat()
                d["angle"] = round(float(np.degrees(np.arctan2(-(c.y - sy), c.x - sx))), 1)
                d["r"] = round(float(np.hypot(c.x - sx, c.y - sy)))
                fh.write(json.dumps(d) + "\n")
                n_cand += 1
            fh.flush()
    print(f"{out}: {n_win} windows, {n_cand} candidates at {LOOSE}+, {time.time() - t0:.0f} s", file=sys.stderr)
    print(out)


if __name__ == "__main__":
    main()
