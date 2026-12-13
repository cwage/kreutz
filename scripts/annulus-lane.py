"""The lane pass's share of a whole-annulus run (scripts/annulus-run.py):
the candidates in the day's Kreutz sector heading at the Sun as the lane
search keeps them (search.HEADING_MIN..HEADING_MAX), written as a run of
their own, so that runs at different window lengths made over the same
days compare through scripts/threshold-replay.py.

    docker compose run --rm -T -e KREUTZ_INSTRUMENT=c2 -w /srv -e PYTHONPATH=/srv -v $PWD/scripts:/srv/scripts:ro --entrypoint python kreutz scripts/annulus-lane.py annulus8 lane8a
"""
import json
import sys
import warnings

import numpy as np

warnings.simplefilter("ignore")

from kreutz import DATA, lane, search  # noqa: E402
from kreutz.instrument import CURRENT as INSTRUMENT  # noqa: E402

src, dst = (DATA / f"runs{INSTRUMENT.tag}" / a for a in sys.argv[1:3])
dst.mkdir(exist_ok=True)
sx, sy = INSTRUMENT.sun_xy
for p in sorted(src.glob("*.jsonl")):
    sector, kept, n = {}, [], 0
    for line in open(p):
        c = json.loads(line)
        n += 1
        t = c.get("time") or c.get("t")
        d = t[:10]
        if d not in sector:
            from datetime import datetime
            sector[d] = lane.season_sector(datetime.fromisoformat(d + "T12:00:00"), (sx, sy))
        c0, half = sector[d]
        a = np.degrees(np.arctan2(-(c["y"] - sy), c["x"] - sx))
        to_sun = np.degrees(np.arctan2(sy - c["y"], sx - c["x"]))
        head = (np.degrees(np.arctan2(c["vy"], c["vx"])) - to_sun + 180) % 360 - 180
        if abs((a - c0 + 180) % 360 - 180) <= half and search.HEADING_MIN <= head <= search.HEADING_MAX:
            kept.append(line)
    open(dst / p.name, "w").writelines(kept)
    print(f"{p.name}: {len(kept)} of {n} candidates in the lane")
