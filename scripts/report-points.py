"""What do our significance maps hold at a report's own points? For each
report id of this instrument: the peak within R px of every reported point
in the frame taken at its time (converted to our frame as the matcher
converts it), and their sum over sqrt(n), the stack along the reporter's
clicks with no motion fitted and no frame added that the reporter didn't
measure. A comet a person saw frame by frame reads 2-3 or more a point;
noise within R=2 px reads about 1.

    docker compose run --rm -T -e KREUTZ_INSTRUMENT=c2 -w /srv -e PYTHONPATH=/srv -v $PWD/scripts:/srv/scripts:ro --entrypoint python kreutz scripts/report-points.py report_zy_20261202091003 ...
    ... scripts/report-points.py --verdict MISS      (every report the audit gives that verdict)
"""
import json
import sys
import warnings
from datetime import datetime

import numpy as np

warnings.simplefilter("ignore")

from kreutz import DATA  # noqa: E402
from kreutz.evaluate import INSTRUMENT, report_points  # noqa: E402
from kreutz.frames import BG_FRAMES, BG_SKIP, CADENCE, STAR_FRAMES, Sequence, frame_paths  # noqa: E402
from kreutz.search import CLIP_SIGMA  # noqa: E402
from kreutz.shortlist import all_reports  # noqa: E402

R = 2
args = sys.argv[1:]
reps = {r["id"]: r for r in all_reports()}
if args[:1] == ["--verdict"]:
    verdicts = json.load(open(DATA / f"live{INSTRUMENT.tag}" / "audit.json"))["verdicts"]
    ids = [k for k, v in verdicts.items() if v == args[1]]
else:
    ids = args
for rid in ids:
    r = reps.get(rid)
    if r is None:
        print(f"{rid} not in the report archive")
        continue
    got = report_points([r], datetime.strptime(r["posted_utc"], "%Y-%m-%dT%H:%M:%SZ").date())
    if not got:
        print(f"{rid} no points for {INSTRUMENT.label}")
        continue
    _, pts, _ = got[0]
    who = f"{rid} {r.get('reporter', '?')[:18]:18s} {(r.get('group') or 'no group')[:9]:9s} {r.get('kind', '')[:16]:16s}"
    try:
        seq = Sequence(frame_paths(pts[0][0] - CADENCE * (BG_FRAMES + BG_SKIP + STAR_FRAMES + 2), pts[-1][0] + CADENCE / 2))
        H, W = seq.shape
        vals = []
        for t, x, y in pts:
            try:
                i = seq.index(t)
            except ValueError:
                continue
            s = np.clip(np.nan_to_num(seq.significance(i)), -CLIP_SIGMA, CLIP_SIGMA)
            r0, c0 = int(round(H - 1 - y)), int(round(x))
            if R <= r0 < H - R and R <= c0 < W - R:
                vals.append(float(s[r0 - R:r0 + R + 1, c0 - R:c0 + R + 1].max()))
    except (ValueError, OSError) as e:
        print(f"{who} frames: {e}")
        continue
    if not vals:
        print(f"{who} none of its {len(pts)} points has a frame")
        continue
    print(f"{who} {len(vals)} of {len(pts)} points: stack {sum(vals) / np.sqrt(len(vals)):5.1f}, median {np.median(vals):.1f} a point  "
          f"[{' '.join(f'{v:.1f}' for v in vals)}]")
