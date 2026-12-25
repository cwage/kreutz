"""When was the corona busiest? Over every day of frames on disk, one
frame an hour or so, binned BIN x BIN: how much of the field brightened
since the frame before (the running difference, as a fraction of the
frame, over RISE), and by how much. A coronal mass ejection is a front
of that sweeping out over hours; the hours are merged into events
(JOIN_H apart or less) and listed by the area at their peak.

    docker compose run --rm -T -w /srv -e PYTHONPATH=/srv -e KREUTZ_INSTRUMENT=c3 -v $PWD/scripts:/srv/scripts:ro --entrypoint python kreutz scripts/cme-scan.py [--top 12] [--json /data/scratch/cme-c3.json]

Prints the events: first and last hour, the hour of the peak, the
share of the field brightened then, and the sum of that share over the
event's hours (how big and how long). What isn't an eruption also
brightens the field: on CCOR-1 the hours about Earth's shadow each
night, on C2 and C3 the day SOHO turns half round, a frame with blocks
missing. A frame whose level is off the day's by 10% is skipped, and the
list is for looking at, not a catalogue.
"""
import argparse
import json
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

warnings.simplefilter("ignore")

from kreutz.frames import INSTRUMENT, L1B, frame_paths, frame_time, load  # noqa: E402

BIN = 16
RISE = 0.04  # a binned px counts when it is this fraction brighter than the frame before
STEP_MIN = 60
JOIN_H = 6


def binned(d):
    h, w = d.shape[0] // BIN * BIN, d.shape[1] // BIN * BIN
    return np.nanmean(d[:h, :w].reshape(h // BIN, BIN, w // BIN, BIN), axis=(1, 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    days = sorted(datetime(int(d.parts[-3]), int(d.parts[-2]), int(d.parts[-1])) for d in L1B.glob("[0-9]*/[0-9]*/[0-9]*"))
    hours, prev = [], None
    for day in days:
        paths, last = [], None
        for p in frame_paths(day, day + timedelta(hours=23, minutes=59, seconds=59)):
            if last is None or frame_time(p) - last >= timedelta(minutes=STEP_MIN - 3):
                paths.append(p)
                last = frame_time(p)
        frames = [(frame_time(p), binned(load(p)[0])) for p in paths]
        if not frames:
            continue
        level = np.array([np.nanmedian(b) for _, b in frames])
        for (t, b), lv in zip(frames, level):
            if abs(lv / np.median(level) - 1) > 0.1:
                prev = None
                continue
            if prev is not None and t - prev[0] <= timedelta(minutes=2 * STEP_MIN):
                rel = (b - prev[1]) / np.where(prev[1] > 0, prev[1], np.nan)
                ok = np.isfinite(rel)
                if ok.sum() > 100:
                    up = rel[ok] > RISE
                    hours.append((t, float(up.mean()), float(rel[ok][up].mean()) if up.any() else 0.0))
            prev = (t, b)
        print(f"{day:%Y-%m-%d} {len(frames)} frames", flush=True)
    events = []
    for t, area, rise in hours:
        if area < 0.02:
            continue
        if events and t - events[-1]["last"] <= timedelta(hours=JOIN_H):
            e = events[-1]
            e["last"], e["sum"] = t, e["sum"] + area
            if area > e["area"]:
                e["area"], e["peak"], e["rise"] = area, t, rise
        else:
            events.append(dict(first=t, last=t, peak=t, area=area, rise=rise, sum=area))
    events.sort(key=lambda e: -e["sum"])
    print(f"\n{INSTRUMENT.label}: {len(hours)} hours compared over {len(days)} days; {len(events)} events; the {args.top} largest")
    for e in events[:args.top]:
        print(f"  {e['first']:%Y-%m-%d %H:%M} to {e['last']:%m-%d %H:%M}  peak {e['peak']:%m-%d %H:%M}  {e['area']:.0%} of the field up "
              f"{e['rise']:.0%} on average  (summed {e['sum']:.2f})")
    if args.json:
        args.json.write_text(json.dumps([{k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in e.items()} for e in events], indent=1))


if __name__ == "__main__":
    main()
