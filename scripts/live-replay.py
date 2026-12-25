"""Replay the live watcher (kreutz.live's main loop, unchanged) over a past
stretch as it saw it: a simulated clock, only the frames that had landed
on disk by each moment (their file times), no downloads, notifications,
renders or report lookups, and its log, state and alerts in a scratch
directory. --restart-at stops it and starts it again from its saved state
at those times, as a container restart would. For a live decision that a
clean re-search doesn't reproduce (Ujfalussy's C2 comet of 2026-11-13: a
replay of the windows chained it by 08:48, the watcher never did).

    docker compose run --rm -T -e KREUTZ_INSTRUMENT=c2 -w /srv -e PYTHONPATH=/srv -v $PWD/scripts:/srv/scripts:ro --entrypoint python kreutz scripts/live-replay.py --from 2026-11-13T08:24:30 --to 2026-11-13T09:30 --restart-at 2026-11-13T08:29:40 --args "--n 4 --threshold 5.5"

The watcher's own output goes to stderr with the frames' times; its
files go under a new --out (default data/replay/<instrument>-<from>),
with the instrument's known.jsonl copied in so the replay
remembers what the watcher remembered: the memories of objects seen
before --from (a memory made since of the stretch replayed, such as a
rejection, would hide the very object being replayed).
--chains-near X Y prints, after each window, the chains whose newest
candidate is within --near-r px (60) of (X, Y).
--as-of uses dated lane samples and reports from before each simulated
day and checks new candidates against the reports posted by that moment.
The report archive is local. Its scrape time, feed outages and subsequent
edits to reports cannot be reconstructed.
--raw-from recomputes maps for exposures from this UTC time onward.
All new maps, including any missing from the archive, stay under --out.
--mirrored models a separate frame sync for --review-pages. It makes
files available at the first local check after their on-disk timestamps.
--elapsed advances the simulated clock by processing time as well as
the poll intervals. The default advances only at polls for reproducible
comparisons. Neither mode charges time for downloads or delivery.
"""
import argparse
import json
import shlex
import sys
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import monotonic

warnings.simplefilter("ignore")

from kreutz import DATA, frames, live, orbitsearch, page  # noqa: E402
from kreutz.audit import records  # noqa: E402
from kreutz.instrument import CURRENT as INSTRUMENT  # noqa: E402
from kreutz.score import utc  # noqa: E402


class Stop(Exception):
    pass


class Clock:
    """Skip the idle intervals. Optionally count the actual work between them."""
    def __init__(self, start, elapsed):
        self.base = start
        self.started = monotonic() if elapsed else None

    def now(self):
        if self.started is None:
            return self.base
        return self.base + timedelta(seconds=monotonic() - self.started)


def map_paths(out, raw_from):
    """Read existing maps for the warm-up. Keep replay-specific maps
    private since the available background exposures can differ."""
    original = frames._cache_path

    def path(raw):
        shared = original(raw)
        local = out / "sig" / shared.relative_to(frames.SIG_CACHE)
        if raw_from is not None and frames.frame_time(raw) >= raw_from:
            return local
        if local.exists() or not shared.is_file():
            return local
        return shared

    return path


def prior_samples(rows, day):
    """The bundled sample file can include the very track under test."""
    return [s for s in rows if len(s) > 5 and s[5] and s[5][:10] < day]


def prior_memories(directory, start, as_of):
    """A memory's time is the exposure. An alert or veto on that
    exposure may still be in the future at the start of this replay."""
    decisions: dict[tuple, datetime] = {}
    if as_of:
        for r in records(directory / "log.jsonl"):
            if r.get("decided_utc") and r.get("last"):
                key = r["last"], r.get("x"), r.get("y")
                t = utc(r["decided_utc"])
                decisions[key] = min(t, decisions.get(key, t))
    for m in records(directory / "known.jsonl"):
        if not m.get("time") or utc(m["time"]) >= start:
            continue
        key = m["time"], m.get("x"), m.get("y")
        if not as_of or decisions.get(key, datetime.max) < start:
            yield m


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--from", dest="start", type=utc, required=True, help="UTC")
    ap.add_argument("--to", dest="end", type=utc, required=True, help="UTC")
    ap.add_argument("--restart-at", type=utc, nargs="*", default=[], help="UTC")
    ap.add_argument("--args", default="", help="the watcher's arguments, e.g. \"--n 4 --threshold 5.5\"")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--as-of", action="store_true", help="use only reports already posted at replay time")
    ap.add_argument("--raw-from", type=utc, help="recompute maps from this exposure time (UTC)")
    ap.add_argument("--mirrored", action="store_true", help="model a separate sync delivering frames between polls")
    ap.add_argument("--elapsed", action="store_true", help="include elapsed processing time in the clock")
    ap.add_argument("--chains-near", type=float, nargs=2, metavar=("X", "Y"))
    ap.add_argument("--near-r", type=float, default=60.0, help="px, for --chains-near (default 60)")
    args = ap.parse_args()
    if args.end <= args.start:
        ap.error("--to must be later than --from")
    if any(not args.start < t < args.end for t in args.restart_at):
        ap.error("each --restart-at must lie between --from and --to")
    out = args.out or DATA / "replay" / f"{INSTRUMENT.key}-{args.start:%Y%m%dT%H%M}"
    if out.exists():
        ap.error(f"{out} already exists, choose a new --out")
    (out / "alerts").mkdir(parents=True)
    if (live.LIVE / "known.jsonl").exists():
        with open(out / "known.jsonl", "w") as dst:
            for memory in prior_memories(live.LIVE, args.start, args.as_of):
                dst.write(json.dumps(memory) + "\n")

    clock: Clock

    class SimDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            t = clock.now()
            return t.replace(tzinfo=timezone.utc).astimezone(tz) if tz else t

    def landed(p):
        return datetime.fromtimestamp(Path(p).stat().st_mtime, timezone.utc).replace(tzinfo=None)

    frames._cache_path = map_paths(out, args.raw_from)
    # Orbit and sky matches use a separate directory listing, including
    # the other CCOR. A late header can't be used to identify a comet yet.
    real_near = orbitsearch._frame_near
    def visible_near(inst, t, *, available=None):
        now = clock.now()
        return real_near(inst, t, available=lambda p: landed(p) <= now and (available is None or available(p)))

    orbitsearch._frame_near = visible_near

    real_frame_paths = live.frame_paths
    def visible_frames(a, b):
        now = clock.now()
        return [p for p in real_frame_paths(a, b) if landed(p) <= now]

    live.frame_paths = visible_frames
    # vet.same_as_yesterday normally has its own frame_paths reference.
    # A late delivery from the previous day is invisible here too.
    real_ghost = live.same_as_yesterday

    def same_as_yesterday(seq, last, x, y, vx, vy, paths=visible_frames):
        return real_ghost(seq, last, x, y, vx, vy, paths=paths)

    live.same_as_yesterday = same_as_yesterday
    live.datetime = SimDatetime  # type: ignore[misc]  # substitute the simulated clock for the module's datetime class
    live.sync = lambda since: 0
    live.latest_reports = lambda: []
    if args.as_of:
        from functools import lru_cache
        from kreutz import lane, lanesamples
        from kreutz.shortlist import all_reports
        archive = sorted(all_reports(), key=lambda r: r["posted_utc"])

        @lru_cache(maxsize=2)
        def samples(day):
            # The live field is built once per UTC day. Exclude the whole
            # day even when the replay starts halfway through it.
            prior = [r for r in archive if r["posted_utc"][:10] < day]
            return lanesamples.from_reports(quiet=True, reports=prior)

        def visible():
            now = clock.now().isoformat(timespec="seconds") + "Z"
            return [r for r in archive if r["posted_utc"] <= now][-60:][::-1]

        lane._report_samples = lambda: samples(clock.now().date().isoformat())
        real_samples = lane.lane_samples
        lane.lane_samples = lambda when=None: prior_samples(real_samples(when), clock.now().date().isoformat())
        live.latest_reports = visible
        # Other watchers' current files include matches made in the future.
        live.our_sightings = lambda first, last: []
    page.write = lambda root=None: None
    live.LIVE = out

    if args.chains_near:
        import numpy as np
        real_write_status = live.write_status
        x0, y0 = args.chains_near

        def write_status(chains, pending, t, *a, **k):
            for ch in chains:
                c = ch[-1]
                if c.get("time", "")[:16] == f"{t:%Y-%m-%dT%H:%M}" and np.hypot(c["x"] - x0, c["y"] - y0) <= args.near_r:
                    print(f"   chain near ({x0:.0f},{y0:.0f}) at {t:%H:%M}: {len(ch)} windows, "
                          + " ".join(f"{d['time'][11:16]}({d['x']:.0f},{d['y']:.0f} v{d['vx']:+.1f},{d['vy']:+.1f} s{d['score']:.1f})"
                                     for d in ch), file=sys.stderr, flush=True)
            return real_write_status(chains, pending, t, *a, **k)
        live.write_status = write_status

    stops = sorted(args.restart_at) + [args.end]

    def sleep(s):
        if clock.now() + timedelta(seconds=s) >= stops[0]:
            raise Stop
        clock.base += timedelta(seconds=s)

    live.time.sleep = sleep
    sys.argv = ["kreutz.live"] + shlex.split(args.args)
    start = args.start
    while stops:
        clock = Clock(start, args.elapsed)
        print(f"== watcher starts at {start:%Y-%m-%d %H:%M:%S} UTC (runs to {stops[0]:%H:%M:%S})",
              file=sys.stderr, flush=True)
        try:
            live.main(replay=True, mirrored=args.mirrored)
        except Stop:
            pass
        start = max(stops.pop(0), clock.now())
    print(f"== replay done; log, state and alerts in {out}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
