"""A person's verdict on one of this instrument's alerts, for the archive.

    KREUTZ_INSTRUMENT=ccor1 docker compose run --rm -T kreutz kreutz.verdict 20261224T2330_236_167 not-comet "a star coming out from behind the field stop"
    KREUTZ_INSTRUMENT=ccor1 docker compose run --rm -T kreutz kreutz.verdict 20261224T2330_236_167 restore

The Comets tab (kreutz.comets) lists every alert the follow-up confirmed
or a report matched by where it is, and nothing took a confirmation back:
a star the follow-up confirmed on CCOR-1 on 2026-12-24, a satellite glint,
the same stray-light ghost two mornings running, all sat among the comets.
not-comet appends a "rejected" record to the watcher's log.jsonl, marked
"by": "person" with the reason, and rewrites comets.json, so the card goes
at once; restore appends a "restored" record, which hands the alert back
to the watcher's own records. The log keeps both, so the history shows
who decided what and when. A verdict changes nothing the watcher does.
"""

import argparse
import json
from datetime import datetime, timezone

from . import comets
from .comets import LIVE, by_alert

KINDS = {"not-comet": "rejected", "restore": "restored"}


def read_log():
    p = LIVE / "log.jsonl"
    out = []
    for line in open(p) if p.exists() else ():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue  # a line the watcher is still writing
    return out


def record(hist, kind, note, now):
    """The log record for a verdict on the alert whose records are `hist`:
    the alert's own fields, as the watcher logs a decision on it."""
    last = hist[-1]
    rec = {"kind": kind, "decided_utc": now.isoformat(timespec="seconds"),
           "first": hist[0].get("first"), "last": last.get("last"),
           "x": last.get("x"), "y": last.get("y"), "vx": last.get("vx"), "vy": last.get("vy"),
           "alert": hist[0]["alert"], "by": "person"}
    if note:
        rec["note"] = note
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("name", help="the alert, e.g. 20261224T2330_236_167")
    ap.add_argument("verdict", choices=sorted(KINDS))
    ap.add_argument("why", nargs="?", help="the reason, kept in the log (needed for not-comet)")
    args = ap.parse_args(argv)
    if args.verdict == "not-comet" and not args.why:
        ap.error("not-comet needs a reason")
    hist = by_alert(read_log()).get(args.name)
    if not hist:
        raise SystemExit(f"no alert {args.name} in {LIVE / 'log.jsonl'}")
    before = comets.is_comet(hist)
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    rec = record(hist, KINDS[args.verdict], args.why, now)
    with open(LIVE / "log.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    after = comets.is_comet(hist + [rec])
    n = comets.write(now)
    print(f"{args.name}: {'a comet' if before else 'not a comet'} -> {'a comet' if after else 'not a comet'} "
          f"in the archive; {n} comets in {LIVE / comets.OUT}")


if __name__ == "__main__":
    main()
