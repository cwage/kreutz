"""How fast do real comets cross the sky, against the escape speed at their
distance from the Sun? A comet bound to the Sun moves at most at the escape
speed there, sqrt(2GM/r); its distance from the Sun is at least its
distance on the sky, and its speed across the sky at most its speed, so
its sky speed over the escape speed at its sky distance is at most 1 (to
within the observer's 1-2% off 1 AU). Anything well past that isn't a comet
near the Sun: a chain of particle hits, a CME blob, noise linked across
windows.

For this instrument, prints that ratio for every report on its telescope
(the reporters' own points, over spans of at least --span minutes, the
largest per report) and for every alert in the live archive (the alert's
own track, first window to last, as live.escape_ratio measures it),
split by what the alert turned out to be: a comet (matched to a report by
where it is, or confirmed and not rejected) or a false alert (audit.json).

    docker compose run --rm -T -e KREUTZ_INSTRUMENT=c3 -w /srv -e PYTHONPATH=/srv -v $PWD/scripts:/srv/scripts:ro --entrypoint python kreutz scripts/escape-check.py [--span 30] [--top 15]
"""
import argparse
import json
import sys
from datetime import datetime, timedelta

import numpy as np

sys.path.insert(0, "/srv")

from kreutz.comets import is_comet, by_alert  # noqa: E402
from kreutz.evaluate import point_times, report_points, retracted  # noqa: E402
from kreutz.live import INSTRUMENT, LIVE, escape_ratio_of  # noqa: E402
from kreutz.shortlist import all_reports  # noqa: E402


def report_ratios(span):
    """[(largest ratio over spans >= span, report id, its points' first time)]."""
    reps = [r for r in all_reports() if r.get("telescope") == INSTRUMENT.telescope and len(r.get("points") or []) >= 2]
    gone = retracted(all_reports())
    out = []
    for r in reps:
        if r["id"] in gone:
            continue
        ts = point_times(r)
        if not ts:
            continue
        got = report_points([r], ts[0].date())
        if not got:
            continue
        _, pts, _ = got[0]
        best = None
        for i, (t0, x0, y0) in enumerate(pts):
            j = next((j for j in range(i + 1, len(pts)) if pts[j][0] - t0 >= timedelta(minutes=span)), None)
            if j is None:
                break
            ratio = escape_ratio_of([(t0, x0, y0), pts[j]])
            if ratio is not None and (best is None or ratio > best):
                best = ratio
        if best is not None:
            out.append((best, r["id"], pts[0][0]))
    return out


def alert_ratios():
    """{"comet"|"false"|"other": [(ratio, alert name)]} over the live archive."""
    audit = LIVE / "audit.json"
    false = set(json.loads(audit.read_text()).get("false", [])) if audit.exists() else set()
    log = [json.loads(line) for line in open(LIVE / "log.jsonl")] if (LIVE / "log.jsonl").exists() else []
    hist = by_alert(log)
    out = {"comet": [], "false": [], "other": []}
    for p in sorted((LIVE / "alerts").glob("*.json")):
        if p.name.endswith(".confirmed.json"):
            continue
        try:
            a = json.loads(p.read_text())
        except ValueError:
            continue
        if not isinstance(a, dict):  # the oldest alert files are a bare track
            a = {"track": a}
        track = [(datetime.fromisoformat(c["time"]), c["x"], c["y"]) for c in a.get("track") or []]
        if len(track) < 2:
            continue
        ratio = escape_ratio_of([track[0], track[-1]])
        if ratio is None:
            continue
        kind = "comet" if p.stem in hist and is_comet(hist[p.stem]) else "false" if p.stem in false else "other"
        out[kind].append((ratio, p.stem))
    return out


MARGINS = (1.5, 2.0, 2.5, 3.0)


def summary(name, rs, top):
    if not rs:
        print(f"{name}: none")
        return
    v = np.array([r[0] for r in rs])
    print(f"{name}: {len(v)}; ratio median {np.median(v):.2f}, 95th {np.percentile(v, 95):.2f}, "
          f"99th {np.percentile(v, 99):.2f}, max {v.max():.2f}; over " + ", ".join(f"{m}: {(v > m).sum()}" for m in MARGINS))
    for r in sorted(rs, reverse=True)[:top]:
        print(f"   {r[0]:5.2f}  {r[1]}" + (f"  {r[2]:%Y-%m-%d %H:%M}" if len(r) > 2 else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--span", type=int, default=30, help="minutes: the shortest stretch of a report measured")
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()
    print(f"{INSTRUMENT.label}")
    summary(f"reports (spans of {args.span}+ min)", report_ratios(args.span), args.top)
    for kind, rs in alert_ratios().items():
        summary(f"alerts, {kind}", rs, args.top)


if __name__ == "__main__":
    main()
