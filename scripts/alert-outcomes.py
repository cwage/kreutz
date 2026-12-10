"""What did every live alert turn out to be, and what did the alert itself
already say about that? Reads each watcher's alert files, log and audit
(no frames, so it runs anywhere with Python: `python3 scripts/alert-outcomes.py`)
and prints, per instrument, the alerts as real (matched to a report at any
stage), confirmed but unreported, or come to nothing (faded, rejected),
against what was known the moment the alert fired:

  gate     held by a page gate or passed
  z        the alert's own stack (stackcheck)
  frames   distinct frames across the alert's linked windows with a
           per-frame value of --good or more: three windows of a 4-frame
           stack share two frames, so "three windows" can be two frames
  esc      plane-of-sky speed over the escape speed at the projected
           distance from the Sun. Nothing bound to the Sun exceeds 1:
           the true distance is at least the projected one and the true
           speed at least the projected one.

    python3 scripts/alert-outcomes.py [--since 2026-11-01] [--good 3.0] [--list]

--list prints every alert; without it, the tallies and each rule's cost:
how many false alerts it would have dropped at the alert, and which real
ones.
"""
import argparse
import collections
import json
from datetime import datetime
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
# arcsec/px. LASCO's are live.ARCSEC_PX; CCOR-1's is from scripts/cross-check.py's
# WCS distances (666 px = 13.53 Rsun), CCOR-2's 25% coarser (instrument.py).
SCALE = {"ccor1": 19.5, "ccor2": 24.4, "c2": 11.9, "c3": 56.0}
SUN = {"ccor1": (1005.7, 957.1), "ccor2": (1006.3, 985.4), "c2": (510.2, 516.5), "c3": (518.2, 490.5)}
CADENCE_MIN = {"ccor1": 15, "ccor2": 15, "c2": 12, "c3": 12}
RSUN_ARCSEC, RSUN_KM, V_ESC_SURFACE = 960.0, 695700.0, 617.5


def esc_ratio(key, x, y, vx, vy):
    """Sky-plane speed over escape speed at the projected distance."""
    sx, sy = SUN[key]
    r = ((x - sx) ** 2 + (y - sy) ** 2) ** 0.5 * SCALE[key] / RSUN_ARCSEC
    kms = (vx * vx + vy * vy) ** 0.5 * SCALE[key] / RSUN_ARCSEC * RSUN_KM / (CADENCE_MIN[key] * 60)
    return kms / (V_ESC_SURFACE / r ** 0.5), r, kms


def frames_seen(key, track, good):
    """Distinct frames, over the track's windows, whose per-frame value
    reaches `good` in any window; and how many distinct frames there were."""
    best = {}
    t_end = datetime.fromisoformat(track[-1]["time"])
    for p in track:
        per = p.get("per_frame") or []
        back = round((t_end - datetime.fromisoformat(p["time"])).total_seconds() / 60 / CADENCE_MIN[key])
        for i, v in enumerate(per):
            k = back + len(per) - 1 - i
            best[k] = max(best.get(k, -9), v)
    return sum(v >= good for v in best.values()), len(best)


def load(inst, since):
    live = DATA / inst["live"]
    rows = collections.defaultdict(list)
    for line in (live / "log.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("alert"):
            rows[Path(r["alert"]).stem].append(r)
    false = set(json.loads((live / "audit.json").read_text()).get("false", []))
    out = []
    for p in sorted((live / "alerts").glob("*.json")):
        if p.stem.count(".") or p.stem < since.strftime("%Y%m%d"):
            continue
        a = json.loads(p.read_text())
        if "track" not in a:
            continue
        hist = rows.get(p.stem, [])
        kinds = [r["kind"] for r in hist]
        known = a.get("known") or next((r["known"] for r in hist if r.get("known")), None)
        outcome = ("real" if known else "confirmed" if "confirmed" in kinds
                   else "false" if p.stem in false or kinds[-1:] in (["faded"], ["rejected"]) else "open")
        last = a["track"][-1]
        ratio, r, kms = esc_ratio(inst["key"], last["x"], last["y"], last["vx"], last["vy"])
        t0 = next((r["decided_utc"] for r in hist if r["kind"] in ("alert", "reported")), a.get("decided_utc"))
        t1 = next((r["decided_utc"] for r in hist if r["kind"] in ("faded", "rejected")), None)
        out.append(dict(name=p.stem, outcome=outcome, passed=bool(a.get("paged")), gate=a.get("page_gate"),
                        page=a.get("page"), z=(a.get("stack") or {}).get("z"), kinds=kinds, ratio=ratio, r=r, kms=kms,
                        found_by=a.get("found_by"), known=known,
                        min_shown=(datetime.fromisoformat(t1) - datetime.fromisoformat(t0)).total_seconds() / 60
                        if t0 and t1 else None))
        out[-1]["good"], out[-1]["distinct"] = None, None
        out[-1]["track"] = a["track"]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--since", type=datetime.fromisoformat, default=datetime(2026, 10, 1))
    ap.add_argument("--good", type=float, default=3.0)
    ap.add_argument("--min-frames", type=int, default=4)
    ap.add_argument("--esc", type=float, default=1.15)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    for inst in json.loads((DATA / "instruments.json").read_text()):
        alerts = load(inst, args.since)
        for a in alerts:
            a["good"], a["distinct"] = frames_seen(inst["key"], a["track"], args.good)
        by = collections.Counter(a["outcome"] for a in alerts)
        print(f"\n=== {inst['label']}: {len(alerts)} alerts since {args.since:%Y-%m-%d}: "
              + ", ".join(f"{v} {k}" for k, v in by.most_common()))
        for label, test in (("passed the page gates", lambda a: a["passed"]), ("held by a gate", lambda a: not a["passed"])):
            sub = collections.Counter(a["outcome"] for a in alerts if test(a))
            print(f"  {label}: " + (", ".join(f"{v} {k}" for k, v in sub.most_common()) or "none"))
        shown = sorted(a["min_shown"] for a in alerts if a["outcome"] == "false" and a["min_shown"] is not None)
        if shown:
            print(f"  a false alert stays on the page {shown[len(shown) // 2]:.0f} min (median), "
                  f"{shown[int(len(shown) * 0.9)]:.0f} (90th percentile)")
        rules = (
            (f"esc > {args.esc}", lambda a: a["ratio"] > args.esc),
            (f"fewer than {args.min_frames} frames >= {args.good}", lambda a: a["good"] < args.min_frames),
            ("either", lambda a: a["ratio"] > args.esc or a["good"] < args.min_frames),
        )
        for label, rule in rules:
            hit = [a for a in alerts if rule(a)]
            f = sum(a["outcome"] == "false" for a in hit)
            cost = [a for a in hit if a["outcome"] in ("real", "confirmed")]
            print(f"  rule [{label}]: drops {f} of {by['false']} false"
                  + (f", and {len(cost)} real/confirmed: " + ", ".join(
                      f"{a['name']} ({a['outcome']}, esc {a['ratio']:.2f}, {a['good']}/{a['distinct']} frames, z {a['z']})"
                      for a in cost) if cost else ", no real or confirmed one"))
        if args.list:
            for a in alerts:
                who = (a["known"] or {}).get("reporter", "")
                print(f"    {a['name']:28s} {a['outcome']:9s} {'passed' if a['passed'] else 'held':6s} "
                      f"{a['gate'] or '-':7s} z {a['z'] if a['z'] is not None else float('nan'):5.1f} "
                      f"frames {a['good']}/{a['distinct']:<2d} esc {a['ratio']:.2f} "
                      f"({a['r']:.1f} Rsun, {a['kms']:.0f} km/s) {'>'.join(a['kinds'])} {who}")


if __name__ == "__main__":
    main()
