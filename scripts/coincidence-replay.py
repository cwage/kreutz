"""Would weak tracks seen by both CCORs at once be worth paging? Replays
archived runs: tracks below the paging threshold in each instrument,
paired across instruments where they agree on the sky.

Stage 1, once per instrument (the instrument's geometry is fixed per process):

    docker compose run --rm -T -e KREUTZ_INSTRUMENT=ccor1 -w /srv -e PYTHONPATH=/srv -v $PWD/scripts:/srv/scripts:ro --entrypoint python kreutz scripts/coincidence-replay.py tracks --kinds n8,orbit8 --from 2026-10-01 --to 2026-11-02

loads the runs (data/runs<tag>/<kind>/*.jsonl, whole days in the span),
keeps candidates at WEAK or better that pass live.py's filters, links them
into tracks of LINK windows (evaluate.tracks), puts every point on the sky
through its frame's WCS (helioprojective deg, and the motion per frame),
tags each track with the reports of any group it matches
(evaluate.matches, shortlist._known_by_position) and with when a track at
the live threshold (STRONG) first fired on the same object, and writes
data/coincide/<instrument>_<from>_<to>.json.

Stage 2, on both:

    ... scripts/coincidence-replay.py pair --from 2026-10-01 --to 2026-11-02 --weak 4.5,5.0,5.5

pairs CCOR-1 and CCOR-2 tracks with points in the same 15-minute slot
within POS_ARCSEC of each other on the sky and moving alike (within
DV_FRAC of the speed), at MIN_SHARED slots or more, and says, per weak
threshold: how many pairs, how many are reported comets (either track
matches a report), how many are neither (per day: the pages it would
cost), and per reported comet when the pair would have fired (the later
of the two tracks reaching LINK windows, at the first shared slot after
that) against the first strong single-instrument track and the report's
first point. The unexplained pairs are listed to look at.
"""

import argparse
import json
import sys
import warnings
from datetime import datetime, timedelta

import numpy as np

warnings.simplefilter("ignore")

from kreutz import DATA  # noqa: E402

WEAK = 4.5      # candidates kept for weak tracks (the runs keep >= 4.5 full, >= 3.5 orbit)
STRONG = 6.0    # the live paging threshold
LINK = 3
POS_ARCSEC = 300.0   # same object seen from Earth and L1: within ~170" for Ruan's of 2026-11-01
DV_FRAC = 0.35
MIN_SHARED = 2
SLOT = timedelta(minutes=15)
OUT = DATA / "coincide"


def stage_tracks(args):
    from kreutz.evaluate import load, matches, report_points, retracted, tracks
    from kreutz.instrument import CURRENT as INSTRUMENT
    from kreutz.lane import field_or_none
    from kreutz.live import LIVE_SPEED_MIN
    from kreutz.orbitsearch import _frame_near, _wcs
    from kreutz.shortlist import FRAME_ROWS, _known_by_position, all_reports
    paths = []
    for kind in args.kinds.split(","):
        for p in sorted((DATA / f"runs{INSTRUMENT.tag}" / kind).glob("*.jsonl")):
            a, b = (datetime.strptime(s, "%Y%m%dT%H%M") for s in p.stem.split("_"))
            if a >= args.start and b <= args.end:
                paths.append(p)
    by_time = load(paths)
    by_time = {t: [c for c in cs if np.hypot(c["vx"], c["vy"]) >= LIVE_SPEED_MIN] for t, cs in by_time.items()
               if args.start <= t < args.end}
    allr = all_reports()
    gone = retracted(allr)
    reps = {}
    for d in sorted({t.date() for t in by_time}):
        for r, pts, posted in report_points(allr, d):
            if len(pts) >= 2 and r["id"] not in gone:
                reps[r["id"]] = (r, pts, posted)
    field = field_or_none((FRAME_ROWS, INSTRUMENT.shape[1]))
    strong = tracks(by_time, STRONG, LINK)

    def sky(t, x, y, vx, vy):
        path = _frame_near(INSTRUMENT, t)
        if path is None:
            return None
        w, H, _ = _wcs(path)
        (a, b), (c, d) = w.wcs_pix2world([[x, H - 1 - y], [x + vx, H - 1 - (y + vy)]], 0)
        return float(a), float(b), float(c - a), float(d - b)

    out = []
    for tr in tracks(by_time, WEAK, LINK):
        pts = []
        for c in tr:
            s = sky(c["t"], c["x"], c["y"], c["vx"], c["vy"])
            if s:
                pts.append({"t": c["t"].isoformat(), "x": c["x"], "y": c["y"], "score": round(c["score"], 1),
                            "tx": s[0], "ty": s[1], "dtx": s[2], "dty": s[3]})
        if len(pts) < LINK:
            continue
        hits = [rid for rid, (r, rpts, _) in reps.items() if matches(tr, rpts) or _known_by_position(tr, [(r, rpts)], field)]
        first_strong = None
        for st in strong:
            if any(abs((a["t"] - b["t"]) / SLOT) < 0.5 and np.hypot(a["x"] - b["x"], a["y"] - b["y"]) <= 15 for a in st for b in tr):
                f = st[LINK - 1]["t"]
                first_strong = min(first_strong or f, f)
        out.append({"points": pts, "fire": tr[LINK - 1]["t"].isoformat(), "max": round(max(c["score"] for c in tr), 1),
                    "reports": hits, "strong": first_strong.isoformat() if first_strong else None})
    meta = {rid: {"reporter": r.get("reporter"), "group": r.get("group"), "telescope": r.get("telescope"),
                  "first": min(p[0] for p in pts).isoformat(), "posted": posted.isoformat() if posted else None}
            for rid, (r, pts, posted) in reps.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{INSTRUMENT.key}_{args.start:%Y%m%d}_{args.end:%Y%m%d}.json"
    f.write_text(json.dumps({"tracks": out, "reports": meta, "days": len({t.date() for t in by_time})}))
    print(f"{INSTRUMENT.label}: {len(out)} weak tracks (>= {WEAK}, {LINK} windows), "
          f"{sum(1 for t in out if t['reports'])} on reported objects -> {f}")


def shared(a, b):
    """[(slot time, arcsec apart)] where tracks a and b are seen in the
    same slot at the same place, moving alike."""
    bt = {round(datetime.fromisoformat(p["t"]).timestamp() / SLOT.total_seconds()): p for p in b["points"]}
    out = []
    for p in a["points"]:
        q = bt.get(round(datetime.fromisoformat(p["t"]).timestamp() / SLOT.total_seconds()))
        if q is None:
            continue
        dt = (datetime.fromisoformat(p["t"]) - datetime.fromisoformat(q["t"])) / SLOT
        d = np.hypot(p["tx"] - (q["tx"] + q["dtx"] * dt), p["ty"] - (q["ty"] + q["dty"] * dt)) * 3600
        va, vb = np.hypot(p["dtx"], p["dty"]), np.hypot(q["dtx"], q["dty"])
        dv = np.hypot(p["dtx"] - q["dtx"], p["dty"] - q["dty"])
        if d <= POS_ARCSEC and dv <= DV_FRAC * max(va, vb):
            out.append((datetime.fromisoformat(p["t"]), d))
    return out


def stage_pair(args):
    tag = f"{args.start:%Y%m%d}_{args.end:%Y%m%d}"
    one, two = (json.loads((OUT / f"{k}_{tag}.json").read_text()) for k in ("ccor1", "ccor2"))
    reports = {**one["reports"], **two["reports"]}
    days = max(one["days"], two["days"])
    for weak in [float(w) for w in args.weak.split(",")]:
        A = [t for t in one["tracks"] if t["max"] >= weak]
        B = [t for t in two["tracks"] if t["max"] >= weak]
        pairs = []
        for a in A:
            a0, a1 = a["points"][0]["t"], a["points"][-1]["t"]
            for b in B:
                if b["points"][-1]["t"] < a0 or b["points"][0]["t"] > a1:
                    continue
                s = shared(a, b)
                if len(s) >= MIN_SHARED:
                    ready = max(datetime.fromisoformat(a["fire"]), datetime.fromisoformat(b["fire"]))
                    after = [t for t, _ in s if t >= ready]
                    fire = after[0] if after else None
                    if fire:
                        pairs.append({"a": a, "b": b, "fire": fire, "sep": float(np.median([d for _, d in s])),
                                      "n": len(s), "reports": sorted(set(a["reports"]) | set(b["reports"]))})
        # one pair per object: pairs firing within 2 h at nearly the same sky place are one
        pairs.sort(key=lambda p: p["fire"])
        objs = []
        for p in pairs:
            q = p["a"]["points"][0]
            for o in objs:
                r = o[0]["a"]["points"][0]
                if abs(p["fire"] - o[0]["fire"]) <= timedelta(hours=2) and \
                        np.hypot(q["tx"] - r["tx"], q["ty"] - r["ty"]) * 3600 <= 3 * POS_ARCSEC:
                    o.append(p)
                    break
            else:
                objs.append([p])
        real = [o for o in objs if any(p["reports"] for p in o)]
        unexp = [o for o in objs if not any(p["reports"] for p in o)]
        print(f"\nweak {weak}: {len(objs)} objects seen by both ({len(pairs)} track pairs); "
              f"{len(real)} reported, {len(unexp)} unexplained ({len(unexp) / days:.2f}/day over {days} days)")
        first = {}
        for o in real:
            for p in o:
                for rid in p["reports"]:
                    first[rid] = min(first.get(rid, p["fire"]), p["fire"])
        strong = {}
        for t in one["tracks"] + two["tracks"]:
            if t["strong"]:
                for rid in t["reports"]:
                    s = datetime.fromisoformat(t["strong"])
                    strong[rid] = min(strong.get(rid, s), s)
        for rid in sorted(first, key=lambda r: reports[r]["first"]):
            m = reports[rid]
            st = strong.get(rid)
            gain = f", {(st - first[rid]).total_seconds() / 3600:+.1f} h on single" if st else ", single never"
            print(f"   {rid:26s} {m['group'] or '':8s} {m['telescope'] or '':6s} {(m['reporter'] or '')[:14]:14s} "
                  f"first point {m['first'][5:16]}: pair {first[rid]:%m-%d %H:%M}{gain}")
        for o in unexp[:40]:
            p = o[0]
            q = p["a"]["points"][0]
            print(f"   unexplained {p['fire']:%m-%d %H:%M}: CCOR-1 ({q['x']:.0f},{q['y']:.0f}) max {p['a']['max']}, "
                  f"CCOR-2 ({p['b']['points'][0]['x']:.0f},{p['b']['points'][0]['y']:.0f}) max {p['b']['max']}, "
                  f"{p['n']} slots, {p['sep']:.0f}\" apart")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=("tracks", "pair"))
    ap.add_argument("--kinds", default="n8,orbit8")
    ap.add_argument("--from", dest="start", type=datetime.fromisoformat, required=True)
    ap.add_argument("--to", dest="end", type=datetime.fromisoformat, required=True)
    ap.add_argument("--weak", default="4.5,5.0,5.5")
    args = ap.parse_args()
    (stage_tracks if args.stage == "tracks" else stage_pair)(args)


if __name__ == "__main__":
    sys.exit(main())
