"""Which of this instrument's past confirmations moved with the stars?
The follow-up confirms on five measured frames along a straight line, and
a star does that perfectly: CCOR-1's off-lane alert of 2026-12-24 23:30 was
confirmed on a star coming out from behind the field stop, (+2.2,0) px a
frame with the stars drifting (+1.9,0), and paged. live.unlikely now
rejects a confirmation moving within vet.STAR_MATCH of the star drift.

For every confirmed file in the live archive this fits the motion of its
report block (the frames it was confirmed on) and compares it with the
star drift then: on CCOR and C3, the drift the watcher measured nearest in
time (the "moves with the stars ... vs drift" entries of known.jsonl); on
C2, which has none, the modeled drift (lasco.star_drift, as
Sequence._modeled_displacement and live.star_drift_at take it). The
watcher measures the drift at the object's own position; the nearest
entry is elsewhere in the field, ~10% off at most. Split by what the
alert turned out to be: matched to a report by where it is, filed false
by the audit, or neither.

    docker compose run --rm -T -e KREUTZ_INSTRUMENT=ccor1 -w /srv -e PYTHONPATH=/srv -v $PWD/scripts:/srv/scripts:ro --entrypoint python kreutz scripts/confirm-star-check.py
"""
import json
import re
import sys
from datetime import datetime, timedelta

import numpy as np

sys.path.insert(0, "/srv")

from kreutz.comets import MATCHED, by_alert, known_of  # noqa: E402
from kreutz.frames import CADENCE  # noqa: E402
from kreutz.lasco import star_drift  # noqa: E402
from kreutz.live import INSTRUMENT, LIVE  # noqa: E402
from kreutz.report import fit  # noqa: E402
from kreutz.vet import STAR_MATCH  # noqa: E402

DRIFT = re.compile(r"vs drift \(([-+.\d]+),([-+.\d]+)\)")


def measured_drifts():
    """[(time, vx, vy)] the watcher measured, from known.jsonl."""
    path = LIVE / "known.jsonl"
    out = []
    if not path.exists():
        return out
    for line in open(path):
        m = DRIFT.search(line)
        if m:
            out.append((datetime.fromisoformat(json.loads(line)["time"]), float(m.group(1)), float(m.group(2))))
    return sorted(out)


def drift_at(t, measured):
    """(vx, vy, how) of the stars at time t, report px a frame."""
    if measured:
        tm, vx, vy = min(measured, key=lambda m: abs(m[0] - t))
        return vx, vy, f"measured {abs(tm - t).total_seconds() / 3600:.0f} h off"
    vr, vc = star_drift(t, {"CDELT1": INSTRUMENT.arcsec_px})
    f = CADENCE.total_seconds() / 86400
    return vc * f, -vr * f, "modeled"


def points_of(conf):
    """[(time, x, y, 0)] of the confirmed file's report block ("HHMM x y"),
    each dated nearest the alert's last window."""
    anchor = datetime.fromisoformat((conf.get("track") or [{}])[-1].get("time") or conf["decided_utc"])
    out = []
    for line in conf.get("report") or []:
        hhmm, x, y = line.split()[:3]
        t = anchor.replace(hour=int(hhmm[:2]), minute=int(hhmm[2:]), second=0, microsecond=0)
        t = min((t + timedelta(days=d) for d in (-1, 0, 1)), key=lambda c: abs(c - anchor))
        out.append((t, float(x), float(y), 0.0))
    return sorted(out)


def main():
    audit = LIVE / "audit.json"
    false = set(json.loads(audit.read_text()).get("false", [])) if audit.exists() else set()
    log = [json.loads(line) for line in open(LIVE / "log.jsonl")] if (LIVE / "log.jsonl").exists() else []
    hist = by_alert(log)
    measured = measured_drifts()
    rows = []
    for p in sorted((LIVE / "alerts").glob("*.confirmed.json")):
        conf = json.loads(p.read_text())
        pts = points_of(conf)
        if len(pts) < 2:
            continue
        vx, vy, _ = fit(pts)
        sx, sy, how = drift_at(pts[-1][0], measured)
        stem = p.name[:-len(".confirmed.json")]
        h = hist.get(stem) or []
        kind = "report" if (known_of(h) or {}).get("how") in MATCHED else "false" if stem in false else "neither"
        rows.append((float(np.hypot(vx - sx, vy - sy)), stem, kind, vx, vy, sx, sy, how))
    print(f"{INSTRUMENT.label}: {len(rows)} confirmations, {len(measured)} measured star drifts; "
          f"rejected under {STAR_MATCH} px/frame from the drift")
    for kind in ("report", "false", "neither"):
        ks = [r for r in rows if r[2] == kind]
        near = [r for r in ks if r[0] < STAR_MATCH]
        print(f"  {kind}: {len(ks)}, {len(near)} within {STAR_MATCH}"
              + (f"; closest {min(r[0] for r in ks):.2f}" if ks else ""))
    for d, stem, kind, vx, vy, sx, sy, how in sorted(rows)[:8]:
        print(f"    {d:5.2f}  {stem:28s} {kind:8s} motion ({vx:+.2f},{vy:+.2f}) stars ({sx:+.2f},{sy:+.2f}) {how}")


if __name__ == "__main__":
    main()
