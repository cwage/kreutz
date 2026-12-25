"""The comets a watcher has had, for the status page's Comets tab.

    docker compose run --rm kreutz kreutz.comets
    KREUTZ_INSTRUMENT=ccor2 docker compose run --rm kreutz kreutz.comets

The status page (status.json) is the watcher's last twenty decisions,
most of them vetoes, so a comet is gone from it within hours. This reads
the watcher's whole log (log.jsonl) and writes <live dir>/comets.json:
one record per alert that was a comet, newest first, with its pictures
(a render's, live.pictures, else the alert's own animation), the report
it's matched to, when it was found and confirmed here against when the
report was posted, and how long it was followed. The page groups them
into comets, across instruments, by report.

A comet is an alert the follow-up confirmed and didn't later reject, or
one matched to a report by where it is (position, orbit, sky). A match by
time alone (LASCO's "time+lane") on something that faded isn't one: of
the alerts of 2026-10-24..12-05 filed that way, three on C3 moved at
1.2 to 2 times the escape speed (scripts/alert-outcomes.py).

kreutz.audit writes this for its instrument at the end of every run, so
beside `kreutz.audit --loop` the file is at most half an hour old and
no watcher has to know about it.
"""

import json
import os
import re
import socket
from pathlib import Path

from . import DATA
from .instrument import CURRENT as INSTRUMENT
from .reports import report_url

LIVE = DATA / f"live{INSTRUMENT.tag}"
OUT = "comets.json"
MATCHED = ("position", "orbit", "sky")  # a report matched by where the comet is, not only when
REPORT_STRING = re.compile(r"(.*?)\s*(report_[a-z]+_\d{14})\s*(?:\((\w+)\))?")


def by_alert(log):
    """{alert name: its log records, oldest first} for every alert in a log."""
    out = {}
    for r in log:
        if r.get("alert"):
            out.setdefault(Path(r["alert"]).stem, []).append(r)
    return out


def known_of(hist):
    """The report an alert's records name: the latest match by position,
    orbit or sky, else the latest of any kind, else what an old record's
    'Reporter report_xx_... (CCOR1)' string holds; None if none does."""
    found = [dict(r["known"], how=r["known"].get("how") or r.get("how")) for r in hist if r.get("known")]
    for r in hist:
        m = REPORT_STRING.match(r.get("report") or "") if not r.get("known") else None
        if m:
            found.append({"reporter": m.group(1), "id": m.group(2), "telescope": m.group(3), "how": r.get("how")})
    sure = [k for k in found if k.get("how") in MATCHED]
    return (sure or found or [None])[-1]


def ruled_out(hist):
    """Did a person's last verdict on the alert (kreutz.verdict) take it off?"""
    said = [r for r in hist if r.get("by") == "person"]
    return bool(said) and said[-1]["kind"] == "rejected"


def is_comet(hist):
    """Was this alert a comet: matched to a report by where it is, or
    confirmed by the follow-up and not rejected afterwards. A person's
    verdict (kreutz.verdict, records "by": "person") has the last word:
    not-comet takes it off however it got on, and restore leaves it to the
    watcher's own records again. Nothing rejected a confirmation once it was
    made, so a star confirmed on CCOR-1 on 2026-12-24 sat among the comets."""
    if ruled_out(hist):
        return False
    hist = [r for r in hist if r.get("by") != "person"]
    kinds = [r["kind"] for r in hist]
    if (known_of(hist) or {}).get("how") in MATCHED:
        return True
    return "confirmed" in kinds and "rejected" not in kinds[kinds.index("confirmed"):]


def record(name, hist, files=None, pics=None, gif=True, firsts=None, reports=None):
    """One comet alert for the page. `files` are the alert's own
    (live.alert_files), `pics` its render's pictures (live.pictures),
    `firsts` live.first_finds over the whole log, `reports` {id: report}
    to fill in what an old log record didn't keep (when it was posted,
    its group)."""
    alert, conf = (files or {}).get("alert") or {}, (files or {}).get("confirmed") or {}
    known = known_of(hist)
    if known and known.get("id"):
        r = (reports or {}).get(known["id"]) or {}
        known = {k: r.get(k) for k in ("reporter", "id", "telescope", "posted_utc", "kind", "group")} \
            | {k: v for k, v in known.items() if v is not None} | {"url": report_url(known["id"])}
    found = alert.get("decided_utc") or next((r["decided_utc"] for r in hist if r["kind"] in ("alert", "reported")), None)
    confirmed = conf.get("decided_utc") or next((r["decided_utc"] for r in hist if r["kind"] == "confirmed"), None)
    first_found, first_conf = (firsts or {}).get((known or {}).get("id"), (None, None))
    # the earliest report of the comet anywhere: what the page's lead badge
    # measures against (Yang's CCOR-2 report, 10 h before Boonplod's C2 one
    # that the C2 sighting of 2026-12-18 matched last)
    named = [dict(r["known"]) for r in hist if r.get("known") and (r["known"].get("how") or r.get("how")) in MATCHED]
    for k in named:
        if k.get("id") and not k.get("posted_utc"):
            k["posted_utc"] = ((reports or {}).get(k["id"]) or {}).get("posted_utc")
    named = [k for k in named if k.get("posted_utc")]
    first_report = min(named, key=lambda k: k["posted_utc"]) if named else None
    if first_report and first_report.get("id"):
        first_report = {k: first_report.get(k) for k in ("reporter", "id", "telescope", "posted_utc", "kind", "how")} \
            | {"url": report_url(first_report["id"])}
    last = hist[-1]
    return {
        "name": name, "gif": f"alerts/{name}.gif" if gif else None, "pictures": pics,
        "first": min(r["first"] for r in hist), "last": max(r["last"] for r in hist),
        "frames": max((r.get("frames") or 0 for r in hist), default=0) or None,
        "history": [{"kind": r["kind"], "decided_utc": r["decided_utc"]} for r in hist],
        "kind": last["kind"], "where": last.get("where"), "decided_utc": last["decided_utc"],
        "x": hist[0]["x"], "y": hist[0]["y"],
        "report": known, "first_report": first_report, "found_utc": found, "confirmed_utc": confirmed,
        "first_found_utc": min(filter(None, (first_found, found)), default=None),
        "first_confirmed_utc": min(filter(None, (first_conf, confirmed)), default=None),
        "z": (alert.get("stack") or {}).get("z"), "found_by": alert.get("found_by"),
    }


def cached_reports():
    """{id: report} over the reports on disk (data/reports, which the
    audit loop refreshes daily); empty without any."""
    out = {}
    for p in sorted((DATA / "reports").glob("*.jsonl")):
        for line in open(p):
            try:
                r = json.loads(line)
                out[r["id"]] = r
            except (ValueError, KeyError):
                continue
    return out


def build(now):
    """The comets.json of this instrument's watcher, as a dict."""
    from .live import alert_files, first_finds, pictures  # heavy, and only this needs it
    log = []
    p = LIVE / "log.jsonl"
    for line in open(p) if p.exists() else ():
        try:
            log.append(json.loads(line))
        except ValueError:
            continue
    firsts, reports = first_finds(log), cached_reports()
    alerts = by_alert(log)
    out = [record(name, hist, alert_files(name), pictures(name), (LIVE / "alerts" / f"{name}.gif").exists(),
                  firsts, reports)
           for name, hist in alerts.items() if is_comet(hist)]
    out.sort(key=lambda c: c["first"], reverse=True)
    # The page also takes a comet decided since this was written from the
    # watcher's status.json, whose recent records may not hold the verdict
    # yet: after not-comet the star of 2026-12-24 came back from there.
    ruled = sorted(name for name, hist in alerts.items() if ruled_out(hist))
    return {"instrument": INSTRUMENT.label, "updated_utc": now.isoformat(timespec="seconds"), "comets": out,
            "not_comets": ruled}


def write(now=None):
    """Write <live dir>/comets.json; returns how many comets it lists."""
    from datetime import datetime, timezone
    d = build(now or datetime.now(timezone.utc).replace(tzinfo=None))
    # own temporary file, then a rename: the page may be reading (page._write)
    tmp = LIVE / f".{OUT}.{socket.gethostname()}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(d, indent=1))
    tmp.replace(LIVE / OUT)
    return len(d["comets"])


def main():
    if not LIVE.is_dir():
        raise SystemExit(f"no watcher directory {LIVE}")
    print(f"{INSTRUMENT.label}: {write()} comets in {LIVE / OUT}")


if __name__ == "__main__":
    main()
