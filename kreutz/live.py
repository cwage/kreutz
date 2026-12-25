"""Watch NOAA's real-time coronagraph feed and stop on the first candidate comet.

    docker compose run --rm kreutz kreutz.live [--threshold 5.5] [--link 3]

Polls the SWPC directory for new L1b frames, files them where the archive
fetcher does (data/ccor1/l1b/YYYY/MM/DD/), and searches each new window as
it lands. Candidates are linked across windows exactly as in evaluate.py;
when a track fires it's checked against Sungrazer's latest reports: one
somebody already reported is noted as such; a track isn't raised twice
(data/live/known.jsonl). Either way the track is written to
data/live/alerts/<time>.json with a crop animation beside it, and the
object is then measured in each new frame (report.py); once it has been
seen in five frames a second, "confirmed" file is written with the report
block ready to paste into Sungrazer's form, and it keeps being followed
until it's lost. A track that fires is vetted first (vet.py): followed
back through the raw frames, it's dropped as a star if it moves with the
star drift, as stationary if it doesn't move, as off-lane if its
motion runs more than lane.FLOW_ANGLE from the Kreutz flow there, as a
ghost if the same pixels held the same rise and fall at this time
yesterday (vet.same_as_yesterday: the eclipse-season stray light comes
back daily), and as a line if its brightest frame shows a streak rather
than a point (vet.line_like), or its own stack is a line (vet.line_stack:
CCOR-2's radial stray-light stripes move exactly like a sungrazer). A
follow-up is rejected rather than confirmed when its measured frames
don't lie on a line, don't move, or run against the lane; the
eclipse-season glare feature that was confirmed on 2026-10-11 fails all
three. Every outcome (alert, star, stationary, off-lane, already
reported, confirmed, rejected, faded, ended, ghost, line) is appended to
data/live/log.jsonl with the wall-clock time it was decided, which is
what score.py turns into a table of leads and lags against the reports.

data/live/state.json is rewritten after every window too: the windows
searched, the open chains and the follow-ups. A restart loads it and
carries on from the last window instead of re-searching the whole span,
and an object being followed keeps being measured and rendered. State
older than the span is ignored, so a long-stopped watcher starts clean.

data/live/status.json is rewritten after every window: open chains,
objects being followed with their stage (candidate at three windows,
confirmed at five frames) and whether and by whom they're already
reported, and the recent decisions. data/live/status.html reads it:

    python -m http.server -d data 8000   # then http://localhost:8000/live/status.html

On CCOR-1 and CCOR-2 a report, from either of them, is matched to a
track by one Kreutz orbit through both ("by orbit"). LASCO's reports
can't be: a track in the Kreutz lane (lane.in_lane) while LASCO has a
Kreutz comet in view counts as that comet, matched "by time+lane"; the
alert for anything else lists such reports as a hint. A LASCO track
where one of our other watchers saw a reported comet, at the same place
on the sky at about the same time, is that comet ("by sky", sighted).

--review-pages selects promising weak tracks for a visual check on CCOR-2.
On C2 it checks a missed first window against five later exposures.
Each REVIEW is distinct from a REPORT and leaves follow-up unchanged.
With both --shortlist and --orbit-threshold, it also checks short arcs
that follow a trial orbit and are visible in all seven contributing frames.
For an eight-frame shortlist a pair can qualify early if the same
velocity wins twice with signal in all nine frames. A single weak
window needs supporting signal in four earlier exposures outside it.
--notify CMD runs CMD with the alert's .json path appended, e.g.
--notify "python -m kreutz.notify" to post to an ntfy topic (notify.py);
it's the command's job to be quiet about known comets, and about
candidates that don't move like a sungrazer: the alert file carries
"heading_deg", how far off straight at the Sun the track points, and
"paged", whether that's within PAGE_HEADING at the instrument's
page_speed or more (pageworthy). One that isn't is searched, followed,
pictured and listed like any other, just not paged until it's confirmed.
Every real alert so far was within 14 degrees of sunward at 4 px/frame or
more; the satellite of 2026-10-21 07:00 was 24 off, and the false alerts
scatter out to 90. (This replaced a gate on distance to the archived
Kreutz tracks, which the stream outgrows: the comet of 2026-10-21 11:00,
Ruan's, ran 273 px from the nearest track, and its first page was held
back for 15 minutes.) "lane_px", that distance, is still written for
the record. C2 pages on it instead of the heading (page_lane_px, "page_gate":
"lane"): its comets curve in, and four of its nine real ones pointed
22-42 deg off sunward. CCOR-2 and C3 page on the angle between the
motion and the lane's flow where a lane sample is near (page_flow_px,
PAGE_FLOW, "page_gate": "flow", "flow_deg"), and on the heading farther
out: their comets' heading drifts with the season (CCOR-2's from 4-9 deg
in October to 25 on 2026-11-22) while the lane follows it. On CCOR-1 a pageworthy track must also fit a Kreutz family
orbit (orbitsearch.orbit_of) to OFF_ORBIT_RMS, or it's "off_orbit" and
held the same way, with "orbit_rms" written. Replayed over CCOR-1's
alerts of 2026-10-08..28, every one matched to a CCOR-1 report fit to
49" or better (the worst unexplained one that may be a comet, 382");
the stray-light ghosts and satellites that the heading gate let through
fit to 850" and worse, most to thousands. Not on CCOR-2, where Ruan's real comet of 2026-10-21 fit only
to 513-597" and the recurring diagonal stray-light streak to 4", so the
gate would cost a comet and stop nothing. A fit that can't run doesn't
hold a page. On CCOR-2 a pageworthy track is held instead when a
straight line runs through it in its own stack (vet.through_line, over
LINE_SCORE): the recurring stray-light streak there lies along the
Kreutz lane and slides along itself, so it moves like a sungrazer, fits
a Kreutz orbit, and its stack breaks into pieces too short for
line_stack. Over every CCOR-2 alert of 2026-10-21..28 the comets that
confirmed scored 0.11-0.24, the streak and striping alerts 1.2-5 (both
false pages, 1.6 and 3.4). Not a veto: the streak runs along the lane,
so a comet may cross it, and the follow-up goes on; a confirmation of
a track held this way pages in full. Not on CCOR-1, whose noisier
backgrounds put Collins' comet of 2026-10-20 at 2.0.
--orbit-threshold T adds the orbit-constrained search (orbitsearch.py) to
every window, at threshold T: candidates along Kreutz orbits, which it
finds fainter and earlier than the full search and with fewer false
tracks (CCOR-1, 2026-10-01..24 replayed through these rules at 6.0: 19 of
23 reported comets, 0.2 unexplained pages a day; CCOR-2: 10 of 17, 0.4 a
day, against 1.2 for the full search). Its candidates join the full
search's, less any within orbitsearch.SEP_PX of one, and are linked,
vetted and followed with them. A track made only of orbit candidates is
"found_by": "orbit" in its files, and isn't paged until it's confirmed
unless --orbit-pages is given: a review tier while it proves itself live.
--orbit-long N:T runs the orbit search a second time, over N-frame
windows at threshold T, its candidates added as the first pass's are: a
faint comet adds up over a longer passage before the 8-frame windows
reach the threshold. Replayed over CCOR-1's October (orbit runs at 8 and
16 frames, scripts/window-compare.py), 16:7.0 added no pages and caught
three of 19 reported comets earlier (Wage's of 2026-10-29 by 45 min, two
others by 30 and 12 min); on CCOR-2 the same added 0.25 pages a day, all
at one spot (about 1600,1600) that CCOR-1 doesn't see, for one comet an
hour earlier, so it's left off there.
--short N:T runs the full search a second time, over N-frame windows at
threshold T, its candidates ("found_by": "short") added to the first
pass's, less any within SHORT_SEP_PX of one, and linked, vetted and paged
as they are. A bright comet is at the per-frame clip in every frame from
the one it comes in on, and --n frames of it are two hours on CCOR: the
comet of 2026-10-23 on CCOR-1 was alerted at 11:00 where its own orbit
stacks to 6 by 08:30 (scripts/oracle-depth.py). Replayed over CCOR-1's
2026-08-01..10-06 (the n4 and n8 runs, scripts/window-compare.py), 4:7.0
beside 8 frames at 6.0 caught 46 of 51 reported Kreutz comets where 8
frames alone caught 44, 14 of them earlier (by 1.8 h to 15 min, median
0.8 h), for 3 more pages in 67 days, each a 10-sigma track moving as
the lane does; at 4:6.0 it adds 25 pages.
--off-lane N:T searches the rest of the annulus too, outside the Kreutz
sector and moving any way (search(off_lane=True)), over N-frame windows
at threshold T: the comets of the other groups, and of none, come from
anywhere and may be leaving. Its candidates ("found_by": "off-lane") are
thinned by the CFAR rule on their own and linked with the rest; a track
made of them alone alerts at OFF_LANE_LINK windows, isn't held to the
lane's flow, is dropped beside a planet or when slow (see OFF_LANE_LINK),
and isn't paged until the follow-up confirms it. With it on, a track found
in the sector that doesn't move as the lane does isn't dropped for that
but goes on as an off-lane track, on the same rules, where the pass takes
in the sector as well (instrument.off_lane_whole, LASCO), so a comet
crossing the sector's edge keeps one track.
--render makes a confirmed object's cutouts and pictures (render.py,
style.py) in the background under data/render/<alert name>/, and again
again while the object is still in view (render_every: every
RENDER_EVERY frames early on, then every RENDER_SHARE-th of the passage
so far), so the pictures grow with the passage. Renders run at the
lowest CPU priority.
--keep-days N deletes frames and significance maps more than N days old
(prune), for an always-on watcher on a small disk. The frames directory is
the archive fetcher's too, so don't use it where archive runs keep frames.
Alerts, logs and renders are kept; a pruned day comes back with kreutz.fetch.
"""

import argparse
import json
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path
from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image

from . import DATA, orbit, page, review as visual_review
from .instrument import CURRENT as INSTRUMENT, INSTRUMENTS
from .evaluate import (CFAR_K, FRAME, LINK_DV, MATCH_PX, OTHER_KINDS, lasco_rolled_to_report, links, matches,
                       measures_rolled, moves, other_kreutz, own_report_xy, report_points, retracted)
from .lane import _sky_to_report, build_field, flow_at, in_lane, lane_px, off_flow
from .reports import _fetch, parse, report_url
from .frames import (BG_FRAMES, BG_SKIP, CADENCE, L1B, SIG_CACHE, STAR_FRAMES, Sequence, WindowCache,
                     frame_paths, frame_time)
from .report import MIN_POINTS, RESIDUAL_PER_FRAME, block, fit, inliers, measure
from .review import C2_LATER, TICK_GUESS, TICK_SEEN, display_tile, tile
from .search import MAX_MISSING, R_MIN, consistent, search, search_levels
from .shortlist import FRAME_COLS, FRAME_ROWS, KNOWN_HOURS, _known_by_position
from .orbitsearch import (FAMILIES, SAME_RMS, SEP_PX as ORBIT_SEP_PX, family_rms, joint_rms, orbit_of, orbit_search,
                          search_family, trial_rms)
from .stackcheck import REAL_Z, Stack, line_through, span as stack_span, stack as stack_along
from .vet import STAR_MATCH, STATIONARY, follow, line_like, line_stack, same_as_yesterday, through_line

FEED = INSTRUMENT.feed
POLL_S = 120
LOCAL_CHECK_S = 5
# Live alerts need a body that's clearly moving. The two false alerts of
# 2026-10-06 08:30 were blips at 1.1 and 1.5 px/frame; 10 of 172 CCOR-1
# comet reports (Jul-Aug 2025, Jul-Oct 2026) were slower than 2 when first
# measured, and those speed up as they near the Sun, so they're caught a
# little later rather than missed. The archive search keeps search.SPEED_MIN
# and leans on persist.py instead.
LIVE_SPEED_MIN = 2.0
SHORT_SEP_PX = 12  # a --short candidate this near one of the first pass's is the same object
# --off-lane: a track made of its candidates alone alerts at OFF_LANE_LINK
# windows, not --link, and not at all within PLANET_PX of a planet or
# moving slower than OFF_LANE_SPEED measured in the frames. Over four CCOR-1
# days searched whole (scripts/annulus-run.py, annulus-tracks.py; 8 frames
# at 7.0) the comets off the lane held 19 to 28 windows at 14 (the Meyer
# comets of 2026-08-03 and 09-04, the comet of 12-09), Jupiter made 21 of
# the other 30 tracks, at 10 to 12 within 20 px of where the ephemeris puts
# it, moving 1.4 px/frame where the search gave it 2.5, and of the rest,
# short ones in the frame's corners, one lasted past four windows.
#
# C2 dropped the comets of other groups it found in the sector as off the
# lane's flow: Yang's Meyer comet of 2026-11-07, the best candidate in the
# field from 07:00, at three windows (an audit VETO). There four frames
# don't carry a track over a masked frame (the comet's 9-10 fell to 6.3,
# out of the ten candidates a window keeps), and eight do: searched whole
# (annulus-run.py --n 8, annulus-lengths.py) the comets of 11-07, 12-01
# and 12-09 hold 7 to 16 windows. The watcher's loop replayed with
# --off-lane 8:7.0 (scripts/live-replay.py) over those days and 12-07, 73
# hours, alerts off the lane four times, each time one of those comets
# (11-07's at 08:36, confirmed 09:00 on 11 frames and followed 6.5 h, and
# again leaving the field at 19:12; 12-09's at 16:48, faded before a
# confirmation; 12-01's was lost to gaps in the feed and the comet of 12-07
# never found), and not once on anything else; what else made long tracks
# there went as lines in their own stacks, a dozen a day, or as slow. Over
# two days with no such comet reported, 12-03 and 12-05, it
# alerts off the lane on nothing; the 16 sector tracks it kept there as
# off the flow all ended short of five windows. The lane's own alerts are
# the live watcher's of those days and two more, neither confirmed.
OFF_LANE_LINK = 5
OFF_LANE_SPEED = 2.5
PLANET_PX = 40
LIVE = DATA / f"live{INSTRUMENT.tag}"
PRUNE_EVERY = timedelta(hours=1)


def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "kreutz"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def sync(since):
    """Download feed frames taken after `since` that aren't on disk.
    (The feed directory keeps about three weeks of frames; only the recent
    hours matter here, and the archive fetcher is the way to get the rest.)
    Returns how many were new."""
    from .sync import listing, pull  # (sync imports this module)
    return pull(sorted(listing(since)))


def frame_polls(span, mirrored=False):
    """Yield the visible archive after each feed poll. In review mode,
    also wake for new local files from kreutz.sync. Only poll the network
    again at the normal interval, even if the mirror delivers a batch."""
    def clock():
        return datetime.now(timezone.utc).replace(tzinfo=None)

    while True:
        try:
            new = sync(clock() - span + timedelta(hours=1))
        except Exception as e:
            print(f"{clock():%H:%M} feed error: {e}", file=sys.stderr)
            if not mirrored:
                time.sleep(POLL_S)
                continue
            new = 0  # the mirror can still have delivered usable frames
        now = clock()
        paths = frame_paths(now - span, now)
        yield now, paths
        if not mirrored:
            if not new:
                time.sleep(POLL_S)
            continue
        seen = set(paths)
        due = clock() + timedelta(seconds=POLL_S)
        while (left := (due - clock()).total_seconds()) > 0:
            time.sleep(min(LOCAL_CHECK_S, left))
            now = clock()
            if now >= due:
                break
            # sync.pull publishes by atomic rename. frame_paths ignores
            # partial downloads, and also handles midnight and late arrivals.
            try:
                paths = frame_paths(now - span, now)
            except OSError:
                continue
            if not seen.issuperset(paths):
                seen.update(paths)
                yield now, paths


def prune(keep_days, now, roots=None):
    """Delete the day directories (YYYY/MM/DD) of frames and significance
    maps, under every settings key of this instrument, whose whole day ended more than
    `keep_days` before `now`, and any month or year directories left empty.
    The date comes from the path, not file times (an archive-fetched frame
    is new on disk however old it is). Returns the directories removed."""
    if roots is None:
        # Cache keys are 'bg16...' for CCOR-1 and '<key>-bg16...' for the
        # others ('ccor2-', 'c2-'): each watcher prunes its own maps only.
        mine = (lambda p: p.name.startswith("bg")) if not INSTRUMENT.tag \
            else (lambda p: p.name.startswith(INSTRUMENT.key + "-"))
        roots = [L1B] + (sorted(p for p in SIG_CACHE.iterdir() if p.is_dir() and mine(p))
                         if SIG_CACHE.exists() else [])
    cutoff = now - timedelta(days=keep_days)
    gone = []
    for root in roots:
        for day in sorted(root.glob("[0-9]*/[0-9]*/[0-9]*")):
            try:
                d = datetime.strptime("/".join(day.parts[-3:]), "%Y/%m/%d")
            except ValueError:
                continue
            if not day.is_dir() or d + timedelta(days=1) > cutoff:
                continue
            shutil.rmtree(day)
            gone.append(day)
            for parent in (day.parent, day.parent.parent):
                try:
                    parent.rmdir()
                except OSError:  # not empty
                    break
    return gone


def known():
    p = LIVE / "known.jsonl"
    return [json.loads(l) for l in open(p)] if p.exists() else []


def known_near(c, t):
    """The memories (known.jsonl) whose object should be at c's place at t."""
    out = []
    for k in known():
        kt = datetime.fromisoformat(k["time"])
        n = (t - kt) / FRAME
        if abs(n) > 96:
            continue
        if np.hypot(k["x"] + k["vx"] * n - c["x"], k["y"] + k["vy"] * n - c["y"]) < 15:
            out.append(k)
    return out


def is_known(c, t):
    """Near a vetted/known object's predicted position at time t."""
    return bool(known_near(c, t))


# A chain the search has held for REVIVE windows where an alert's object
# should be, once nothing follows that object any more, is alerted again.
# The memory of the alert silences the object's later chains for a day,
# so it isn't re-alerted while it's followed; but a follow-up loses a
# comet too faint for single frames, and then the search's chain of it
# went on unheard: the comet of 2026-11-02, alerted 10:32, faded 12:01,
# chained from 11:45 to past 17:00 (22 windows) without a word, while
# Zesheng Yang's report of it in CCOR-2 came at 11:07.
REVIVE = 6


def revivable(c, t):
    """Is candidate c at t known only as an earlier alert (no veto, no
    report), so a long chain of it is worth alerting again? The alert
    names, or None."""
    near = known_near(c, t)
    if near and all(k["why"].startswith("alert: ") for k in near):
        return [k["why"][len("alert: "):] for k in near]
    return None


def remember(c, why):
    with open(LIVE / "known.jsonl", "a") as fh:
        fh.write(json.dumps({k: c[k] for k in ("time", "x", "y", "vx", "vy")} | {"why": why}) + "\n")


def latest_reports():
    try:
        return parse(_fetch(0)) + parse(_fetch(1))
    except Exception:
        return None  # the site hiccups; treat as unknown and let a human check


_FIELD: dict = {}


def lane_field(when):
    """The Kreutz lane's flow field, built once (once a day for an
    instrument whose lane moves with the seasons, lane.season_samples)."""
    key = when.date() if INSTRUMENT.season_days else None
    if key not in _FIELD:
        # The main loop asks for today's and reported_by() for the frame's
        # date: after midnight, or over backfilled frames, both at once.
        # Keeping one entry had them evicting each other every call.
        if len(_FIELD) > 8:
            _FIELD.clear()
        _FIELD[key] = build_field((FRAME_ROWS, FRAME_COLS), when=when)  # lane.py: the instrument's samples
    return _FIELD[key]


def reported_by(track, t, reps):
    """The report from our instrument this track matches by position, if any, as
    {reporter, id, telescope, posted_utc, kind, how}. A match is the
    track passing through the report's points while they were measured,
    or along their path extrapolated as the archive's shortlist does:
    straight ahead for up to 12 h and back along the lane for up to 12 h,
    with a tolerance that grows with the distance from the measured span.
    So a report measured in the morning still claims the same comet's
    track in the evening. Of several that fit (a comet gets additional
    observations), the earliest posted: that's who found it."""
    track = [dict(c, t=datetime.fromisoformat(c["time"])) for c in track]
    short = INSTRUMENT.key == "ccor2" and 1 <= len(track) <= 2
    if short:
        gone = retracted(reps)
        reps = [r for r in reps if r["id"] not in gone and r.get("kind") != "Retracting Report"]
    candidates = report_points(reps, t.date())
    theirs = [(r, pts, inst) for inst in OTHER_CCOR for r, pts, posted in report_points(reps, t.date(), inst)]
    fits = by_orbit(track, candidates, theirs) if ORBIT_MATCH else None
    if fits is None:  # no orbit to test with: every report by position
        fits, rest = [], candidates
    else:  # the orbit decides for reports with a path; one-point reports by position
        fits, rest = [(r, "orbit") for r in fits], [c for c in candidates if len(c[1]) < 2]
    fits += [(r, "position") for r, pts, posted in rest
             if matches(track, pts) or (len(pts) >= 2
                                        and _known_by_position(track, [(r, pts)], lane_field(t)) is not None)]
    if short:
        earlier = on_reported_orbit(track, candidates)
        if earlier:
            fits.append((earlier, "orbit"))
    if not fits:
        return None
    r, how = min(fits, key=lambda f: f[0]["posted_utc"])
    return report_match(r, how)


def report_match(r, how):
    return {k: r.get(k) for k in ("reporter", "id", "telescope", "posted_utc", "kind", "group")} | {"how": how}


def entering_at(t, x, y, vx, vy, reps):
    """A measured LASCO point close to a published entry on this camera.
    A single position is common for 'Known Comet Now Entering'. On Dec 10
    the 13:26 C2 measurement reached the 13:36 position within a pixel,
    but recheck() only saw that measurement after the confirmation went out.
    Use only a direct match within one cadence here, never a time-only guess."""
    if INSTRUMENT.source != "lasco" or not reps:
        return None
    rows = [r for r in reps if r.get("kind") == "Known Comet Now Entering"
            and r.get("telescope") == INSTRUMENT.telescope and r.get("points")]
    if not rows:
        return None
    gone = retracted(reps)
    point = dict(t=t, x=x, y=y, vx=vx, vy=vy)
    for r, pts, _ in sorted(report_points(rows, t.date()), key=lambda row: row[2]):
        if r["id"] not in gone and matches([point], [p for p in pts if abs(p[0] - t) <= FRAME]):
            return report_match(r, "position")
    return None


# A straight line from a report's points is a loose test. It can't reach
# a comet followed for a day, which speeds up as it nears the Sun with the
# report 15 h behind it (the Cerati/Ruan comet of 2026-10-24, alerted again
# at 01:30 the next morning as unreported); and extrapolated 12 h it
# claims the wrong comet on the same path (a CCOR-2 track of 2026-10-25
# 08:45 matched to Ruan's report of the evening before, 1100" off any one
# orbit with it, when it was Cerati's comet of that morning, 19"). Where
# frames carry a helioprojective WCS, one Kreutz orbit through a report's
# points and our track decides, however far apart in time.
# The same test ties a track to a report from the other CCOR, each set of
# points through its own instrument's frames and seen from its own place
# (Earth, L1): most Kreutz comets cross both fields and are reported from
# one, and the other's page read "UNREPORTED, maybe X's" for a comet
# somebody had found hours before. LASCO's frames carry no such WCS here,
# so its reports stay a hint by time.
ORBIT_MATCH = INSTRUMENT.key in ("ccor1", "ccor2")
OTHER_CCOR = [INSTRUMENTS[k] for k in ("ccor1", "ccor2") if ORBIT_MATCH and k != INSTRUMENT.key]


def by_orbit(track, candidates, theirs=()):
    """The reports (with 2+ points) one family orbit fits together with
    the track, to SAME_RMS: ours, (report, points, posted), and the other
    CCOR's, (report, points, instrument). A track on no Kreutz path is
    tested against the other groups' reports instead (by_family). None
    when nothing could be tested or matched that way."""
    own = [(c["t"], c["x"], c["y"]) for c in track]
    try:
        best = orbit_of(own)
        if best is None or best[1] > SAME_RMS:
            return by_family(own, candidates, theirs) or None
        # A report filed under another group (Non-Group, Meyer, ...) can't
        # be on a Kreutz orbit; fitting one anyway only wanders (John
        # Marrone's non-group CCOR-1 comet, 2026-10-26, drove the perihelion
        # time out of range against every track the status page rechecked).
        ok = lambda r, pts: len(pts) >= 2 and r.get("group") in ("Kreutz", None)
        return ([r for r, pts, posted in candidates if ok(r, pts) and joint_rms(best[0], own, pts) < SAME_RMS]
                + [r for r, pts, inst in theirs if ok(r, pts) and joint_rms(best[0], own, pts, inst) < SAME_RMS])
    except Exception as e:  # a missing frame or a failed fit must not stop the watcher
        print(f"orbit match: {e}", file=sys.stderr)
        return None


def by_family(own, candidates, theirs=()):
    """For a track on no Kreutz orbit: the reports filed under another
    sunskirting group (orbitsearch.FAMILIES) that one orbit of that group's
    shape fits together with it, to SAME_RMS. A Marsden comet curves
    around the Sun after perihelion, and position matching, which draws
    straight lines, never tied the confirmed track of 2026-10-29 00:45 to
    Boonplod's report of it: the status page listed a reported comet as
    unreported."""
    ok = lambda r, pts: len(pts) >= 2 and r.get("group") in FAMILIES  # noqa: E731
    return ([r for r, pts, posted in candidates if ok(r, pts) and family_rms(r["group"], own, pts) < SAME_RMS]
            + [r for r, pts, inst in theirs if ok(r, pts) and family_rms(r["group"], own, pts, inst) < SAME_RMS])


def recheck(pending, t, reps):
    """Follow-ups not yet settled on one of our instrument's reports, matched
    now against the latest reports: a report of the comet we're following
    usually arrives hours after our alert. Settled is a match by orbit
    where there are orbits (a match by position there is only provisional:
    it can be the wrong comet on the same path), else by position. On
    LASCO, one still known as nothing is matched against our other
    watchers' sightings too (sighted): those come in as they follow it,
    and Ruan's comet, alerted in C2 before the check existed, read
    UNREPORTED for its whole passage while CCOR-1 and CCOR-2 had it."""
    settled = ("orbit",) if ORBIT_MATCH else ("position", "orbit")
    for f in pending:
        old = f.get("known") or {}
        if reps and old.get("how") not in settled:
            k = reported_by(passage(f), t, reps)
            if k and (k["id"], k["how"]) != (old.get("id"), old.get("how")):
                f["known"] = k
                print(f"{t:%H:%M} {Path(f['alert']).stem} is {who(k)}, by {k['how']}", file=sys.stderr)
        if SIGHTINGS and not (f.get("known") or {}).get("id"):
            k = sighted(passage(f))
            if k:
                f["known"] = k
                print(f"{t:%H:%M} {Path(f['alert']).stem} is {who(k)}, by sky (seen in {k['seen_in']})",
                      file=sys.stderr)


PASSAGE = timedelta(hours=INSTRUMENT.passage)  # a Kreutz comet stays in the field about this long after it's found


OWN_BEFORE = timedelta(hours=36)


def possible_return(ch, reps):
    """An earlier CCOR-2 report worth checking before filing. On Nov 3
    the broader trials recovered Yang's Nov 2 comet beyond the reach of
    the position matcher. A common template is a hint only. Never set
    'known', suppress a page or claim a match in the score on this basis."""
    if not reps or INSTRUMENT.key != "ccor2" or len(ch) < 3:
        return None
    own = [(datetime.fromisoformat(c["time"]), c["x"], c["y"]) for c in (ch[0], ch[len(ch) // 2], ch[-1])]
    first = own[0][0]
    try:
        gone = retracted(reps)
        candidates = report_points(reps, (first - timedelta(days=1)).date())
        for r, pts, posted in sorted(candidates, key=lambda row: row[2]):
            if (r["id"] in gone or r.get("group") != "Kreutz" or r.get("kind") not in OTHER_KINDS
                    or posted >= first or len({t for t, _, _ in pts}) < 2):
                continue
            pts = sorted(pts)
            if not timedelta(hours=KNOWN_HOURS) < first - pts[-1][0] <= OWN_BEFORE:
                continue
            # Keep the two arcs comparably weighted on a long report.
            if len(pts) > 3:
                pts = [pts[0], pts[len(pts) // 2], pts[-1]]
            rms = min(trial_rms(pts + own, search_family()), default=float("inf"))
            if rms <= MATCH_PX:
                return report_match(r, "trial") | {"rms_px": round(rms, 2)}
    except Exception as e:
        print(f"prior report check failed: {e}", file=sys.stderr)
    return None


def on_reported_orbit(track, candidates):
    """One or two detections can't seed orbit_of. Use a longer measured arc
    from this camera and test our positions against it. On Nov 29 at 06:00
    the comet reported on Nov 28 was past the position matcher's reach,
    but the joint fit was 47 arcsec. Keep the ordinary position test too."""
    own = [(c["t"], c["x"], c["y"]) for c in track]
    for r, pts, posted in sorted(candidates, key=lambda row: row[2]):
        if len(pts) < 3 or r.get("group") not in (None, "Kreutz"):
            continue
        if not own[0][0] - OWN_BEFORE <= max(t for t, _, _ in pts) <= own[-1][0]:
            continue
        try:
            best = orbit_of(pts)
            if best and best[1] < SAME_RMS and joint_rms(best[0], pts, own) < SAME_RMS:
                return r
        except Exception as e:
            print(f"review orbit match: {e}", file=sys.stderr)
    return None


def own_reports(reps, t_first, t_last):
    """This camera's Kreutz reports (not retracted) whose newest point is
    within OWN_BEFORE before t_first up to t_last, in other_kreutz's form."""
    from .evaluate import point_times
    gone = retracted(reps)
    out = []
    for r in reps or []:
        if r.get("telescope") != INSTRUMENT.telescope or r.get("group") != "Kreutz" or not r.get("points") \
                or r.get("kind") not in OTHER_KINDS or r["id"] in gone:
            continue
        times = point_times(r)
        k = max(range(len(times)), key=lambda i: times[i])
        if t_first - OWN_BEFORE <= times[k] <= t_last:
            out.append({"reporter": r["reporter"], "id": r["id"], "telescope": r["telescope"],
                        "posted_utc": r["posted_utc"], "kind": r["kind"], "group": r.get("group"),
                        "last_utc": times[k].isoformat(timespec="seconds"),
                        "last_xy": [float(r["points"][k][1]), float(r["points"][k][2])]})
    return out


def matched_report(track, reps, held=False):
    """The report that fits a track, looked up after the fact (reports keep
    arriving for hours after a decision): one of our instrument's reports by position, or,
    for an object that held (confirmed), the earliest Kreutz report from
    another instrument observed between a day before the track and the end
    of its crossing, which is only 'likely' the same object (how: "time").
    A blip that faded gets no such guess."""
    if not reps or not track:
        return None
    t_last = datetime.fromisoformat(track[-1]["time"])
    found = reported_by(track, t_last, reps)
    if found or not held:
        return found
    first = datetime.fromisoformat(track[0]["time"])
    horizon = timedelta(hours=KNOWN_HOURS)

    def close_in_time(o):
        # The sky tolerance grows with time. On Nov 3 it accepted both
        # older CCOR-2 comets and a C2 comet 16 h later, hundreds of C2
        # pixels off the orbit. Apply the same limit on either side of
        # a CCOR-2 track. The orbit and direct matches above still stand.
        if INSTRUMENT.key != "ccor2" or not o.get("last_utc"):
            return True
        return first - horizon <= datetime.fromisoformat(o["last_utc"]) <= t_last + horizon

    # this camera's own report of a comet we lost for a day and found again:
    # too long ago for reported_by's extrapolation, but its place on the sky
    # says (Ruan's C3 comet of 2026-11-11, back in our C3 25 h after his last
    # point, read UNREPORTED)
    mine = [o for o in own_reports(reps, first, t_last) if close_in_time(o) and sky_agrees(o, track)]
    if mine:
        return dict(min(mine, key=lambda o: o["posted_utc"]), how="position")
    others = other_kreutz(reps, first, t_last + PASSAGE)
    # another camera's report whose comet is where ours is, by sky position
    # (how "sky"), before one that only falls in the time window ("time");
    # one whose comet is elsewhere isn't offered at all (the status page
    # called Ruan's comet in CCOR-2 "maybe" his C3 comet, "same time, not by
    # position", when the two agreed on the sky to 0.1 deg)
    judged = [(sky_agrees(o, track), o) for o in others if close_in_time(o)]
    for verdict, how in ((True, "sky"), (None, "time")):
        fits = [o for v, o in judged if v is verdict]
        if fits:
            return dict(min(fits, key=lambda o: o["posted_utc"]), how=how)
    return None


def best_report(known, track, reps, held=False):
    """What an object is known as now: a match by position or orbit (certain), from
    when it was decided or against today's reports, else the guess by
    time it was filed under, else a fresh guess by time."""
    if known and known.get("how") in ("position", "orbit"):
        return known
    found = matched_report(track, reps, held=held) if reps else None
    if found and found["how"] in ("position", "orbit"):
        return found
    return known or found


def who(known):
    """'Jiangao Ruan report_jr_... (CCOR1)' for a reported_by record."""
    return f"{known['reporter']} {known['id']} ({known['telescope']})"


# A report from another instrument is a candidate for the same object only
# if its comet can be where our track is: distance from the Sun within
# OTHER_R_SLOP solar radii plus OTHER_R_RATE per hour between its newest
# point and our track's time (a Kreutz comet falls in at 0.5-0.9 Rsun/h
# between 30 and 10 Rsun: the comets of 2026-11-08/09 made 0.8-0.9 inside
# 20), and position angle within OTHER_PA_SLOP (the lane is one angle;
# the parallax between GEO and L1 is small; a LASCO reporter's points
# are turned north up first, sky_agrees). The CCOR-1 comet of 2026-11-11 18:30 at 19 Rsun,
# PA -79, was paged as "likely known" and the CCOR-2 sighting of it filed as
# Ruan's, after his C3 report of a comet at 29 Rsun, PA -65, six hours
# earlier.
OTHER_R_SLOP = 2.0
OTHER_R_RATE = 0.8
OTHER_PA_SLOP = 12.0
ARCSEC_PX = {i.telescope: i.arcsec_px for i in INSTRUMENTS.values() if i.arcsec_px}  # LASCO (CCOR has a WCS per frame)
RSUN_ARCSEC = 960.0


def sky_place(telescope, x, y, t):
    """(distance from the Sun in Rsun, position angle in degrees) of report
    position (x, y) on `telescope` at t: LASCO through its Sun centre and
    plate scale, CCOR through the nearest frame's WCS; None without one."""
    inst = next((i for i in INSTRUMENTS.values() if i.telescope == telescope), None)
    if inst is None:
        return None
    try:
        if telescope in ARCSEC_PX:
            sx, sy = inst.sun_xy
            tx, ty = (x - sx) * ARCSEC_PX[telescope], -(y - sy) * ARCSEC_PX[telescope]
        else:
            from .orbitsearch import _frame_near, _wcs, signed_lon
            path = _frame_near(inst, t)
            if path is None:
                return None
            w, H, _ = _wcs(path)
            lon, lat = w.wcs_pix2world([[x, H - 1 - y]], 0)[0]
            tx, ty = signed_lon(lon) * 3600, float(lat) * 3600
    except Exception as e:
        print(f"sky place ({telescope}): {e}", file=sys.stderr)
        return None
    return float(np.hypot(tx, ty) / RSUN_ARCSEC), float(np.degrees(np.arctan2(ty, tx)))


# A comet bound to the Sun moves at most at the escape speed where it is,
# ESCAPE_KMS / sqrt(r) for r in solar radii. Its distance from the Sun is
# at least its distance on the sky, and its speed at least its speed across
# the sky, so its sky speed is at most the escape speed at its sky distance
# (to the 1-2% the observer is off 1 AU, and for anything near the Sun's
# distance from us, as every comet these coronagraphs see is). A track
# crossing the sky faster than ESCAPE_MARGIN times that is particle hits or
# noise linked across windows, or a CME's blob, and is held like a track
# off the Kreutz orbit: followed, pictured, paged at confirmation or when
# its stack reads real over HELD_WINDOWS (motion_ok is the heading and
# speed gate before this one), not as a candidate. Of C3's seven alerts at
# "watching" on 2026-12-18..20 it holds four, at 3.3-4.8 times the escape
# speed (02:06 on the 20th, 13 px/frame where its comets move 1-4: a
# cosmic-ray streak in one frame), and passes 05:42's, at the field's
# edge in the comets' way in, at 0.69.
# Over the archive (scripts/escape-check.py, alerts to 2026-12-20) the
# comets' own tracks ran at most 1.01 times on C3, CCOR-1 and C2's 0.70,
# and 1.66 on CCOR-2 (20261023T0330, the search's positions over three
# windows); C3's false alerts at a median 3.4 times, 74 of 96 past 2; the
# CCOR-1 satellite of 2026-10-21 07:00, which the archive counts a comet
# for its confirmation, at 11. Reports past 2 (16 of C3's 310, 5 of C2's
# 288, 1 of CCOR-1's 139, none of CCOR-2's 89) are typos, mis-clicks,
# misdated or mislabelled; the smoothest, Miklosey's and Marrone's C3
# object of 2026-11-25, 1.7-1.9.
ESCAPE_KMS = 617.7    # km/s: the escape speed at the Sun's surface
RSUN_KM = 695_700.0   # km: a solar radius, RSUN_ARCSEC at 1 AU
ESCAPE_MARGIN = 2.0


def escape_ratio_of(pts):
    """A track's speed across the sky over the escape speed at its sky
    distance from the Sun: pts [(datetime, x, y)] in our frame, the first
    and the last measured; the distance is the nearer of the two. None
    where either can't be placed on the sky (sky_place) or no time passed."""
    (t0, x0, y0), (t1, x1, y1) = pts[0], pts[-1]
    dt = (t1 - t0).total_seconds()
    if dt <= 0:
        return None
    a, b = sky_place(INSTRUMENT.telescope, x0, y0, t0), sky_place(INSTRUMENT.telescope, x1, y1, t1)
    if a is None or b is None:
        return None
    (r0, p0), (r1, p1) = a, b
    d = np.hypot(r1 * np.cos(np.radians(p1)) - r0 * np.cos(np.radians(p0)),
                 r1 * np.sin(np.radians(p1)) - r0 * np.sin(np.radians(p0)))  # solar radii
    r = max(min(r0, r1), 1.0)
    return float(d * RSUN_KM / dt / (ESCAPE_KMS / np.sqrt(r)))


def escape_ratio(ch):
    """escape_ratio_of a chain's first and newest windows."""
    return escape_ratio_of([(datetime.fromisoformat(c["time"]), c["x"], c["y"]) for c in (ch[0], ch[-1])])


def _lasco_turned(telescope, t, x, y):
    """Another reporter's LASCO point (x, y) at t, measured on the picture
    as SOHO shows it, turned solar north up (evaluate.lasco_rolled_to_report)."""
    inst = next(i for i in INSTRUMENTS.values() if i.telescope == telescope)
    return lasco_rolled_to_report(t, x, y, inst)


def sky_agrees(o, track, r_slop=None, pa_slop=None):
    """Is other-instrument report `o`'s comet where our `track`'s object is,
    by sky position? True, False, or None when either place can't be had.
    The report's newest point is compared with our point nearest it in
    time (a followed object's track runs a day: its last point is far from
    a report of its first hours); a LASCO reporter's point, measured on
    the picture as SOHO shows it, is turned north up first."""
    if not o.get("last_xy") or not o.get("last_utc"):
        return None
    t_o = datetime.fromisoformat(o["last_utc"])
    c = min(track, key=lambda c: abs((datetime.fromisoformat(c["time"]) - t_o).total_seconds()))
    t = datetime.fromisoformat(c["time"])
    x, y = o["last_xy"]
    if o["telescope"] in ARCSEC_PX and not o.get("ours") and measures_rolled(o):
        x, y = _lasco_turned(o["telescope"], t_o, x, y)
    ours = sky_place(INSTRUMENT.telescope, c["x"], c["y"], t)
    theirs = sky_place(o["telescope"], x, y, t_o)
    if ours is None or theirs is None:
        return None
    signed = (t - t_o).total_seconds() / 3600
    hours = abs(signed)
    dr = abs(ours[0] - theirs[0])
    dpa = abs((ours[1] - theirs[1] + 180) % 360 - 180)
    # and falling in: the later sighting can't be farther from the Sun (the
    # CCOR-2 sighting at 22.6 Rsun on 2026-11-12 01:15 was listed as likely the
    # CCOR-1 comet reported at 19.2 Rsun five hours earlier)
    inward = (ours[0] - theirs[0]) * (1 if signed >= 0 else -1) <= OTHER_R_SLOP
    r_slop = OTHER_R_SLOP if r_slop is None else r_slop
    pa_slop = OTHER_PA_SLOP if pa_slop is None else pa_slop
    return bool(inward and dr <= r_slop + OTHER_R_RATE * hours and dpa <= pa_slop)


# A LASCO track where one of our other watchers has seen a comet somebody
# reported, at the same place on the sky at about the same time, is that
# comet (how "sky"). LASCO has no orbits to match CCOR reports by, and a
# report's own points can be most of a day upstream: Ruan's CCOR-2 comet
# (his last point 23:45 on 2026-11-14) entered C2 at 18:00 on 11-15,
# where CCOR-1 and CCOR-2 had it at 6.0 Rsun, PA -84.5, as C2 did at
# 6.08, -84.1; C2 confirmed it as "unlikely Kreutz", no report anywhere.
# Our own positions are measured, not a reporter's clicks, so the slop is
# tighter than for a report's (OTHER_R_SLOP, OTHER_PA_SLOP).
SIGHTINGS = INSTRUMENT.source == "lasco"
SIGHTING_HOURS = 3.0
SIGHTING_R_SLOP = 1.0
SIGHTING_PA_SLOP = 5.0


def our_sightings(t_first, t_last):
    """Our other watchers' sightings of reported comets from SIGHTING_HOURS
    before t_first to as long after t_last, in other_kreutz's form: the
    report's reporter, id, posted_utc, kind and group, with "telescope",
    "last_utc" and "last_xy" the sighting's (the watcher's instrument and
    its position there) and "report_telescope" the report's. From each
    watcher's log (decisions on objects it matched to a report) and its
    status (what it's following now)."""
    lo, hi = t_first - timedelta(hours=SIGHTING_HOURS), t_last + timedelta(hours=SIGHTING_HOURS)
    out = []
    for inst in INSTRUMENTS.values():
        if inst.key == INSTRUMENT.key:
            continue
        d = DATA / f"live{inst.tag}"
        rows = []
        try:
            with open(d / "log.jsonl") as fh:
                for ln in fh:
                    try:
                        r = json.loads(ln)
                    except ValueError:
                        continue
                    if (r.get("known") or {}).get("id") and r.get("last") and "x" in r:
                        rows.append((r["known"], r["last"], r["x"], r["y"]))
        except OSError:
            pass
        try:
            for f in json.loads((d / "status.json").read_text()).get("following") or ():
                if (f.get("known") or {}).get("id") and f.get("last_seen"):
                    rows.append((f["known"], f["last_seen"], f["x"], f["y"]))
        except (OSError, ValueError):
            pass
        for k, last, x, y in rows:
            if lo <= datetime.fromisoformat(last) <= hi:
                out.append({"reporter": k.get("reporter"), "id": k["id"], "posted_utc": k.get("posted_utc"),
                            "kind": k.get("kind"), "group": k.get("group"), "report_telescope": k.get("telescope"),
                            "telescope": inst.telescope, "last_utc": last[:19], "last_xy": [float(x), float(y)],
                            "ours": True})
    return out


def sighted(track):
    """The report whose comet one of our other watchers saw where `track`
    is (our_sightings, sky_agrees at SIGHTING_*_SLOP), as a known record
    with how "sky" and "seen_in" the watcher's instrument; None."""
    times = [datetime.fromisoformat(c["time"]) for c in track]  # a passage() isn't in time order
    fits = [o for o in our_sightings(min(times), max(times))
            if sky_agrees(o, track, SIGHTING_R_SLOP, SIGHTING_PA_SLOP)]
    if not fits:
        return None
    o = min(fits, key=lambda o: o["posted_utc"] or "")
    return {"reporter": o["reporter"], "id": o["id"], "telescope": o["report_telescope"],
            "posted_utc": o["posted_utc"], "kind": o["kind"], "group": o["group"],
            "how": "sky", "seen_in": o["telescope"]}


def plausible(o, track):
    """Could other-instrument report `o`'s comet be our `track`'s object?
    True when either place can't be had (as before: matched by time)."""
    return sky_agrees(o, track) is not False


def unclaimed(others, pending):
    """The other-instrument reports not already attached to an object this
    watcher is following: a report is one comet, and a new track is by
    construction somewhere else (followed() keeps a followed object's own
    chains from alerting). The faint CCOR-1 comet of 2026-11-12 03:00-09:30
    ran ~11 deg from Ruan's C3 comet, which both CCORs were following under
    his name, and its REPORT page went out as "likely Ruan's"."""
    taken = set()
    for f in pending:
        if f.get("known") and f["known"].get("id"):
            taken.add(f["known"]["id"])
        taken |= {o.get("id") for o in f.get("others") or ()}
    return [o for o in others if o.get("id") not in taken]


def other_instruments(track, reps):
    """Kreutz reports from other instruments around the track's time whose
    comet could be where the track is (plausible)."""
    return [o for o in other_kreutz(reps, datetime.fromisoformat(track[0]["time"]),
                                    datetime.fromisoformat(track[-1]["time"])) if plausible(o, track)]


# A lane track is taken for another instrument's reported comet (how
# "time+lane") only while that comet can still be arriving here: its
# newest reported point no longer ago than this. other_kreutz lists C3
# reports from a day back as context, but a comet reported in C3 is in C2
# or CCOR within ~10 h of its points, and the other cameras see it at
# about the same time as we would. The C2 track of 2026-11-09 12:12 was
# filed as the C3 comet reported 21 h earlier, which had gone behind the
# occulter at midnight; a real newcomer would have been silenced the same
# way, and now LASCO pages.
LANE_MATCH_BEFORE = {"C3": timedelta(hours=10)}
LANE_MATCH_DEFAULT = timedelta(hours=3)


def still_arriving(o, t_first):
    """Could the comet of other-instrument report `o` be the track that
    starts at t_first? (True for an old record without "last_utc".)"""
    last = o.get("last_utc")
    if not last:
        return True
    return t_first - datetime.fromisoformat(last) <= LANE_MATCH_BEFORE.get(o["telescope"], LANE_MATCH_DEFAULT)


CONFIRM_LOST = 3  # consecutive frames without the object before a candidate is dropped
PAGE_HEADING = 20  # deg off straight at the Sun: a candidate pointed farther off than this isn't paged
ORBIT_GATE = INSTRUMENT.key == "ccor1"  # pages want a Kreutz orbit fit too (see the module notes)
OFF_ORBIT_RMS = 1000.0  # arcsec: a track that fits no family orbit better than this isn't paged
LINE_GATE = INSTRUMENT.key == "ccor2"  # pages want no line through the track either (module notes)
LINE_SCORE = 1.0  # vet.through_line score (sigma) over which a track isn't paged
CHAIN_PX = 8.0  # a search chain this close to a follow-up's prediction is the same object
FOLLOWED_PX = 15.0  # and so is a new chain this close to a follow-up's prediction (+ FOLLOWED_GROW/frame)
FOLLOWED_GROW = 1.0
CONFIRMED_LOST = 12  # the same for a confirmed object: it's real, so wait out a stray-light spell (3 h)
RENDER_EVERY = 4  # frames between progress renders of a confirmed object, early on
# A progress render redoes the whole passage so far, so for a long one it
# waits for the passage to grow by this share: Ruan's comet of 2026-11-12,
# followed ~100 frames on CCOR-1 and CCOR-2 at once beside two other
# comets, was rendered hourly at a full core for minutes per render.
RENDER_SHARE = 4
RENDER_LOST = 8  # the render's follower tolerates this many misses (a stray-light hour)


def render_every(points):
    """Frames between progress renders of a confirmed object measured in
    `points` frames: RENDER_EVERY, or a RENDER_SHARE-th of the passage
    once that's longer (hourly on CCOR early on, ~6 h by 100 frames). The
    render when it's lost still covers the whole passage."""
    return max(RENDER_EVERY, points // RENDER_SHARE)


def start_render(f):
    """kreutz.render and kreutz.style for a followed object, in the
    background, covering the frames seen so far; the Popen is kept on the
    entry so a slow render isn't started twice."""
    c = f["track"][-1]
    name = Path(f["alert"]).stem
    ahead = max(24, len(f["points"]) + RENDER_LOST)
    cmd = (f"python -m kreutz.render {c['time'][:16]} {c['x']} {c['y']} {c['vx']} {c['vy']} "
           f"--back 24 --ahead {ahead} --lost {RENDER_LOST} --name {name} "
           f"&& python -m kreutz.style /data/render{INSTRUMENT.tag}/{name} --all")
    # at the lowest priority: a render takes a core for minutes, and the
    # machine is shared
    f["render_proc"] = subprocess.Popen(["nice", "-n", "19", "sh", "-c", cmd], cwd="/srv",
                                        stdout=open(LIVE / "alerts" / f"{name}.render.log", "w"),
                                        stderr=subprocess.STDOUT)
    f["since_render"] = 0


def rendering(f):
    return f.get("render_proc") is not None and f["render_proc"].poll() is None


def sunward(c, sun_xy):
    """(degrees off straight at the Sun, px/frame) of a candidate's motion."""
    sx, sy = sun_xy
    to_sun = np.degrees(np.arctan2(sy - c["y"], sx - c["x"]))
    heading = np.degrees(np.arctan2(c["vy"], c["vx"]))
    return float(abs((heading - to_sun + 180) % 360 - 180)), float(np.hypot(c["vx"], c["vy"]))


# An off-lane track heading straight out from the Sun and speeding up is
# the Sun's outflow (a blob off a streamer, a CME's front), not a comet: a
# comet heading out slows down. With the back-fill hold C2's off-lane pass
# held one for an hour on 2026-12-13 (17:36-18:24 at (659,364)->(682,332),
# 6 deg off straight out, 5.7 to 10.0 px/frame) and confirmed it on 9
# frames; the comets of other groups it alerted on in replays (11-07 twice,
# 10-28, 12-09, and 11-07's again leaving the field) ran 58-155 deg off
# straight out at 0.93-1.03 times their first speed.
OUTFLOW_DEG = 30.0
OUTFLOW_GAIN = 1.25
OUTFLOW_DV = 2.0  # px/frame


def outflow(ch, sun_xy):
    """Why a chain is the Sun's outflow, or None: its last motion within
    OUTFLOW_DEG of straight away from the Sun, and its speed up by
    OUTFLOW_GAIN times and OUTFLOW_DV px/frame since its first window."""
    a, b = ch[0], ch[-1]
    v0, v1 = np.hypot(a["vx"], a["vy"]), np.hypot(b["vx"], b["vy"])
    out = np.degrees(np.arctan2(b["y"] - sun_xy[1], b["x"] - sun_xy[0]))
    off = abs((np.degrees(np.arctan2(b["vy"], b["vx"])) - out + 180) % 360 - 180)
    if off <= OUTFLOW_DEG and v1 >= OUTFLOW_GAIN * v0 and v1 - v0 >= OUTFLOW_DV:
        return f"outflow ({off:.0f} deg off straight out from the Sun, {v0:.1f} to {v1:.1f} px/frame)"
    return None


def near_planet(x, y, t):
    """The planet within PLANET_PX of report position (x, y) at t, or None
    (or where there's no frame to place it by)."""
    try:
        to_report = _sky_to_report(t)
        if to_report is None:
            return None
        for name, (tx, ty) in orbit.planets(t, "earth" if INSTRUMENT.key == "ccor1" else "l1").items():
            px, py = to_report(np.array([tx]), np.array([ty]))
            if np.hypot(float(px[0]) - x, float(py[0]) - y) <= PLANET_PX:
                return name
    except Exception as e:  # a check that can't run mustn't stop the watcher
        print(f"planet check: {e}", file=sys.stderr)
    return None


def orbit_long(s):
    """--orbit-long's and --short's N:T, as (frames, threshold)."""
    n, _, thr = s.partition(":")
    try:
        n, thr = int(n), float(thr)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected N:T, like 16:7.0, not {s!r}")
    if n < 2:
        raise argparse.ArgumentTypeError("N must be at least 2")
    return n, thr


def cfar_threshold(cands, threshold):
    """The CFAR rule's threshold for a window's candidates: the base, or
    the CFAR_K-th best score where that's higher (a disturbed window)."""
    top = sorted((c["score"] for c in cands), reverse=True)
    return max(threshold, top[CFAR_K - 1]) if len(top) >= CFAR_K else threshold


def cfar(cands, threshold, t, what=""):
    """Constant false-alarm rate (evaluate.window_thresholds): a window
    with many candidates above threshold is a disturbed one, and only its
    CFAR_K best and anything as good stand."""
    thr = cfar_threshold(cands, threshold)
    if thr > threshold:
        print(f"{t:%Y-%m-%d %H:%M}: {len(cands)} {what}candidates, threshold raised to {thr:.1f}",
              file=sys.stderr)
        cands = [c for c in cands if c["score"] >= thr]
    return cands


PAGE_FLOW = 20  # deg off the Kreutz lane's flow, for an instrument with page_flow_px


def flow_off(field, c, H):
    """Degrees between a candidate's motion and the Kreutz lane's flow at
    its position (lane.flow_at)."""
    fx, fy = flow_at(field, c["x"], c["y"], H)
    cos = (c["vx"] * fx + c["vy"] * fy) / (np.hypot(c["vx"], c["vy"]) * np.hypot(fx, fy) + 1e-30)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def page_gate(px=None, flow=None):
    """Which direction test pages a candidate: "lane" (its distance px
    from the lane, page_lane_px), "flow" (its angle to the lane's flow,
    where a lane sample is within page_flow_px), or "heading" (its angle
    to straight at the Sun)."""
    if INSTRUMENT.page_lane_px is not None and px is not None:
        return "lane"
    if INSTRUMENT.page_flow_px is not None and px is not None and flow is not None \
            and px <= INSTRUMENT.page_flow_px:
        return "flow"
    return "heading"


def pageworthy(c, sun_xy, px=None, flow=None):
    """Does a candidate move like a sungrazer: at the instrument's
    page_speed or more, and by its page_gate: within page_lane_px of the
    Kreutz lane (px, lane.lane_px), within PAGE_FLOW of the lane's flow
    (flow, flow_off), or within PAGE_HEADING of straight at the Sun?"""
    off, speed = sunward(c, sun_xy)
    if speed < INSTRUMENT.page_speed:
        return False
    gate = page_gate(px, flow)
    if gate == "lane":
        return px <= INSTRUMENT.page_lane_px
    if gate == "flow":
        return flow <= PAGE_FLOW
    return off <= PAGE_HEADING


def orbit_rms(track):
    """The rms (arcsec, rounded) of the best Kreutz family orbit through a
    track, or None when there's none to fit (too few points on frames on
    disk) or the fit fails: the gate then doesn't hold the page."""
    try:
        best = orbit_of([(datetime.fromisoformat(c["time"]), c["x"], c["y"]) for c in track])
    except Exception as e:  # a missing frame or a failed fit must not stop the watcher, nor a page
        print(f"orbit gate: {e}", file=sys.stderr)
        return None
    return None if best is None else round(best[1])


def line_score(seq, last, c):
    """vet.through_line's score for a candidate, rounded, or None when it
    can't be measured: the gate then doesn't hold the page."""
    try:
        return round(through_line(seq, last, c["x"], c["y"], c["vx"], c["vy"])[0], 2)
    except Exception as e:  # a missing frame must not stop the watcher, nor a page
        print(f"line gate: {e}", file=sys.stderr)
        return None


def passage(f):
    """A follow-up's track with every measured point after it: the whole
    path, for matching it to a report by orbit."""
    return f["track"] + [{"time": t.isoformat(), "x": x, "y": y, "vx": f["vx"], "vy": f["vy"]}
                         for t, x, y, _ in f["points"]]


def seen(f):
    """A follow-up's track extended to its latest measured point, so a log
    record's first/last and position cover the passage, not just the alert."""
    if not f["points"]:
        return f["track"]
    t, x, y, _ = f["points"][-1]
    return f["track"] + [{"time": t.isoformat(), "x": x, "y": y, "vx": f["vx"], "vy": f["vy"]}]


def chained(f, chains, t, dt):
    """The search's own sighting of a followed object in the window ending
    at t, as a measured point (t, x, y, score), if a chain's newest
    candidate sits where the follow-up predicts it and moves with it. The
    search stacks frames, so it holds a comet too faint to stand out in
    any single frame; the follow-up's single-frame measurement used to
    lose those within an hour while the search went on chaining them for
    the rest of the day."""
    px, py = f["x"] + f["vx"] * dt, f["y"] + f["vy"] * dt
    for ch in chains:
        c = ch[-1]
        if datetime.fromisoformat(c["time"]) == t and np.hypot(c["x"] - px, c["y"] - py) <= CHAIN_PX \
                and np.hypot(c["vx"] - f["vx"], c["vy"] - f["vy"]) <= 2 * LINK_DV:
            return (t, float(c["x"]), float(c["y"]), float(c["score"]))
    return None


REANCHOR_PX = 25.0  # a confirmed object's follow-up takes over a search chain this close to its prediction
REANCHOR_DV = 2.0   # px/frame, and moving this much like it
REANCHOR_FIT = 3    # measured points needed to predict from their fit rather than the latest step
FIT_RECENT = 12     # the fit uses this many latest points: a comet speeds up, and a day-long line lags it


def predicted(f, t, dt):
    """Where a followed object should be at t and how fast it moves, (x, y,
    vx, vy): from a straight line through its latest FIT_RECENT measured
    points when it has REANCHOR_FIT of them, else its latest step. The
    latest step is what the follow-up normally predicts from, and one bad
    point throws it: the frame of 2026-10-20 07:00, taken off-pointed,
    turned Stark's comet's 9 px/frame into 6, and the follow-up lost a
    40-sigma comet that was where the line said it would be."""
    pts = (f.get("points") or [])[-FIT_RECENT:]
    if len(pts) < REANCHOR_FIT:
        return f["x"] + f["vx"] * dt, f["y"] + f["vy"] * dt, f["vx"], f["vy"]
    vx, vy, _ = fit(pts)
    k = (t - pts[0][0]) / FRAME
    ks = np.array([(p[0] - pts[0][0]) / FRAME for p in pts])
    return (float(np.mean([p[1] for p in pts]) + vx * (k - ks.mean())),
            float(np.mean([p[2] for p in pts]) + vy * (k - ks.mean())), vx, vy)


def reanchored(f, chains, t, dt):
    """For a confirmed object the single-frame measurement and chained()
    both missed: the newest candidate of a search chain within REANCHOR_PX
    of where the object should be and REANCHOR_DV of its motion, as a
    measured point, with its velocity. Where and how fast it should be come
    from a straight line through all the follow-up's measured points, not
    from its latest frame-to-frame step: that step is what drifts in the
    eclipse-season glare (6 px/frame where the comet of 2026-10-15 was
    doing 9.5), so a prediction from it falls behind, and the follow-up
    ended that comet at 07:16 while the search held it all day."""
    px, py, vx, vy = predicted(f, t, dt)
    best = None
    for ch in chains:
        c = ch[-1]
        d = np.hypot(c["x"] - px, c["y"] - py)
        if datetime.fromisoformat(c["time"]) == t and d <= REANCHOR_PX \
                and np.hypot(c["vx"] - vx, c["vy"] - vy) <= REANCHOR_DV and (best is None or d < best[0]):
            best = (d, c)
    if best is None:
        return None
    c = best[1]
    return (t, float(c["x"]), float(c["y"]), float(c["score"])), (float(c["vx"]), float(c["vy"]))


EDGE_NEAR = 60  # px: an object lost this close to the frame's edge or the search's inner edge left the field


def where_lost(x, y, shape, sun):
    """'edge' when a follow-up's last position (report coords) is within
    EDGE_NEAR of the frame's edge or of the search annulus' inner radius
    around the Sun (row, col), else 'lost': the follow-up lost it in view."""
    H, W = shape
    sx, sy = sun[1], H - 1 - sun[0]
    if min(x, y, W - 1 - x, H - 1 - y) <= EDGE_NEAR or np.hypot(x - sx, y - sy) <= R_MIN + EDGE_NEAR:
        return "edge"
    return "lost"


OCCULTED_FILL = 0.8  # a ring around the Sun with less valid data than this is (partly) occulted
OCCULTED_STEP = 10   # px: ring width
OCCULTED_MARGIN = 20  # px outside the occulted disk where a follow-up stops: the maps' masked border


def occulted_r(sig, sun_rc, limit):
    """The radius (px) of the occulted disk in significance map `sig`: the
    first ring out from the Sun (row, col), within `limit`, that's at
    least OCCULTED_FILL valid; None when none is. 200 px on CCOR-1, 130
    on CCOR-2, 120 on C2, 50 on C3 (2026-10-27/28). Inside it the maps
    are mostly NaN, and what isn't is artifact: CCOR-1's row-constant
    stripes at ~100 px, where the follow-up of the comet of 2026-10-26
    took two points at 15:00 and 17:00 the next day, an hour after it had
    gone behind the occulter."""
    H, W = sig.shape
    r0, c0 = sun_rc
    lo, hi = int(max(0, r0 - limit)), int(min(H, r0 + limit + 1))
    left, right = int(max(0, c0 - limit)), int(min(W, c0 + limit + 1))
    yy, xx = np.mgrid[lo:hi, left:right]
    r = np.hypot(yy - r0, xx - c0)
    ok = np.isfinite(sig[lo:hi, left:right])
    ring = (r // OCCULTED_STEP).astype(int)
    n = np.bincount(ring.ravel())
    good = np.bincount(ring.ravel(), weights=ok.ravel())
    for k in range(int(limit // OCCULTED_STEP)):
        if n[k] and good[k] / n[k] >= OCCULTED_FILL:
            return float(k * OCCULTED_STEP)
    return None


# A followed candidate pages REPORT when its stack reads real (REAL_Z, per
# instrument), or when the search or the follow-up has held it HELD_WINDOWS
# windows after the alert with the stack at least WEAK_Z. Every false alert
# that passed the page gates from 2026-10-23 to 11-08 was never seen again
# after its alert frame (faded on three misses within the hour, 16 of 16
# across the four instruments); the faint real ones the follow-up couldn't
# measure were held by the search for hours (CCOR-1 2026-10-29 22:15 and
# 11-02 18:00, CCOR-2 11-02 16:45), with a line stack of 4.6 to 5.5. The
# revival rule (REVIVE) counts the same way.
HELD_WINDOWS = 6
WEAK_Z = 3.5


def report_why(z, held_windows):
    """Why a candidate's page says REPORT now, or None: the stack, or
    persistence with a positive stack."""
    if z is None:
        return None
    if z >= REAL_Z:
        return f"stack z {z:.1f} reads real (>= {REAL_Z:g})"
    if held_windows >= HELD_WINDOWS and z >= WEAK_Z:
        return f"held {held_windows} windows after the alert, stack z {z:.1f}"
    return None


def track_stack(seq, track):
    """The stack (stackcheck) along the line through an alert's track over
    the track's own frames, or None when it can't be had: the page's
    verdict, and the start of what the follow-up carries."""
    try:
        start, end = stack_span(track)
        st = stack_along(seq, line_through(track), start, end)
        return st if st.n else None
    except Exception as e:
        print(f"stack: {e}", file=sys.stderr)
        return None


def lifts_orbit_hold(off_orbit, motion_ok, held, on_line, st):
    """Does a candidate the orbit gate alone held page anyway, because its
    stack already reads real (REAL_Z) at the alert? Moving like a sungrazer
    (motion_ok) and held by nothing else."""
    if not (off_orbit and motion_ok and not held and not on_line and st):
        return False
    z = st.z_at()
    return z is not None and z >= REAL_Z


def page_for(paged, known, st):
    """What an alert's page says. "report": passed the page gates,
    unreported, and its stack reads real (z at REAL_Z or past). "watching":
    passed the gates, unreported, stack weak or none yet; the follow-up
    pages REPORT if the stack gets there. None: held by a gate, or a
    reported comet (notify.py says what it does with those)."""
    if not paged or known:
        return None
    z = st.z_at() if st else None
    return "report" if z is not None and z >= REAL_Z else "watching"


def form_lines(track):
    """A track's positions in Sungrazer's form layout, for a page before
    anything is measured frame by frame."""
    out = []
    for c in track:
        t = datetime.fromisoformat(c["time"])
        out.append("{:%H%M} {:.0f} {:.0f}".format(t, *own_report_xy(t, c["x"], c["y"])))
    return out


def stack_summary(f):
    return Stack.from_dict(f["stack"]).summary() if f.get("stack") else None


def extend_stack(f, seq, last, px, py, notify):
    """Add frame `last` to a follow-up's stack at its predicted position
    (px, py). A candidate that passed the page gates, is unreported and
    hasn't had a REPORT page yet gets one when its stack reaches REAL_Z:
    a .report.json beside the alert, a log record, and the notify command.
    (The comet of 2026-11-02 alerted 10:32 at a weak stack and faded at
    12:01; the stack along its chain was there to read all along.)"""
    st = Stack.from_dict(f["stack"])
    if st.add_frame(seq.significance(last), px, py, seq.times[last]):
        f["stack"] = st.to_dict()
    z = st.z_at()
    if f.get("report_paged") or f.get("known") or z is None:
        return
    held = f.get("held_windows", 0)
    if f.get("paged"):
        why = report_why(z, held)
    elif f.get("motion_ok") and z >= REAL_Z and held >= HELD_WINDOWS:
        # The orbit and line holds are for three-window coincidences, which
        # don't persist: a candidate moving like a sungrazer that the search
        # has held HELD_WINDOWS windows with a stack that reads real pages
        # REPORT despite them. (The comet of 2026-11-09 01:45 fit no family
        # orbit, 2369", and stacked to z 31 over the morning.)
        why = f"held {held} windows after the alert, stack z {z:.1f} reads real; the alert was held ({f.get('held_why')})"
    else:
        why = None
    if not why:
        return
    f["report_paged"] = True
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    lines, note = block(f["points"]) if len(f["points"]) >= 3 else (form_lines(f["track"]), "")
    path = f["alert"].replace(".json", ".report.json")
    summary = st.summary()
    json.dump({"kind": "report", "track": f["track"], "report": lines, "note": note, "frames": len(f["points"]),
               "other_instruments": f["others"], "possible_return": f.get("possible_return"),
               "known": None, "decided_utc": now.isoformat(timespec="seconds"),
               "lane_px": f.get("lane_px"), "heading_deg": f.get("heading_deg"), "paged": True,
               "found_by": f.get("found_by"), "orbit_rms": f.get("orbit_rms"), "off_orbit": f.get("off_orbit"),
               "line_score": f.get("line_score"), "on_line": f.get("on_line"), "stack": summary,
               "held_windows": f.get("held_windows", 0), "why": why,
               "confirmed": bool(f.get("confirmed"))}, open(path, "w"), indent=1)
    log("report", seen(f), now, alert=f["alert"], frames=len(f["points"]), note=why)
    print(f"REPORT {path} ({why})", flush=True)
    dispatch(notify, path)


def followed(c, t, pending):
    """Is candidate c at time t one of the objects already being followed?
    The follow-up knows where its comet is now, which the memory of where
    it was alerted doesn't: Kreutz comets speed up, so a straight line
    from the alert falls behind by the hour, and the search was re-alerting
    the comet it was following."""
    for f in pending:
        dt = (t - f["t"]) / FRAME
        if 0 <= dt <= CONFIRMED_LOST and np.hypot(f["x"] + f["vx"] * dt - c["x"],
                                                  f["y"] + f["vy"] * dt - c["y"]) <= FOLLOWED_PX + FOLLOWED_GROW * dt:
            return True
    return False


def off_lane_track(ch):
    """Is this chain of candidates an off-lane track: made of the off-lane
    pass's candidates alone, or found in the sector and then seen not to
    move as the lane does (its candidate of that window carries "off_flow")?"""
    return all(k.get("found_by") == "off-lane" for k in ch) or any(k.get("off_flow") for k in ch)


def lane_for(f, field):
    """The lane field a followed object's motion is held to: none for one
    found off the lane (--off-lane), which has no flow to run with. The
    comet of 2026-12-09 on CCOR-1, alerted off the lane at 01:45, was
    rejected five frames on as 100 deg off the lane's flow."""
    return None if f.get("found_by") == "off-lane" else field


def star_drift_at(seq, last, x, y):
    """The star field's drift (vx, vy) in report px a frame at (x, y), from
    frame last-1 to last (per CADENCE, so a missing frame between them
    doesn't double it), or None where it can't be measured: then the
    confirmation goes ahead without the star test, as it did before it."""
    if last < 1:
        return None
    k = (seq.times[last] - seq.times[last - 1]) / CADENCE
    if k <= 0:
        return None
    try:
        dr, dc = seq._displacement(last - 1, last)(seq.shape[0] - 1 - y, x)
    except ValueError:  # too few stars to align the two frames
        return None
    except Exception as e:  # a frame that won't load: never the follow-up's end
        print(f"star drift at ({x:.0f},{y:.0f}) failed: {e}", file=sys.stderr)
        return None
    return float(dc) / k, float(-dr) / k


def unlikely(points, field=None, H=FRAME_ROWS, star=None):
    """Why measured frames aren't a comet, or None: they don't lie on a
    line (report.RESIDUAL_PER_FRAME), the fitted motion is stationary, it
    moves with the stars (within vet.STAR_MATCH of `star`, their drift
    where it is, as the alert's own star test), or it runs against the
    lane. The alert's star test fits the raw frames along the search's
    track; the follow-up can then find a star nearby and confirm on it.
    CCOR-1's off-lane alert of 2026-12-24 23:30 at (236,167) ran along the
    field stop's edge at (+1.5,-1.5), and was confirmed at 00:15 on five
    frames at (+2.2,0) with the stars drifting (+1.9,0): a star coming out
    from behind the field stop at 23:00, paged as CONFIRMED."""
    vx, vy, resid = fit(points)
    if resid > RESIDUAL_PER_FRAME * len(points):
        return f"straight-line residual {resid:.1f} px over {len(points)} frames"
    if np.hypot(vx, vy) < STATIONARY:
        return f"stationary ({np.hypot(vx, vy):.1f} px/frame over {len(points)} frames)"
    if star is not None and np.hypot(vx - star[0], vy - star[1]) < STAR_MATCH:
        return f"moves with the stars ({vx:+.2f},{vy:+.2f}) vs drift ({star[0]:+.2f},{star[1]:+.2f})"
    if field is not None:
        _, x, y, _ = points[-1]
        return off_flow(field, x, y, vx, vy, H)
    return None


def follow_up(seq, last, pending, notify, render=False, chains=(), field=None, reps=None):
    """Keep measuring alerted objects in each new frame. Once one has been
    seen in MIN_POINTS frames it's 'confirmed': the alert's .confirmed.json
    gets the report block and the notify command runs on it. It's then
    still followed, re-rendered every render_every() frames if --render, until
    it has been missing for CONFIRMED_LOST frames in a row (logged as
    ended); a candidate missing CONFIRM_LOST frames before confirmation is
    logged as faded. A frame where the single-frame measurement fails but
    the search's chains still hold the object (chained, or for a confirmed
    object reanchored) holds it: the follow-up moves to where the chain
    says and the misses don't grow, but nothing is measured, so the frame
    counts toward neither confirmation nor the report block. (It used to
    count: the search stacks eight frames, so a chain goes on holding an
    object for two hours after it's gone, and the satellite glint of
    2026-10-21 05:30-06:30 was "confirmed" at 07:31 on a fifth point no
    frame showed.) An object is confirmed on a frame it was measured in.
    At the confirming frame the measured points are vetted (unlikely):
    what fails is logged as rejected and dropped, with no notification
    and no render.
    A follow-up also ends (or fades) without waiting out its misses when
    it's due behind the occulter (within OCCULTED_MARGIN of occulted_r),
    or when it hasn't been seen for longer than its misses allow, as
    after a gap in the feed: frames that never came counted no misses,
    and a prediction hours old found whatever was there."""
    keep = []
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    try:
        sun = seq.sun_rc()
        sx, sy = sun[1], seq.shape[0] - 1 - sun[0]
        occ = occulted_r(seq.significance(last), sun, R_MIN)
    except Exception as e:  # a frame that can't be read mustn't stop the follow-up
        print(f"occulter: {e}", file=sys.stderr)
        occ = None

    def drop(f, note=None):
        if f.get("confirmed"):
            log("ended", seen(f), now, alert=f["alert"], frames=len(f["points"]), known=f.get("known"),
                where=where_lost(f["x"], f["y"], seq.shape, seq.sun_rc()), **({"note": note} if note else {}))
            if render and not rendering(f):
                start_render(f)  # the whole passage
        else:
            log("faded", seen(f), now, alert=f["alert"], **({"note": note} if note else {}))

    for f in pending:
        dt = (seq.times[last] - f["t"]) / FRAME
        if round(dt) < 1:
            keep.append(f)
            continue
        allowed = CONFIRMED_LOST if f.get("confirmed") else CONFIRM_LOST
        if round(dt) > allowed:
            drop(f, f"not seen for {dt * FRAME.total_seconds() / 3600:.1f} h (a gap in the feed)")
            continue
        px, py = predicted(f, seq.times[last], dt)[:2] if f.get("confirmed") else \
            (f["x"] + f["vx"] * dt, f["y"] + f["vy"] * dt)
        if occ is not None and np.hypot(px - sx, py - sy) <= occ + OCCULTED_MARGIN:
            drop(f, "behind the occulter")
            continue
        pts = measure(seq, last, f["x"] + f["vx"] * dt, f["y"] + f["vy"] * dt, f["vx"], f["vy"],
                      back=0, ahead=0, lost=0)
        held = chained(f, chains, seq.times[last], dt) if not pts else None
        velocity = None
        if not pts and not held and f.get("confirmed"):
            # where the line through its recent points says, rather than
            # where its latest step says; then a search chain near there
            px, py, vx, vy = predicted(f, seq.times[last], dt)
            pts = measure(seq, last, px, py, vx, vy, back=0, ahead=0, lost=0)
            if pts:
                velocity = (vx, vy)
            else:
                hit = reanchored(f, chains, seq.times[last], dt)
                if hit:
                    held, velocity = hit
        if pts and reps and not f.get("known") and not f.get("report_paged") and INSTRUMENT.source == "lasco":
            # Check the newest measurement before either route to a page.
            t, x, y, _ = pts[-1]
            vx, vy = velocity or ((x - f["x"]) / dt, (y - f["y"]) / dt)
            try:
                entering = entering_at(t, x, y, vx, vy, reps)
                if entering:
                    f["known"] = entering
                    print(f"{t:%H:%M} {Path(f['alert']).stem} is {who(entering)}, by position", file=sys.stderr)
            except Exception as e:
                print(f"{t:%H:%M} entering report check failed: {e}", file=sys.stderr)
        if f.get("stack"):
            # the stack grows by this frame where the object was found
            # (measured, else the search's chain, else predicted), and the
            # windows the search or the follow-up has held it are counted:
            # a candidate pages REPORT once on the stack or on persistence
            x_, y_ = (pts[-1][1], pts[-1][2]) if pts else (held[1], held[2]) if held else (px, py)
            f["held_windows"] = f.get("held_windows", 0) + (1 if (pts or held) else 0)
            try:
                extend_stack(f, seq, last, x_, y_, notify)
            except Exception as e:
                print(f"stack: {e}", file=sys.stderr)
        if held and not pts:
            # the search still has it: follow its position, measure nothing
            t, x, y, _ = held
            f["vx"], f["vy"] = velocity or ((x - f["x"]) / dt, (y - f["y"]) / dt)
            f["t"], f["x"], f["y"] = t, x, y
            keep.append(f)
            continue
        if not pts:
            f["misses"] += 1
            if f["misses"] < allowed:
                keep.append(f)
            else:
                drop(f)
            continue
        f["misses"] = 0
        f["points"].append(pts[-1])
        f["since_render"] = f.get("since_render", 0) + 1
        t, x, y, _ = pts[-1]
        f["vx"], f["vy"] = velocity or ((x - f["x"]) / dt, (y - f["y"]) / dt)
        f["t"], f["x"], f["y"] = t, x, y
        # one frame off the line (a star or a noise peak measured for the
        # comet) is left out (report.inliers); with fewer than MIN_POINTS
        # left the confirmation waits for the next frame
        use, _ = inliers(f["points"])
        if not f.get("confirmed") and len(use) >= MIN_POINTS:
            why = unlikely(use, lane_for(f, field), seq.shape[0] if field is not None else FRAME_ROWS,
                           star=star_drift_at(seq, last, x, y))
            if why:
                # A crooked line of faint points is the one rejection that can be
                # wrong (the comet of 2026-11-09 01:45, 2-3 sigma a frame, 3.1 px
                # over 5): remembered as the alert, so a chain the search goes on
                # holding revives it (REVIVE); stationary or against the flow stays
                # a veto.
                remember(seen(f)[-1], f"alert: {Path(f['alert']).stem}" if why.startswith("straight-line")
                         else f"auto: {why}")
                log("rejected", seen(f), now, alert=f["alert"], frames=len(f["points"]), note=why,
                    points=[[t.isoformat(), round(x, 1), round(y, 1), round(s, 1)] for t, x, y, s in f["points"]])
                print(f"REJECTED {f['alert']} ({len(f['points'])} frames, {why})", flush=True)
                continue
            f["confirmed"] = True
            f["confirmed_utc"] = now.isoformat(timespec="seconds")
            lines, note = block(f["points"])
            path = f["alert"].replace(".json", ".confirmed.json")
            # the confirmation is the REPORT page for a candidate whose stack
            # hadn't got there; after this the stack doesn't page again
            already, f["report_paged"] = bool(f.get("report_paged")), True
            json.dump({"kind": "confirmed", "track": f["track"], "report": lines, "note": note,
                       "report_paged": already, "possible_return": f.get("possible_return"),
                       "frames": len(f["points"]), "other_instruments": f["others"],
                       "known": f.get("known"), "decided_utc": now.isoformat(timespec="seconds"),
                       "lane_px": f.get("lane_px"), "heading_deg": f.get("heading_deg"), "paged": f.get("paged"),
                       "found_by": f.get("found_by"), "orbit_rms": f.get("orbit_rms"), "off_orbit": f.get("off_orbit"),
                       "line_score": f.get("line_score"), "on_line": f.get("on_line"),
                       "escape_ratio": f.get("escape_ratio"), "too_fast": f.get("too_fast"),
                       "stack": stack_summary(f)},
                      open(path, "w"), indent=1)
            log("confirmed", seen(f), now, alert=f["alert"], frames=len(f["points"]), note=note,
                known=f.get("known"))
            print(f"CONFIRMED {path} ({len(f['points'])} frames, {note})", flush=True)
            dispatch(notify, path)
            if render:
                start_render(f)
        elif f.get("confirmed") and render and f["since_render"] >= render_every(len(f["points"])) \
                and not rendering(f):
            start_render(f)
        keep.append(f)
    return keep


def log(kind, track, decided, **extra):
    rec = {"kind": kind, "decided_utc": decided.isoformat(timespec="seconds"),
           "first": track[0]["time"], "last": track[-1]["time"],
           "x": track[-1]["x"], "y": track[-1]["y"], "vx": track[-1]["vx"], "vy": track[-1]["vy"]}
    rec.update(extra)
    with open(LIVE / "log.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")


def animation(seq, track, path, *, review=False, method=None):
    """Crops of the raw and significance frames along the track, as a GIF:
    the eight frames ending at the alert's, the crop following the last
    detection carried along its motion by time, not by frame count, so
    across a gap in the frames it lands where the object would be. Tick
    marks either side of that place: full in the frames the linked
    windows covered, where the search saw it, half-bright in the earlier
    ones, where it's only the line run back (the search never looked
    there, and 'tracked behind the occulter' was asked about it), and
    none where the place is off the frame (the crop is black there)."""
    if review:
        visual_review.write(seq, track, path, method)
        return
    last = track[-1]
    i_last = last["frame"]
    n = len(last.get("per_frame") or ()) or 1
    seen_from = min(c["frame"] for c in track) - n + 1  # the first frame of the first window
    H, W = seq.shape
    frames = []
    for i in range(max(i_last - 7, 0), i_last + 1):
        k = (seq.times[i] - seq.times[i_last]) / CADENCE
        x, y = last["x"] + last["vx"] * k, last["y"] + last["vy"] * k
        r, c = seq.report_to_rc(x, y)
        r, c = int(round(r)), int(round(c))
        tick = (TICK_SEEN if i >= seen_from else TICK_GUESS) if 0 <= r < H and 0 <= c < W else None
        tiles = [display_tile(tile(img, r, c), hi, tick)
                 for img, hi in ((seq.raw(i), 99.5), (seq.significance(i), 99.7))]
        frames.append(Image.fromarray(np.kron(np.hstack(tiles), np.ones((3, 3), np.uint8))))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=400, loop=0)


def save_state(done, chains, pending, span, path=None, *, shortlist=None):
    """The watcher's working state, for a restart: the windows searched
    within `span` of the newest, the open chains, and the follow-ups (a
    render's process handle is dropped)."""
    if not done:
        return
    path = path or LIVE / "state.json"
    newest = max(done)
    d = {"done": sorted(t.isoformat() for t in done if newest - t <= span),
         "chains": chains,
         "pending": [{k: v for k, v in f.items() if k != "render_proc"}
                     | {"t": f["t"].isoformat(),
                        "points": [[t.isoformat(), float(x), float(y), float(s)] for t, x, y, s in f["points"]]}
                     for f in pending]}
    if shortlist is not None:
        d["shortlist"] = shortlist
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(d))
    tmp.replace(path)


def load_state(now, span, path=None, *, shortlist=None):
    """(done, chains, pending) as saved, or empty when there's no state or
    its newest window is more than `span` before `now`. Restore a
    shortlist in place only if its search and linking settings match."""
    path = path or LIVE / "state.json"
    if not path.exists():
        return set(), [], []
    d = json.loads(path.read_text())
    done = {datetime.fromisoformat(t) for t in d["done"]}
    if not done or now - max(done) > span:
        return set(), [], []
    if shortlist is not None and d.get("shortlist", {}).get("settings") == shortlist["settings"]:
        shortlist["chains"] = d["shortlist"]["chains"]
        shortlist["orbit"] = d["shortlist"].get("orbit", [])
        if "c2" in shortlist:
            shortlist["c2"] = d["shortlist"].get("c2", [])
    pending = [f | {"t": datetime.fromisoformat(f["t"]),
                    "points": [(datetime.fromisoformat(t), x, y, s) for t, x, y, s in f["points"]]}
               for f in d["pending"]]
    for f in pending:  # saved before the follow-up carried these: the alert files have them
        files = alert_files(Path(f["alert"]).stem)
        f.setdefault("decided_utc", (files["alert"] or {}).get("decided_utc"))
        f.setdefault("confirmed_utc", (files["confirmed"] or {}).get("decided_utc"))
    return done, d["chains"], pending


def alert_files(name):
    """An alert's .json and .confirmed.json as dicts (None where missing);
    an old alert file that's a bare track list is wrapped."""
    out: dict[str, dict | None] = {}
    for key, suffix in (("alert", ".json"), ("confirmed", ".confirmed.json")):
        p = LIVE / "alerts" / f"{name}{suffix}"
        if not p.exists():
            out[key] = None
            continue
        d = json.load(open(p))
        out[key] = d if isinstance(d, dict) else {"track": d}
    return out


STATUS_RECENT = 20  # decisions shown on the status page
STATUS_REPORTS_EVERY = timedelta(hours=1)  # how often the page's after-the-fact matches refresh


def pictures(name, root=None):
    """A render's pictures for the status page, as paths relative to
    the live directory: the plain preview and each style preset's crop, field and
    still, whichever exist; None without a render."""
    d = (root or DATA / f"render{INSTRUMENT.tag}") / name
    if not (d / "preview.gif").exists():
        return None
    out: dict = {"preview": f"../render{INSTRUMENT.tag}/{name}/preview.gif", "styles": {}}
    files = [d / "preview.gif"]
    for sd in sorted(d.glob("style-*")):
        have = {k: f"../render{INSTRUMENT.tag}/{name}/{sd.name}/{f}" for k, f in
                (("crop", "crop.gif"), ("field", "field.gif"), ("still", "still.png")) if (sd / f).exists()}
        if have:
            out["styles"][sd.name[len("style-"):]] = have
            files += [sd / f for f in ("crop.gif", "field.gif", "still.png") if (sd / f).exists()]
    # the newest of them, so the page's cache-buster changes whenever any
    # picture is remade (kreutz.style can rerun without touching the preview)
    made = datetime.fromtimestamp(max(f.stat().st_mtime for f in files), timezone.utc).replace(tzinfo=None)
    out["made_utc"] = made.isoformat(timespec="seconds")
    return out


REPORT_ID = re.compile(r"report_[a-z]+_\d{14}")


def first_finds(log):
    """{report id: (first found, first confirmed)} over a watcher's log:
    when it first alerted on or matched anything to each report, and when
    it first confirmed it. A faint comet the follow-up loses is found again
    later as a new alert with its own times (Ruan's CCOR-2 comet: found on
    CCOR-1 at 01:47 on 2026-11-15, again at 14:16), and the status page's
    badge measured that one, "reported 14.2 h before we found it" for a
    lag of 1.8 h."""
    out: dict[str, tuple[str | None, str | None]] = {}
    for r in log:
        rid = (r.get("known") or {}).get("id")
        if not rid:
            m = REPORT_ID.search(r.get("report") or "")
            rid = m.group(0) if m else None
        t = r.get("decided_utc")
        if not rid or not t:
            continue
        found, conf = out.get(rid, (None, None))
        if r.get("kind") in ("alert", "reported"):
            found = earliest(found, t)
        elif r.get("kind") == "confirmed":
            conf = earliest(conf, t)
        out[rid] = (found, conf)
    return out


def earliest(*times):
    """The earliest of some ISO times, ignoring Nones; None if there are none."""
    return min((t for t in times if t), default=None)


def status(chains, pending, t, recent, now, rendered=lambda name: None,
           files_of=lambda name: {"alert": None, "confirmed": None}, reps=None, waiting=None, firsts=None):
    """The status page's data: what's open, what's being followed and at
    which stage, and the last decisions. Paths are relative to the live
    directory; "measure_prefix" + an object's "alert" is its kreutz.report command.
    Each object's "report" is the Sungrazer report that fits it as of now
    (best_report): a match by position, from when it was decided or found
    now in reps, else the guess by time it was filed under.
    rendered(name) gives a render's pictures() or None; files_of(name) an
    alert's files (alert_files), which carry the full track and the times
    the object was found and confirmed, whatever the log window shows.
    firsts (first_finds over the whole log) gives each matched report's
    first_found_utc and first_confirmed_utc: the comet's, not the alert's."""
    longest = max(chains, key=len) if chains else None

    def with_firsts(e, found, confirmed):
        report = e.get("report") or {}
        rid = report.get("id") if report.get("how") != "trial" else None
        f, c = (firsts or {}).get(rid, (None, None))
        return dict(e, first_found_utc=earliest(f, found), first_confirmed_utc=earliest(c, confirmed))

    by_id = {r["id"]: r for r in reps or []}
    withdrawn = retracted(reps) if reps else set()

    def with_url(known, report=None):
        """The known record with the report's page; older log entries have
        only the 'Reporter report_xx_... (CCOR1)' string, so pull the id out
        and fill the rest in from the fetched reports when it's there."""
        if not known and report:
            m = re.match(r"(.*?)\s*(report_[a-z]+_\d{14})\s*(?:\((\w+)\))?", report)
            known = {"reporter": m.group(1), "id": m.group(2), "telescope": m.group(3)} if m else None
        if not known or not known.get("id"):
            return known
        if known.get("how") == "trial" and known["id"] in withdrawn:
            return None
        r = by_id.get(known["id"])
        if r and not (known.get("posted_utc") and known.get("group")):  # group: records from before it was kept
            known = {k: r.get(k) for k in ("reporter", "id", "telescope", "posted_utc", "kind", "group")} \
                | {k: v for k, v in known.items() if v is not None}
        return dict(known, url=report_url(known["id"]))

    following = []
    name: str | None
    for f in pending:
        name = Path(f["alert"]).stem
        following.append(with_firsts({
            "name": name, "alert": f"alerts/{name}.json", "gif": f"alerts/{name}.gif",
            "stage": "confirmed" if f.get("confirmed") else "candidate",
            "points": len(f["points"]), "misses": f["misses"],
            "first": f["track"][0]["time"], "last_seen": f["t"].isoformat(timespec="seconds"),
            "x": f["x"], "y": f["y"], "vx": f["vx"], "vy": f["vy"],
            "known": with_url(f.get("known")), "others": len(f.get("others") or []),
            "lane_px": f.get("lane_px"), "heading_deg": f.get("heading_deg"), "paged": f.get("paged"),
            "page_gate": f.get("page_gate"), "flow_deg": f.get("flow_deg"),
            "found_by": f.get("found_by"), "orbit_rms": f.get("orbit_rms"), "off_orbit": f.get("off_orbit"),
            "line_score": f.get("line_score"), "on_line": f.get("on_line"),
            "escape_ratio": f.get("escape_ratio"), "too_fast": f.get("too_fast"),
            "stack": stack_summary(f), "report_paged": f.get("report_paged"), "review": f.get("review", False),
            "near_lane": f.get("near_lane"),  # files from before the heading gate
            "decided_utc": f.get("decided_utc"), "confirmed_utc": f.get("confirmed_utc"),
            "report": with_url(best_report(f.get("known"), seen(f), reps, held=bool(f.get("confirmed")))
                               or f.get("possible_return")),
            "pictures": rendered(name), "rendering": rendering(f)}, f.get("decided_utc"), f.get("confirmed_utc")))
    # what a followed object is known as now, for its earlier log lines
    # (an alert and a confirmation decided before a report or a sighting
    # named it)
    known_now = {Path(f["alert"]).stem: f.get("known") for f in pending if f.get("known")}
    decisions = []
    for r in recent:
        name = Path(r["alert"]).stem if r.get("alert") else None
        files = files_of(name) if name else {"alert": None, "confirmed": None}
        track = (files["alert"] or {}).get("track")
        known = with_url(r.get("known") or (known_now.get(name) if name else None), r.get("report"))
        found = (files["alert"] or {}).get("decided_utc") or (r["decided_utc"] if r["kind"] in ("alert", "reported") else None)
        confirmed = (files["confirmed"] or {}).get("decided_utc")
        decisions.append(with_firsts({
            "kind": r["kind"], "decided_utc": r["decided_utc"], "first": r["first"], "last": r["last"],
            "review": r.get("review", False),
            "x": r["x"], "y": r["y"], "name": name, "gif": f"alerts/{name}.gif" if name else None,
            "known": known, "how": r.get("how"), "frames": r.get("frames"), "note": r.get("note"),
            "where": r.get("where"),
            "found_utc": found, "confirmed_utc": confirmed,
            "report": with_url(best_report(known, track, reps, held=r["kind"] in ("confirmed", "ended"))
                               or (files["alert"] or {}).get("possible_return")),
            "pictures": rendered(name) if name else None}, found, confirmed))
    return {"instrument": INSTRUMENT.label, "measure_prefix": INSTRUMENT.measure_cmd(""), "real_z": REAL_Z,
            "updated_utc": now.isoformat(timespec="seconds"), "window_utc": t.isoformat(timespec="seconds"),
            "open": len(chains), "longest": len(longest) if longest else 0,
            "longest_at": [longest[-1]["x"], longest[-1]["y"]] if longest else None,
            "following": following, "recent": decisions, "waiting": waiting}


# The shortlist (--shortlist T:L): a second search of the lane at a lower
# threshold T, its own chains (linked as the search's are, --link-miss and
# all), and an entry for a chain that reaches L windows moving like a
# sungrazer (the page gates, no line through it, not yesterday's ghost),
# not known and not already the search's or the follow-up's. The entries
# are on the status page. --review-pages can also request a visual check.
# Hunters report faint CCOR-2 comets that sit at 4-6 in our stacks for
# hours, below the search's 6.0: replayed over CCOR-2's 2026-10-01..12-17
# (threshold-replay.py --miss=1 --link=4), 27 of 48 reported comets are
# listed at 5.0 against 23 at 6.0, Yang's of 11-26 five hours before his
# first point, and his and Ruan's of 12-17 at 11:00, three hours before
# his post; and 3.5 entries a day that weren't reported comets, before
# the star, stationary and single-frame line vetoes that replay can't run.
SHORTLIST_SHOW = timedelta(hours=36)  # on the status page
SHORTLIST_SAME_PX = 30.0  # an entry carried along its motion this near a new chain is the same object
SHORTLIST_SAME_WINDOWS = 24  # for this many windows after its last
# Tighter than the page gates: the seven CCOR-2 comets alerted and confirmed
# or reported over 2026-11-22..12-17 lay 39-108 px from the lane and 3-9 deg
# off its flow. Replayed over 12-14..12-17 (5.0:4) the list had Barraclough's
# comet at 15:45 on 12-14, 3.5 h before the search's alert (4 px, 2 deg),
# and Yang's at 11:00 on 12-17 (8 px, 1 deg), with 9 entries that weren't:
# six 84-183 px out along the coronal rays, three 15-20 deg off the flow.
# These gates keep both comets and two of the nine.
SHORTLIST_LANE_PX = 130
SHORTLIST_FLOW = 12  # deg
REVIEW_Z = 3.0  # the faint CCOR-2 comet of Nov 22 stacked to 3.4, Yang's Dec 17 shortlist to 4.2
REVIEW_WINDOW = timedelta(hours=1)
# The first eight measurements of each of eleven rendered CCOR-2 tracks
# fit a trial to within 5.3 px. Use a tighter limit for one search peak.
REVIEW_RMS = 6.0
EARLIER_RMS = 4.0
REVIEW_ORBIT_N = 6
REVIEW_ORBIT_MIN = 5.5
REVIEW_ORBIT_PEAK = 6.0


def shortlist_arg(s):
    """--shortlist's T:L, as (threshold, windows)."""
    thr, _, n = s.partition(":")
    try:
        thr, n = float(thr), int(n)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected T:L, like 5.0:4, not {s!r}")
    if n < 2:
        raise argparse.ArgumentTypeError("L must be at least 2")
    return thr, n


def read_shortlist(since):
    """The shortlist's entries listed since `since`, oldest first."""
    path = LIVE / "shortlist.jsonl"  # LIVE at call time: scripts/live-replay.py points it at its own directory
    if not path.exists():
        return []
    out = []
    for ln in open(path):
        try:
            e = json.loads(ln)
        except ValueError:
            continue
        if e.get("decided_utc", "") >= since.isoformat():
            out.append(e)
    return out


def shortlisted(c, t, entries):
    """Is candidate c (at t) an object already on the list: an entry whose
    motion, carried on from its last window, lands within SHORTLIST_SAME_PX?"""
    for e in entries:
        k = (t - datetime.fromisoformat(e["last"])) / FRAME
        if 0 <= k <= SHORTLIST_SAME_WINDOWS and \
                np.hypot(e["x"] + e["vx"] * k - c["x"], e["y"] + e["vy"] * k - c["y"]) <= SHORTLIST_SAME_PX:
            return True
    return False


def already_tracked(c, t, chains, link):
    """A pair can precede the main search's decision, including when
    both searches see the comet. Don't page it again hours later when
    the main search carries its chain across a weak window (Nov 9)."""
    for chain in chains:
        if len(chain) < link:
            continue
        prev = chain[-1]
        steps = (t - datetime.fromisoformat(prev["time"])) / FRAME
        if steps == 0 and np.hypot(prev["x"] - c["x"], prev["y"] - c["y"]) <= SHORT_SEP_PX:
            return True
        if 0 < steps <= 1 and links(prev, c, steps) is not None:
            return True
    return False


def current_window(t, newest):
    """On restart, the watcher can have half a day of windows to search.
    Reserve early prompts for the latest hour of data. A delayed feed's
    newest exposure still qualifies, however long it took to arrive."""
    return timedelta(0) <= newest - t <= REVIEW_WINDOW


def c2_later_tracks(history, primary, threshold, times, last):
    """On Dec 12 the C2 comet ranked 17th, 2nd and 8th. Keep the first
    window's runners-up outside the main search and test a linked triple
    only once the next five exposures have actually been processed."""
    t = times[last]
    count = 3 + C2_LATER
    rows = [dict(c, time=t.isoformat()) for c in primary[:2 * CFAR_K]
            if c["score"] >= 5.5 and len(c["per_frame"]) == 4]
    history.append((t.isoformat(), threshold, rows))
    del history[:-count]
    if len(history) < count or not current_window(t, times[-1]):
        return []
    # A skipped window, a late insertion or a restart must not let
    # measurements from either part leak into the other.
    observed = times[last + 1 - count:last + 1]
    if [h[0] for h in history] != [u.isoformat() for u in observed]:
        return []
    if t - observed[2] > timedelta(hours=2, minutes=1):
        return []
    steps = [(b - a) / FRAME for a, b in zip(observed[:2], observed[1:3])]
    if any(round(s) != 1 for s in steps):
        return []
    (_, cut_a, first), (_, cut_b, middle), (_, cut_c, final) = history[:3]
    out = []
    for b in middle:
        if b["score"] < cut_b:
            continue
        a = next((p for p in first if p["score"] < cut_a and links(p, b, steps[0]) is not None), None)
        if a is None:
            continue
        c = next((p for p in final if p["score"] >= cut_c and links(b, p, steps[1]) is not None), None)
        if c is not None:
            out.append([a, b, c])
    return out


def orbit_review_pairs(previous, candidates, t, window_thr):
    """Two consecutive six-frame stacks, with signal in every frame.
    Their five shared frames aren't independent evidence. Require a
    consistent position and velocity, then test the full seven-frame
    arc against offset tracks before listing it. Keep this pass out of
    the main search's chains, confirmation and known-object memory."""
    current = [dict(asdict(c), time=t.isoformat()) for c in candidates
               if c.score >= max(REVIEW_ORBIT_MIN, window_thr) and len(c.per_frame) == REVIEW_ORBIT_N
               and min(c.per_frame) >= 1.0 and np.hypot(c.vx, c.vy) >= INSTRUMENT.page_speed]
    current = cfar(current, REVIEW_ORBIT_MIN, t, "review orbit ")
    pairs = []
    for c in current:
        for a in previous:
            if t - datetime.fromisoformat(a["time"]) != FRAME or max(a["score"], c["score"]) < REVIEW_ORBIT_PEAK:
                continue
            miss = links(a, c, 1)
            if miss is not None and miss <= 1.5 and np.hypot(c["vx"] - a["vx"], c["vy"] - a["vy"]) <= 1.0:
                pairs.append([a, c])
                break
    return current, pairs


def steady_pair(ch):
    """Two eight-frame windows with the same best velocity and no
    weak frame. The ordinary shortlist can have a gap. This pair can't."""
    a, b = ch[-2:]
    if (a["vx"], a["vy"]) != (b["vx"], b["vy"]):
        return False
    if datetime.fromisoformat(b["time"]) - datetime.fromisoformat(a["time"]) != FRAME:
        return False
    if not all(len(c["per_frame"]) == 8 and min(c["per_frame"]) >= 1.0 and c["score"] >= 5.0 for c in (a, b)):
        return False
    miss = links(a, b, 1)
    return miss is not None and miss <= 1.5


def earlier_candidate(c, threshold):
    """A faint eight-frame peak with broad support inside its window.
    Bright candidates already have the main search and its own checks."""
    per = c["per_frame"]
    return (5.0 <= c["score"] < min(6.0, threshold) and len(per) == 8
            and min(per) > 0 and sum(v >= 1 for v in per) >= 7)


def earlier_stack(seq, ch):
    """Carry the winning search velocity back four more exposures, with
    no further tuning. Each of the two disjoint spans and their union
    must hold up after dropping the brightest frame of each path."""
    start, end, where = visual_review.path_span(ch, "earlier")
    st = stack_along(seq, where, start, end)
    if st.times != [start + i * FRAME for i in range(12)] or min(st.values) < 1:
        return None
    before = st.z_at(end - 8 * FRAME)
    full = st.z_at()
    if before is None or before < 1.5 or full is None or full < 3.5 or st.summary()["beaten"]:
        return None
    trigger = st.tail(8)
    z = trigger.z_at()
    if z is None or z < REVIEW_Z or trigger.summary()["beaten"]:
        return None
    return st


def review_flow(method):
    if method == "later":
        return 30  # C2 also requires five independent later exposures
    # Allow the normal angle only with an orbit or a check outside
    # the search window. Dec 5 was 14 degrees off the flow, Dec 18 17.
    return PAGE_FLOW if method in ("orbit", "earlier") else SHORTLIST_FLOW


def for_review(field, c, px, flow, st, *, method=None):
    """The stricter shortlist geometry and the lane's speed, with signal
    left after dropping the brightest frame. A reason to look, never a
    reason to skip confirmation or promote the track to REPORT."""
    z = st.z_at() if st else None
    if method == "later":
        return (z is not None and z >= REVIEW_Z and st.n >= 5 and min(st.values) >= 1
                and st.summary()["beaten"] == 0 and px <= 40 and flow <= review_flow(method))
    return (z is not None and z >= REVIEW_Z and px <= SHORTLIST_LANE_PX and flow <= review_flow(method)
            and (not method or st.summary()["beaten"] == 0)
            and in_lane(field, c["x"], c["y"], c["vx"], c["vy"], FRAME_ROWS))


def reviewed(c, t, revived=None):
    """The shortlist can precede the alert by one or more windows. Check
    its on-disk history too so a restart doesn't repeat that review."""
    prior = [e for e in read_shortlist(t - SHORTLIST_SAME_WINDOWS * FRAME) if e.get("review")]
    if shortlisted(c, t, prior):
        return True
    try:
        return any((alert_files(name)["alert"] or {}).get("review") for name in revived or ())
    except (OSError, ValueError) as e:
        print(f"review history unavailable: {e}", file=sys.stderr)
        return True  # don't repeat the interruption


def review_path(ch, st, method=None):
    """Sample the path used for the stack at the first, middle and last
    contributing exposures. The window endpoints alone can agree while
    the extrapolation through the stack drifts well off any orbit."""
    if not st or len(st.times) < 3:
        return []
    _, _, where = visual_review.path_span(ch, method)
    times = st.times
    return [{"time": t.isoformat(), "x": x, "y": y}
            for t in (times[0], times[(len(times) - 1) // 2], times[-1]) for x, y in (where(t),)]


def review_rms(ch):
    """Distance to one CCOR-2 trial orbit, in pixels. Restrict only
    early interruptions. The ordinary search can follow other tracks."""
    try:
        pts = [(datetime.fromisoformat(c["time"]), c["x"], c["y"]) for c in ch]
        return min(trial_rms(pts, search_family()), default=None)
    except Exception as e:
        print(f"review orbit fit failed: {e}", file=sys.stderr)
        return None


def check_shortlist(entry, seq, last, field, pending, reps, earlier=None):
    """Apply the extra checks needed before interrupting someone. Reading
    the report site costs time, so do it only for plausible new tracks."""
    ch = entry["track"]
    c = ch[-1]
    method = entry.get("method")
    if method == "earlier":
        if earlier is None:
            return False
        st = earlier
        entry["earlier"] = st.summary(st.times[3])
        entry["trigger"] = st.tail(8).summary()
        entry["stack_start"] = st.times[0].isoformat()
    elif method == "steady":
        start, end, where = visual_review.path_span(ch, method)
        st = stack_along(seq, where, start, end)
        if st.n != 9:
            return False
    else:
        st = track_stack(seq, ch)
        if method == "orbit" and (not st or st.n != REVIEW_ORBIT_N + 1):
            return False
    entry["stack"] = st.summary() if st else None
    if not for_review(field, c, entry["lane_px"], entry["flow_deg"], st, method=method):
        return False
    if method == "later":
        # C2 has no CCOR orbit grid. Freeze the original fit and test it
        # on five new exposures. Each half drops its own brightest sample.
        end = seq.times[last + C2_LATER]
        extra = stack_along(seq, line_through(ch), seq.times[last + 1], end)
        if not for_review(field, c, entry["lane_px"], entry["flow_deg"], extra, method=method):
            return False
        entry["later"] = extra.summary()
        entry["through"] = end.isoformat()
    else:
        fit = review_path(ch, st, method)
        rms = review_rms(fit)
        if rms is None or not np.isfinite(rms):
            return False
        entry["review_rms_px"] = round(rms, 2)
        if rms > (EARLIER_RMS if method == "earlier" else REVIEW_RMS):
            return False
    ratio = escape_ratio(fit if method == "earlier" else ch)
    if ratio is not None and ratio > ESCAPE_MARGIN:
        return False
    motion = follow(seq, last, c["x"], c["y"], c["vx"], c["vy"])
    if motion.is_star or motion.is_stationary:
        return False
    if INSTRUMENT.line_like and line_like(seq, last, c["x"], c["y"], c["vx"], c["vy"]):
        return False
    t = seq.times[last]
    # A report can land while the lookup or the pictures are in progress.
    entry["reports_checked_utc"] = datetime.now(timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds")
    fresh = latest_reports()
    reports = fresh if fresh is not None else reps
    entry["reports_checked"] = fresh is not None
    entry["known"] = reported_by(ch, t, reports) if reports else None
    entry["other_instruments"] = unclaimed(other_instruments(ch, reports), pending)
    return not entry["known"] and not entry["other_instruments"]


def dispatch(notify, path):
    if notify:
        try:
            subprocess.Popen(shlex.split(notify) + [str(path)])
        except OSError as e:
            print(f"notify failed: {e}", file=sys.stderr)


def shortlist_window(seq, last, t, candidates, thr, link, miss, sl_chains, chains, pending, field, sun_xy, window_thr,
                     review_pages=False, notify=None, reps=None, orbit_pairs=(), main_link=3, main_threshold=6.0):
    """One window of the shortlist: its search, its chains grown, and an
    entry for each that reaches `link` windows and holds up. Returns the
    chains. A window the search's CFAR found disturbed (window_thr, the
    raised threshold there, else 0) holds the shortlist to that too; it has
    no CFAR of its own: CCOR-2's windows have 40-80 candidates over 5.0,
    and the CFAR_K-th of them (5.4-7.0 on 2026-12-17 09:00-11:45) was over
    Yang's comet in every window that morning."""
    cands = [asdict(c) for c in candidates if c.score >= max(thr, window_thr)
             and consistent(c.per_frame) and np.hypot(c.vx, c.vy) >= LIVE_SPEED_MIN]
    for c in cands:
        c["time"] = t.isoformat()
    grown, used, kept = [], set(), []
    for ch in sl_chains:
        prev = ch[-1]
        steps = (t - datetime.fromisoformat(prev["time"])) / FRAME
        if not 1 <= round(steps) <= 1 + MAX_MISSING + miss:
            continue
        for k, c in enumerate(cands):
            if k not in used and links(prev, c, steps) is not None:
                used.add(k)
                grown.append(ch + [c])
                break
        else:
            if round(steps) <= miss:
                kept.append(ch)
    sl_chains = grown + kept + [[c] for k, c in enumerate(cands) if k not in used]
    backfill = review_pages and not current_window(t, seq.times[-1])
    ready: list[tuple[list, str | None]] = [
        (ch, None) for ch in sl_chains if len(ch) == link and ch[-1]["time"] == t.isoformat()]
    if review_pages and not backfill:
        ready.extend((ch, "orbit") for ch in orbit_pairs)
        ready.extend((ch[-2:], "steady") for ch in grown if 2 <= len(ch) < link and steady_pair(ch))
        if not window_thr:
            ready.extend(([c], "earlier") for c in cands if earlier_candidate(c, main_threshold))
    if ready:
        list_ready(ready, seq, last, chains, pending, field, sun_xy, review_pages, notify, reps, main_link, backfill)
    return sl_chains


def list_ready(ready, seq, last, chains, pending, field, sun_xy, review_pages, notify, reps, main_link, backfill=False):
    """Vet and write shortlist entries. last is the last search detection,
    even when a review has waited for independent follow-up exposures."""
    t = seq.times[last]
    entries = read_shortlist(t - timedelta(hours=8))
    if review_pages and not backfill:
        # An old quiet entry can't stand in for a prompt on fresh data.
        entries = [e for e in entries if not e.get("backfill")]
    for ch, method in ready:
        c = ch[-1]
        if method == "later":
            # The main search may have picked it up while we waited.
            now = seq.times[last + C2_LATER]
            x, y = line_through(ch)(now)
            projected = dict(c, x=x, y=y)
            if (already_tracked(projected, now, chains, main_link) or is_known(projected, now)
                    or followed(projected, now, pending)):
                continue
        if not moves([dict(k, t=datetime.fromisoformat(k["time"])) for k in ch]) or shortlisted(c, t, entries):
            continue
        if method and already_tracked(c, t, chains, main_link):
            continue
        if not method and any(m[-1]["time"] == c["time"] and
                            np.hypot(m[-1]["x"] - c["x"], m[-1]["y"] - c["y"]) <= SHORT_SEP_PX
                            for m in chains):
            continue  # the search's own chain: it decides
        px = round(lane_px(field, c["x"], c["y"], seq.shape[0]))
        flow = round(flow_off(field, c, seq.shape[0]))
        if not pageworthy(c, sun_xy, px, flow) or px > SHORTLIST_LANE_PX or flow > review_flow(method):
            continue
        if is_known(c, t) or followed(c, t, pending):
            continue
        earlier = None
        if method == "earlier":
            if not in_lane(field, c["x"], c["y"], c["vx"], c["vy"], FRAME_ROWS):
                continue
            earlier = earlier_stack(seq, ch)
            if earlier is None:
                continue
        why = None
        checks_ok = True
        # Reject a streak on cached maps before loading yesterday's
        # exposures. Both vetoes must still run for a review.
        for check in (line_stack, same_as_yesterday):
            try:
                why = check(seq, last, c["x"], c["y"], c["vx"], c["vy"])
            except Exception as e:  # still list it, but don't ask for early review
                checks_ok = False
                if review_pages:
                    print(f"{t:%H:%M} shortlist {check.__name__} failed: {e}", file=sys.stderr)
                why = None
            if why:
                break
        line = line_score(seq, last, c) if LINE_GATE and not why else None
        if why or (line is not None and line > LINE_SCORE):
            continue
        name = f"{t:%Y%m%dT%H%M}_{c['x']:.0f}_{c['y']:.0f}"
        off, _ = sunward(c, sun_xy)
        entry = {"name": name, "kind": "shortlist", "review": False, "method": method,
                 "first": ch[0]["time"], "last": c["time"], "x": c["x"], "y": c["y"], "vx": c["vx"], "vy": c["vy"],
                 "score": max(k["score"] for k in ch), "windows": len(ch), "lane_px": px, "flow_deg": flow,
                 "heading_deg": round(off), "line_score": line, "gif": None,
                 "report": [] if method else form_lines(ch), "track": ch}
        if backfill:
            entry["backfill"] = True
        elif review_pages and checks_ok and (not LINE_GATE or line is not None):
            try:
                entry["review"] = check_shortlist(entry, seq, last, field, pending, reps, earlier)
            except Exception as e:  # keep the entry for inspection if a check failed
                print(f"{t:%H:%M} review check failed: {e}", file=sys.stderr)
        if method and not entry["review"]:
            continue
        (LIVE / "shortlist").mkdir(exist_ok=True)
        try:
            animation(seq, ch, LIVE / "shortlist" / f"{name}.gif", review=entry["review"], method=method)
            entry["gif"] = f"shortlist/{name}.gif"
        except Exception as e:  # no picture, still listed
            print(f"{t:%H:%M} shortlist animation: {e}", file=sys.stderr)
        entry["decided_utc"] = datetime.now(timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds")
        with open(LIVE / "shortlist.jsonl", "a") as fh:
            fh.write(json.dumps(entry) + "\n")
        entries.append(entry)
        if entry["review"]:
            path = LIVE / "shortlist" / f"{name}.json"
            path.write_text(json.dumps(entry, indent=1))
            print(f"REVIEW {path} (shortlist, stack z {entry['stack']['z']})", flush=True)
            dispatch(notify, path)
        span = "8 frames + 4 earlier" if method == "earlier" else f"{len(ch)} windows {ch[0]['time'][11:16]}-{t:%H:%M}"
        print(f"SHORTLIST {name}: {span} at ({c['x']:.0f},{c['y']:.0f}) "
              f"moving ({c['vx']:+.1f},{c['vy']:+.1f}), best {entry['score']:.1f}, lane {px} px, flow {flow} deg",
              file=sys.stderr)


def shortlist_status(now, reps, following=()):
    """Retire prompts after a report or a promotion to a main-search
    comet card. Keep the original decision and its timing in the log."""
    promoted = [(f, datetime.fromisoformat(f["last_seen"])) for f in following
                if f.get("report_paged") or f["stage"] == "confirmed"
                or (f.get("report") or {}).get("how") in ("position", "orbit", "sky")]
    rows = []
    for entry in read_shortlist(now - SHORTLIST_SHOW):
        track = entry.pop("track", None)
        if entry.get("review") and any(shortlisted(f, t, [entry]) for f, t in promoted):
            entry["upgraded"] = True
        if entry.get("review") and track and reps:
            checked = entry.get("reports_checked_utc", entry["decided_utc"])
            newer = [r for r in reps if not entry.get("reports_checked")
                     or r["posted_utc"][:19] >= checked[:19]]
            if newer:
                match = reported_by(track, datetime.fromisoformat(entry["last"]), newer)
                if match:
                    entry["known"] = dict(match, url=report_url(match["id"]))
        rows.append(entry)
    return rows


def write_status(chains, pending, t, reps=None, waiting=None, notify=None):
    p = LIVE / "log.jsonl"
    lines = open(p).readlines() if p.exists() else []
    recent = [json.loads(ln) for ln in lines[-STATUS_RECENT:]]
    recent.reverse()
    log = []
    for ln in lines:
        try:
            log.append(json.loads(ln))
        except ValueError:
            continue

    s = status(chains, pending, t, recent, datetime.now(timezone.utc).replace(tzinfo=None),
               rendered=pictures, files_of=alert_files, reps=reps, waiting=waiting, firsts=first_finds(log))
    s["notify"] = notify
    s["shortlist"] = shortlist_status(datetime.now(timezone.utc).replace(tzinfo=None), reps, s["following"])
    for entry in s["shortlist"] + s["following"] + s["recent"]:
        if entry.get("review") and entry.get("gif"):
            blink = Path(entry["gif"]).with_suffix(".html")
            if (LIVE / blink).is_file():
                entry["blink"] = str(blink)
    tmp = LIVE / "status.json.tmp"
    tmp.write_text(json.dumps(s, indent=1))
    tmp.replace(LIVE / "status.json")


def open_tracks(chains):
    """The open-tracks part of the per-window log line: how many chains
    are open and, if any, how long the longest is and where it was last
    seen, so one object persisting reads differently from blips."""
    if not chains:
        return "0 open tracks"
    longest = max(chains, key=len)
    return (f"{len(chains)} open tracks (longest {len(longest)} windows, "
            f"at {longest[-1]['x']:.0f},{longest[-1]['y']:.0f})")


# A gap longer than this in the frames makes the background stale: a
# search after it waits until the background and its window are built
# from frames after the gap. The background already spans BG_FRAMES
# frames (3-4 h), so a shorter gap adds little staleness; the feed
# outages of 2026-10-26 (LASCO: 3.5-5 h) left 3-4 h old frames in the
# background of the first windows after them, and both of LASCO's alerts
# that morning (C2 07:00, C3 09:42) were residue of that.
BG_MAX_GAP = timedelta(hours=2)

# How late a frame can land and still be searched. NASA's lastimage feed
# sends LASCO frames in late batches most days: over 2026-11-09..14 a
# tenth of C2's and C3's frames landed more than 3.4 h after they were
# taken, the latest 5.4 h after. The watcher loaded the frames of the last
# history + 2 h only, and a window needs BG_FRAMES + BG_SKIP + n frames
# before it, so a window landing more than about 4.2 h late (C2) was
# never searched, five C2 and C3 frames in a hundred: C2's frames of
# 03:24-04:48 on 11-14 landed at 08:41 and the search began at 05:00.
# (The known comet Kracht reported entering C2 at 03:13-04:29 was in
# them, but it isn't in the significance maps either: 0.4 at its points
# over 12 frames, scripts/report-stack.py, and a replay with the frames
# searched chained nothing on its path.) The follow-up skips a frame older
# than what it has measured, so a late one can't count as a miss.
LATE = timedelta(hours=6)


# NASA sends LASCO's frames out of order after a hole in its feed: the
# newest first, the frames missing from the hole 13-45 minutes later in a
# burst (C2 2026-12-13: 19:12 landed 19:16, 16:36-18:12 at 19:42, 18:24-18:48
# at 19:50; C3 12-13: 00:30-00:54 landed 00:38-01:03, 12-12 22:06-12-13
# 00:18 at 01:21-01:24). A window searched before the frames ahead of it
# ends every chain the search holds (they can't link across the hole) and
# drops every unconfirmed follow-up as not seen across it, and the frames
# that then fill the hole are searched with none of them: C2 and C3
# searched a window after a newer one 5 and 11 times on 12-13 alone, and
# the C2 track of 17:24-18:12 on the Kreutz lane, alerted at 17:48 and held
# five windows, was dropped at 19:46 as "not seen for 1.2 h (a gap in the
# feed)" with the frames that held it on disk. So on LASCO a window more
# than HOLE after the last one searched waits until its frame has been on
# disk INSTRUMENT.backfill_hold_min minutes (90 on LASCO), or the frames before it
# come. Of the C2 and C3 frames of 2026-10-24..12-13 that landed behind a newer
# one (some 1800 a camera, near 40%), 69-75% landed within 60 minutes of the
# first frame past the hole, 86-89% within 75 and 90-91% within 90; Ruan's comet
# of 11-01, its frames 61 minutes behind, was dropped at 23:36 with a 60-minute
# hold and followed in order with 90.
HOLE = CADENCE * (MAX_MISSING + 1.5)
BACKFILL_HOLD = timedelta(minutes=INSTRUMENT.backfill_hold_min)


def held_back(times, landed, todo, latest, now, hold=None):
    """The windows of `todo` (indices into times, in order) to search now,
    and a note when the rest wait for a hole before them to fill: a window
    with a hole in the frames on disk between it and the last one searched
    (`latest`), a gap of more than HOLE, whose frame landed less than `hold`
    ago. The frames on disk count, searched or not: after a long gap the
    first 21 can't be searched (their background needs a run that long), and
    taking them for a hole held C2 2026-12-15 an hour and a half on its 20:48
    window with every frame from 19:12 on disk. Windows before `latest` (a
    hole filling) go ahead."""
    hold = BACKFILL_HOLD if hold is None else hold
    if not hold or latest is None:
        return list(todo), None
    out: list[int] = []
    for i in todo:
        t = times[i]
        if t > latest:
            prev = max([latest] + [u for u in times[:i] if latest <= u < t])
            if t - prev > HOLE and now - landed[i] < hold:
                return out, (f"holding the {t:%H:%M} window for the frames before it (none since {prev:%H:%M}), "
                             f"until {landed[i] + hold:%H:%M} UTC at the latest")
        out.append(i)
    return out, None


def run_starts(times):
    """For each frame, the index of the first frame of its run: the frames
    since the last gap longer than BG_MAX_GAP."""
    out, start = [], 0
    for i, t in enumerate(times):
        if i and t - times[i - 1] > BG_MAX_GAP:
            start = i
        out.append(start)
    return out


def main(*, replay=False, mirrored=False):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--threshold", type=float, default=5.5)
    ap.add_argument("--link", type=int, default=3)
    ap.add_argument("--link-miss", type=int, default=0, metavar="K",
                    help="a chain the search doesn't extend survives K windows and links across them (default 0)")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--notify", help="command run with the alert .json path as argument")
    ap.add_argument("--orbit-threshold", type=float, metavar="T",
                    help="also run the orbit-constrained search (orbitsearch.py) at threshold T")
    ap.add_argument("--orbit-long", type=orbit_long, metavar="N:T",
                    help="also run the orbit search over N-frame windows at threshold T (e.g. 16:7.0)")
    ap.add_argument("--shortlist", type=shortlist_arg, metavar="T:L",
                    help="also search the lane at threshold T and list chains of L windows that move like "
                         "a sungrazer (e.g. 5.0:4)")
    ap.add_argument("--review-pages", action="store_true",
                    help="select promising CCOR-2 or four-frame C2 tracks for REVIEW with a GIF via --notify")
    ap.add_argument("--short", type=orbit_long, metavar="N:T",
                    help="also run the full search over N-frame windows at threshold T (e.g. 4:7.0)")
    ap.add_argument("--off-lane", type=orbit_long, metavar="N:T",
                    help="also search the rest of the annulus, in any direction, over N-frame windows "
                         "at threshold T (e.g. 8:7.0)")
    ap.add_argument("--orbit-pages", action="store_true",
                    help="page tracks found only by the orbit search at the candidate stage too")
    ap.add_argument("--render", action="store_true",
                    help="on confirmation, run kreutz.render and kreutz.style for it in the background")
    ap.add_argument("--keep-days", type=int, metavar="N",
                    help="delete frames and significance maps more than N days old (N >= 1); "
                         "the frames directory is kreutz.fetch's too, so this deletes archive frames")
    args = ap.parse_args()
    if replay and (args.notify or args.render or args.keep_days is not None):
        ap.error("replays cannot notify, render or prune")
    c2_review = args.review_pages and INSTRUMENT.key == "c2" and args.n == 4
    cc_review = args.review_pages and INSTRUMENT.key == "ccor2"
    if args.review_pages and not (cc_review or c2_review):
        ap.error("--review-pages is calibrated for CCOR-2 and LASCO C2 with --n 4")
    # The watcher works on the last 14-19 h of frames and sync() re-downloads
    # anything missing from that span, so a day is the floor.
    if args.keep_days is not None and args.keep_days < 1:
        ap.error("--keep-days must be at least 1")
    (LIVE / "alerts").mkdir(parents=True, exist_ok=True)
    (LIVE / "log.jsonl").touch()  # so a tail -f has something to follow before anything fires
    page.write()  # the one status page over every instrument, data/index.html
    longest = max(args.n, args.orbit_long[0] if args.orbit_long else 0,
                  12 if args.review_pages and args.shortlist and args.n == 8 else 0)
    cache = WindowCache(longest) if cc_review else None
    history = CADENCE * (BG_FRAMES + BG_SKIP + STAR_FRAMES + longest + args.link)
    recent = history + timedelta(hours=2)  # the frames a window now needs, and some
    span = recent + LATE  # the frames loaded, and the windows remembered as searched
    # done: windows searched; chains: open tracks, as in evaluate.tracks;
    # pending: alerted objects still being followed. Resumed from the last
    # save when it's recent enough to matter.
    started = datetime.now(timezone.utc).replace(tzinfo=None)
    shortlist = None
    if args.shortlist or c2_review:
        settings = [args.n, args.threshold, args.link_miss, *(args.shortlist or ())]
        shortlist = {"settings": settings, "chains": [], "orbit": []}
        if c2_review:
            shortlist["c2"] = []
    done, chains, pending = load_state(started, span, shortlist=shortlist)
    if done:
        print(f"resumed: {len(done)} windows searched through {max(done):%Y-%m-%d %H:%M}, "
              f"{len(chains)} open tracks, {len(pending)} follow-ups", file=sys.stderr)
    # Windows before this are left alone: what the saved state doesn't
    # cover was searched or given up on before (a state saved with a
    # shorter span; LATE more of them would be searched again, out of
    # order, alerts and all), and a clean start searches what it did
    # before LATE. A late window is newer than that.
    floor = min(done) if done else started - recent

    def checkpoint(t):
        try:
            save_state(done, chains, pending, span, shortlist=shortlist)
        except Exception as e:  # disk trouble must not take the watcher down
            print(f"{t:%H:%M} state error: {e}", file=sys.stderr)
    field = None  # the Kreutz lane, built once a frame shape is known
    pruned = None  # when prune last ran
    reps, reps_at = None, None  # Sungrazer's latest reports, for the status page's matches
    last_waiting = None  # the last "waiting after a data gap" note said
    last_holding = None  # the last "holding for the frames before it" note said
    for now, paths in frame_polls(span, mirrored=cc_review and (not replay or mirrored)):
        if not paths or frame_time(paths[-1]) < now - recent:  # dry longer than the window (LASCO, 2026-11-04)
            if last_waiting != "dry":
                print(f"{now:%Y-%m-%d %H:%M}: no frames since {now - recent:%m-%d %H:%M}, "
                      f"waiting for the feed", flush=True)
                last_waiting = "dry"
            continue
        seq = Sequence(paths, cache=cache)
        sun_xy = seq.rc_to_report(*seq.sun_rc())  # report coords, for pageworthy
        if field is None or INSTRUMENT.season_days:
            field = lane_field(now) if seq.shape == (FRAME_ROWS, FRAME_COLS) else build_field(seq.shape, when=now)
        need_before = BG_FRAMES + BG_SKIP + args.n
        starts = run_starts(seq.times)
        todo = [i for i, t in enumerate(seq.times) if t not in done and t >= floor and i - starts[i] >= need_before]
        # After a gap in the feed a search waits for need_before frames
        # since the gap, so the background it subtracts is built from
        # frames after it: say so, and keep the status page fresh
        # meanwhile, instead of going silent like a stalled watcher.
        last = len(seq.times) - 1
        need = need_before - (last - starts[last]) if seq.times else 0
        if not todo and seq.times and seq.times[-1] not in done and need > 0:
            waiting = (f"waiting for {need} more frame{'s' if need != 1 else ''} after a data gap: a search "
                       f"needs {need_before} in a row before its window, {last - starts[last] + 1} on hand "
                       f"since {seq.times[starts[last]]:%m-%d %H:%M}")
            if waiting != last_waiting:
                print(f"{seq.times[-1]:%Y-%m-%d %H:%M}: {waiting}", file=sys.stderr)
                try:
                    write_status(chains, pending, seq.times[-1], reps, waiting=waiting, notify=bool(args.notify))
                except Exception as e:
                    print(f"status error: {e}", file=sys.stderr)
                last_waiting = waiting
        else:
            last_waiting = None
        if todo and BACKFILL_HOLD:
            landed = {i: datetime.fromtimestamp(Path(seq.paths[i]).stat().st_mtime, timezone.utc).replace(tzinfo=None)
                      for i in todo}
            todo, holding = held_back(seq.times, landed, todo, max(done) if done else None, now)
            if holding and holding != last_holding:
                print(f"{seq.times[-1]:%Y-%m-%d %H:%M}: {holding}", file=sys.stderr)
                try:
                    write_status(chains, pending, seq.times[-1], reps, waiting=holding, notify=bool(args.notify))
                except Exception as e:
                    print(f"status error: {e}", file=sys.stderr)
            last_holding = holding
        for last in todo:
            t = seq.times[last]
            try:
                if args.shortlist:
                    primary, faint = search_levels(seq, last, args.n, (args.threshold, args.shortlist[0]))
                else:
                    primary = search(seq, last, args.n, args.threshold)
                cands = [asdict(c) for c in primary
                         if consistent(c.per_frame) and np.hypot(c.vx, c.vy) >= LIVE_SPEED_MIN]
            except (ValueError, OSError) as e:
                # OSError: a frame that can't be read (a cut-short download
                # the size check missed) skips the window, not the watcher
                print(f"{t:%Y-%m-%d %H:%M}: skipped ({e})", file=sys.stderr)
                done.add(t)
                # The frame came even if the window can't be searched: the
                # follow-up measures alerted objects in it. It used to wait
                # for the search, so the frames after a gap counted as
                # misses: CCOR-2 lacked 20:00-20:45 on 2026-11-12 and the
                # next searchable window was 22:30, 11 frames after Ruan's
                # comet was last measured, one short of dropping it.
                try:
                    pending = follow_up(seq, last, pending, args.notify, args.render, chains, field, reps=reps)
                except Exception as e2:  # a follow-up must never take the watcher down
                    print(f"{t:%H:%M} follow-up error: {e2}", file=sys.stderr)
                checkpoint(t)
                # say so on the status page too: a run of skipped windows
                # (CCOR-2 missing two frames, 2026-10-29 15:45-17:30) left
                # it looking like a stalled watcher
                try:
                    write_status(chains, pending, t, reps, waiting=f"skipped the {t:%H:%M} window: {e}",
                                 notify=bool(args.notify))
                except Exception as e2:
                    print(f"status error: {e2}", file=sys.stderr)
                continue
            window_thr = cfar_threshold(cands, args.threshold)  # the shortlist takes the window's verdict too
            later = []
            if shortlist is not None and c2_review:
                try:
                    later = c2_later_tracks(shortlist["c2"], cands, window_thr, seq.times, last)
                except Exception as e:
                    print(f"{t:%H:%M} C2 review search failed: {e}", file=sys.stderr)
            cands = cfar(cands, args.threshold, t)
            if args.short:
                try:
                    extra = [dict(asdict(c), found_by="short")
                             for c in search(seq, last, *args.short)
                             if consistent(c.per_frame) and np.hypot(c.vx, c.vy) >= LIVE_SPEED_MIN]
                except (ValueError, OSError):  # a gap or an unreadable frame within the short window
                    extra = []
                extra = cfar(extra, args.short[1], t, f"n{args.short[0]} ")
                cands += [c for c in extra
                          if all(np.hypot(c["x"] - o["x"], c["y"] - o["y"]) > SHORT_SEP_PX for o in cands)]
            if args.off_lane:
                try:
                    extra = [dict(asdict(c), found_by="off-lane")
                             for c in search(seq, last, args.off_lane[0], args.off_lane[1], off_lane=True)
                             if consistent(c.per_frame) and np.hypot(c.vx, c.vy) >= LIVE_SPEED_MIN]
                except (ValueError, OSError):  # a gap or an unreadable frame within its window
                    extra = []
                # (where the pass takes in the sector too, what the lane's pass has already is the lane's)
                extra = [c for c in extra
                         if all(np.hypot(c["x"] - o["x"], c["y"] - o["y"]) > SHORT_SEP_PX for o in cands)]
                cands += cfar(extra, args.off_lane[1], t, "off-lane ")  # its own disturbed windows, not the lane's
            passes = [(args.n, args.orbit_threshold, "orbit ")] if args.orbit_threshold is not None else []
            if args.orbit_long:
                passes.append((*args.orbit_long, f"orbit{args.orbit_long[0]} "))
            for n, thr, what in passes:
                try:
                    extra = [dict(asdict(c), found_by="orbit")
                             for c in orbit_search(seq, last, n, thr)
                             if consistent(c.per_frame) and np.hypot(c.vx, c.vy) >= LIVE_SPEED_MIN]
                except ValueError:  # a gap within the longer window
                    extra = []
                extra = cfar(extra, thr, t, what)
                cands += [c for c in extra
                          if all(np.hypot(c["x"] - o["x"], c["y"] - o["y"]) > ORBIT_SEP_PX for o in cands)]
            for c in cands:
                c["time"] = t.isoformat()
            # link onto open chains
            grown, used, kept = [], set(), []
            for ch in chains:
                prev = ch[-1]
                steps = (t - datetime.fromisoformat(prev["time"])) / FRAME
                if not 1 <= round(steps) <= 1 + MAX_MISSING + args.link_miss:
                    continue
                for k, c in enumerate(cands):
                    if k not in used and links(prev, c, steps) is not None:
                        used.add(k)
                        grown.append(ch + [c])
                        break
                else:
                    if round(steps) <= args.link_miss:
                        kept.append(ch)  # not seen this window: --link-miss carries it to the next
            chains = grown + kept + [[c] for k, c in enumerate(cands) if k not in used]
            done.add(t)
            print(f"{t:%Y-%m-%d %H:%M}: {len(cands)} candidates, {open_tracks(chains)}", file=sys.stderr)
            # The latest reports first, so a confirmation this window is
            # filed and announced under the report that fits it, not as
            # unreported because the report arrived since the alert.
            try:
                checked = datetime.now(timezone.utc).replace(tzinfo=None)
                # A review stays prominent for an hour. Refresh its report
                # matches on new exposures while it's still actionable.
                refresh = STATUS_REPORTS_EVERY
                if args.review_pages and any(e.get("review") for e in read_shortlist(checked - REVIEW_WINDOW)):
                    refresh = FRAME
                if reps_at is None or checked - reps_at >= refresh:
                    latest = latest_reports()
                    if latest is not None:
                        reps = latest
                    reps_at = datetime.now(timezone.utc).replace(tzinfo=None)
                recheck(pending, t, reps)
            except Exception as e:
                print(f"{t:%H:%M} reports error: {e}", file=sys.stderr)
            try:
                pending = follow_up(seq, last, pending, args.notify, args.render, chains, field, reps=reps)
            except Exception as e:  # a follow-up must never take the watcher down
                print(f"{t:%H:%M} follow-up error: {e}", file=sys.stderr)
            for ch in chains:
                if ch[-1]["time"] != t.isoformat():
                    continue  # carried over a missed window (--link-miss): decided when it last grew
                revived = revivable(ch[-1], t) if len(ch) == REVIVE else None
                off_lane = off_lane_track(ch)
                if (len(ch) == (OFF_LANE_LINK if off_lane else args.link) and not is_known(ch[-1], t) or revived) \
                        and not followed(ch[-1], t, pending) \
                        and moves([dict(c, t=datetime.fromisoformat(c["time"])) for c in ch]):
                    c = ch[-1]
                    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
                    m = follow(seq, last, c["x"], c["y"], c["vx"], c["vy"])
                    if m.is_star:
                        remember(c, f"auto: moves with the stars ({m.vx:+.2f},{m.vy:+.2f}) "
                                    f"vs drift ({m.star_vx:+.2f},{m.star_vy:+.2f})")
                        log("star", ch, now_utc)
                        print(f"{t:%H:%M} track at ({c['x']:.0f},{c['y']:.0f}) is a star", file=sys.stderr)
                        continue
                    why: str | None
                    if m.is_stationary:
                        why = f"stationary ({np.hypot(m.vx, m.vy):.2f} px/frame over {len(m.points)} frames)"
                        remember(c, f"auto: {why}")
                        log("stationary", ch, now_utc, note=why)
                        print(f"{t:%H:%M} track at ({c['x']:.0f},{c['y']:.0f}) is {why}", file=sys.stderr)
                        continue
                    # the raw-frame motion where there was enough to fit it, else the search's
                    if off_lane:
                        # no lane to hold it to: a planet (bright, steady, and
                        # straight enough to be confirmed), or too slow to be a comet
                        body = near_planet(c["x"], c["y"], t)
                        flow_out = outflow(ch, sun_xy)
                        if body or flow_out or np.hypot(m.vx, m.vy) < OFF_LANE_SPEED:
                            why = f"{body}, {PLANET_PX} px or less away" if body else flow_out if flow_out else \
                                f"slow off the lane ({np.hypot(m.vx, m.vy):.2f} px/frame over {len(m.points)} frames)"
                            remember(c, f"auto: {why}")
                            log("planet" if body else "outflow" if flow_out else "stationary", ch, now_utc, note=why)
                            print(f"{t:%H:%M} track at ({c['x']:.0f},{c['y']:.0f}) is {why}", file=sys.stderr)
                            continue
                        why = None
                    else:
                        why = off_flow(field, c["x"], c["y"], m.vx, m.vy, seq.shape[0])
                    if why and args.off_lane and INSTRUMENT.off_lane_whole:
                        # in the sector but not moving as the lane does: not a Kreutz
                        # comet, and from here an off-lane track, on its rules (where the
                        # off-lane pass covers the sector too, LASCO: on CCOR-1, replayed
                        # over 2026-12-14 06:00-15:00, the one track it kept so was a
                        # star on the masked corner at (327,1836), measured on 7 frames
                        # and bound to be confirmed and paged)
                        c["off_flow"] = why
                        print(f"{t:%H:%M} track at ({c['x']:.0f},{c['y']:.0f}) is {why}: "
                              f"kept as an off-lane track, to alert at {OFF_LANE_LINK} windows", file=sys.stderr)
                        continue
                    if why:
                        remember(c, f"auto: {why}")
                        log("off-lane", ch, now_utc, note=why)
                        print(f"{t:%H:%M} track at ({c['x']:.0f},{c['y']:.0f}) is {why}", file=sys.stderr)
                        continue
                    # what the significance maps say: the same thing was here
                    # at this time yesterday (a stray-light ghost), or it's a
                    # line rather than a point, in its brightest frame or in
                    # its own stack (CCOR-2's radial striping)
                    vetoed = False
                    checks_ok = True
                    checks = [("ghost", same_as_yesterday)] + ([("line", line_like)] if INSTRUMENT.line_like else []) \
                        + [("line", line_stack)]
                    for kind, check in checks:
                        try:
                            why = check(seq, last, c["x"], c["y"], c["vx"], c["vy"])
                        except Exception as e:  # a check that can't run mustn't hold up an alert
                            print(f"{t:%H:%M} {kind} check failed: {e}", file=sys.stderr)
                            checks_ok = False
                            why = None
                        if why:
                            remember(c, f"auto: {why}")
                            log(kind, ch, now_utc, note=why)
                            print(f"{t:%H:%M} track at ({c['x']:.0f},{c['y']:.0f}) is {why}", file=sys.stderr)
                            vetoed = True
                            break
                    if vetoed:
                        continue
                    fresh = latest_reports()
                    if fresh is not None:
                        reps = fresh
                    reps_at = datetime.now(timezone.utc).replace(tzinfo=None)
                    known_rep = reported_by(ch, t, reps) if reps else None
                    if not known_rep and SIGHTINGS:
                        try:
                            known_rep = sighted(ch)
                        except Exception as e:  # a check that can't run mustn't hold up an alert
                            print(f"{t:%H:%M} sightings check failed: {e}", file=sys.stderr)
                    others = unclaimed(other_instruments(ch, reps), pending)
                    # A lane track while another coronagraph has a Kreutz comet
                    # in view: the same object. Not the other CCOR's, though:
                    # reported_by has tested those by orbit, and no match there
                    # means a different comet, which mustn't go unpaged.
                    by_time = [o for o in others if o["telescope"] not in {i.telescope for i in OTHER_CCOR}
                               and still_arriving(o, datetime.fromisoformat(ch[0]["time"]))]
                    # Known or not, the track gets an alert file, a vetting
                    # animation and a follow-up, so a reported comet is
                    # measured and pictured like any other; only the log
                    # kind and the notification differ.
                    stem = LIVE / "alerts" / f"{t:%Y%m%dT%H%M}_{c['x']:.0f}_{c['y']:.0f}"
                    px = round(lane_px(field, c["x"], c["y"], seq.shape[0]))
                    flow = round(flow_off(field, c, seq.shape[0]))
                    gate = page_gate(px, flow)
                    off, speed = sunward(c, sun_xy)
                    paged = pageworthy(c, sun_xy, px, flow)
                    motion_ok = paged  # heading and speed alone, before the escape, orbit and line holds
                    try:
                        ratio = escape_ratio(ch)
                    except Exception as e:  # a check that can't run mustn't hold up an alert
                        print(f"{t:%H:%M} escape check failed: {e}", file=sys.stderr)
                        checks_ok = False
                        ratio = None
                    too_fast = ratio is not None and ratio > ESCAPE_MARGIN
                    if too_fast:
                        paged = False
                    found_by = "orbit" if all(k.get("found_by") == "orbit" for k in ch) else "off-lane" if off_lane else None
                    # off the lane nothing says a candidate is a comet but lasting: its page waits for the confirmation
                    held = found_by == "off-lane" or (found_by and paged and not args.orbit_pages)
                    # the orbit search's own tracks are on a Kreutz orbit already
                    rms = orbit_rms(ch) if ORBIT_GATE and paged and not found_by else None
                    off_orbit = rms is not None and rms > OFF_ORBIT_RMS
                    line = line_score(seq, last, c) if LINE_GATE and paged and not held else None
                    on_line = line is not None and line > LINE_SCORE
                    if held or off_orbit or on_line:
                        paged = False
                    # The lane match is for a track that would page: a track a gate
                    # holds isn't a comet by our own account, and naming it somebody's
                    # comet misleads (the CCOR-2 streak of 2026-11-11 16:15, a line
                    # through it, was filed as Ruan's C3 comet of that afternoon).
                    if not known_rep and paged and by_time and in_lane(field, c["x"], c["y"], c["vx"], c["vy"], seq.shape[0]):
                        known_rep = dict(by_time[0], how="time+lane")
                    # what's measurable already, for the follow-up and the page's form block
                    pts = measure(seq, last, c["x"], c["y"], c["vx"], c["vy"], back=12, ahead=0)
                    # the stack along the track's line against offset copies:
                    # the page's verdict (stackcheck); carried on by the follow-up
                    st = track_stack(seq, ch)
                    if lifts_orbit_hold(off_orbit, motion_ok, held, on_line, st):
                        # the stack outranks the family template: no false CCOR alert of
                        # 2026-10-23..11-08 stacked to REAL_Z at the alert, and in November
                        # the template fits no comet (node pinned at the grid's edge,
                        # 1800-2900" for all four real CCOR-1 comets of 11-09..11-12, two of
                        # them at z 29 and 44 when they were held)
                        paged, off_orbit = True, False
                    page_kind = page_for(paged, known_rep, st)
                    prior = possible_return(ch, reps) if cc_review and not known_rep and not off_lane else None
                    review_px = None
                    if (cc_review and current_window(t, seq.times[-1])
                            and page_kind == "watching" and not others and checks_ok
                            and (not LINE_GATE or line is not None)
                            and for_review(field, c, px, flow, st) and not reviewed(c, t, revived)):
                        review_px = review_rms(review_path(ch, st))
                    review = review_px is not None and review_px <= REVIEW_RMS
                    try:
                        animation(seq, ch, stem.with_suffix(".gif"), review=review)
                    except Exception as e:
                        print(f"{t:%H:%M} animation failed: {e}", file=sys.stderr)
                    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
                    stem.with_suffix(".json").write_text(json.dumps(
                        {"track": ch, "decided_utc": now_utc.isoformat(timespec="seconds"),
                         "reports_checked": fresh is not None, "other_instruments": others,
                         "known": known_rep, "possible_return": prior,
                         "lane_px": px, "heading_deg": round(off), "flow_deg": flow,
                         "paged": paged, "page_gate": gate,
                         "found_by": found_by, "orbit_rms": rms, "off_orbit": off_orbit,
                         "line_score": line, "on_line": on_line, "revived": revived,
                         "escape_ratio": None if ratio is None else round(ratio, 2), "too_fast": too_fast,
                         "stack": st.summary() if st else None, "page": page_kind, "review": review,
                         "review_rms_px": round(review_px, 2) if review_px is not None and np.isfinite(review_px) else None,
                         "report": block(pts)[0] if len(pts) >= 3 else form_lines(ch)},
                        indent=1))
                    quiet = None if paged else "off the Kreutz lane, not paged until it's confirmed" if found_by == "off-lane" \
                        else "found by the orbit search only, not paged" if held \
                        else f"crosses the sky at {ratio:.1f} times the escape speed at its distance from the Sun, not paged" if too_fast \
                        else f"fits no Kreutz orbit ({rms}\"), not paged" if off_orbit \
                        else f"a line runs through it ({line:.1f}), not paged" if on_line \
                        else f"{px} px off the Kreutz lane at {speed:.1f} px/frame, not paged" if gate == "lane" \
                        else f"{flow} deg off the Kreutz lane's flow at {speed:.1f} px/frame, not paged" if gate == "flow" \
                        else f"{off:.0f} deg off sunward at {speed:.1f} px/frame, not paged"
                    if known_rep:
                        remember(c, f"reported: {who(known_rep)}")
                        log("reported", ch, now_utc, report=who(known_rep), how=known_rep["how"],
                            known=known_rep, others=others, alert=str(stem.with_suffix(".json")))
                        print(f"{t:%H:%M} track at ({c['x']:.0f},{c['y']:.0f}) "
                              f"already reported ({who(known_rep)}, by {known_rep['how']})", file=sys.stderr)
                    else:
                        remember(c, f"alert: {stem.name}")
                        log("alert", ch, now_utc, alert=str(stem.with_suffix(".json")),
                            reports_checked=fresh is not None, others=others, lane_px=px,
                            heading_deg=round(off), flow_deg=flow, page_gate=gate, paged=paged, note=quiet,
                            page=page_kind, review=review, possible_return=prior)
                        hint = f"; {len(others)} Kreutz report(s) from other instruments in the last day" \
                            if others else ""
                        if revived:
                            hint += f"; back after {', '.join(revived)} faded: the search has held it {len(ch)} windows"
                        if prior:
                            hint += f"; check earlier report {prior['id']} (trial RMS {prior['rms_px']} px)"
                        print(f"ALERT {stem}{' (' + quiet + ')' if quiet else ''}{hint}", flush=True)
                        if review:
                            print(f"REVIEW {stem} (watching, stack z {st.z_at():.1f})", flush=True)
                    # follow it for a confirmed notification, and carry its stack
                    pending.append({"alert": str(stem.with_suffix(".json")), "track": ch, "others": others,
                                    "known": known_rep, "possible_return": prior,
                                    "points": pts, "t": t, "x": c["x"], "y": c["y"],
                                    "vx": c["vx"], "vy": c["vy"], "misses": 0, "lane_px": px,
                                    "heading_deg": round(off), "flow_deg": flow, "paged": paged,
                                    "found_by": found_by, "page_gate": gate,
                                    "orbit_rms": rms, "off_orbit": off_orbit, "line_score": line, "on_line": on_line,
                                    "escape_ratio": None if ratio is None else round(ratio, 2), "too_fast": too_fast,
                                    "decided_utc": now_utc.isoformat(timespec="seconds"),
                                    "stack": st.to_dict() if st else None, "report_paged": page_kind == "report",
                                    "review": review,
                                    "motion_ok": motion_ok, "held_why": quiet if not paged else None,
                                    # a revived alert's object has been held by the search already
                                    "held_windows": len(ch) if revived else 0})
                    dispatch(args.notify, stem.with_suffix(".json"))
            if later:
                try:
                    list_ready([(ch, "later") for ch in later], seq, last - C2_LATER, chains, pending,
                               field, sun_xy, True, args.notify, reps, args.link)
                except Exception as e:
                    print(f"{t:%H:%M} C2 review failed: {e}", file=sys.stderr)
            if shortlist is not None and args.shortlist:
                disturbed = window_thr if window_thr > args.threshold else 0.0
                pairs = []
                if cc_review and args.orbit_threshold is not None:
                    try:
                        short_orbits = orbit_search(seq, last, REVIEW_ORBIT_N, REVIEW_ORBIT_MIN)
                        shortlist["orbit"], pairs = orbit_review_pairs(shortlist["orbit"], short_orbits, t, disturbed)
                    except ValueError:  # a gap in the frames
                        shortlist["orbit"] = []
                    except Exception as e:
                        print(f"{t:%H:%M} review orbit error: {e}", file=sys.stderr)
                try:
                    shortlist["chains"] = shortlist_window(
                        seq, last, t, faint, args.shortlist[0], args.shortlist[1], args.link_miss, shortlist["chains"],
                        chains, pending, field, sun_xy, disturbed, review_pages=cc_review,
                        notify=args.notify, reps=reps, orbit_pairs=pairs, main_link=args.link,
                        main_threshold=args.threshold)
                except Exception as e:  # the shortlist must never take the watcher down
                    print(f"{t:%H:%M} shortlist error: {e}", file=sys.stderr)
            try:
                write_status(chains, pending, t, reps, notify=bool(args.notify))
            except Exception as e:
                print(f"{t:%H:%M} status error: {e}", file=sys.stderr)
            checkpoint(t)
        if args.keep_days and (pruned is None or now - pruned >= PRUNE_EVERY):
            pruned = now
            try:
                gone = prune(args.keep_days, now)
                if gone:
                    print(f"{now:%H:%M} pruned {len(gone)} day directories older than "
                          f"{args.keep_days} d", file=sys.stderr)
            except Exception as e:  # disk trouble must not take the watcher down
                print(f"{now:%H:%M} prune error: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
