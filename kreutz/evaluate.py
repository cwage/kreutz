"""Score a run against Sungrazer reports: what we'd have found, and when.

    docker compose run --rm kreutz kreutz.evaluate /data/runs/n4/20250717T*.jsonl

Candidates from consecutive windows are linked into tracks: the same body
shows up one frame later where its velocity says it should be. A track
"fires" once it has been seen in LINK consecutive windows with every
window scoring at least the threshold, which is when we'd report it. With
4-frame windows, three linked windows span 6 frames (Sungrazer's minimum
is 5); on July 17 2025 that, with a 5.5 threshold, kept both confirmed
comets and cut unexplained tracks to ~13/day.

Each fired track is matched to reports (any report with points that day,
confirmed or not, so a real-but-unconfirmed comet isn't counted as a false
alarm), and for confirmed comets the lead is the reporter's posting time
minus when we could have posted: the track's last frame plus NOAA's
publication delay plus compute.
"""

import argparse
import json
import warnings
from collections import defaultdict
from datetime import datetime, time, timedelta

import numpy as np
from astropy.io import fits

from . import DATA
from .instrument import CURRENT as INSTRUMENT
from .reports import telescope_of
from .search import MAX_MISSING

FRAME = INSTRUMENT.cadence
# Sun center in report coords, where the frames' helioprojective WCS puts
# it (frames.sun_pixel: 40 px from the WCS reference pixel, and the same
# in every frame); plenty for a radius cut on stored candidates, since the
# search itself uses each frame's WCS.
SUN_XY = INSTRUMENT.sun_xy
# NOAA publishes each real-time frame 12-19 min after it's taken (measured
# on the SWPC feed); one more minute covers our search.
PUBLISH_DELAY = timedelta(minutes=16)
LINK_PX = 3.0       # predicted vs found position, one frame on
LINK_DV = 1.0       # velocity change between windows, px/frame
# C2's four-frame windows measure a comet's motion to 1-2 px/frame, and
# LINK_DV broke the track of Ruan's comet of 2026-11-01 into pieces while it
# was the best candidate in the field from 23:00 to 00:00 (scores 7.1-8.0,
# motion read (-5,-9.5), (-5.5,-11.5), (-6.5,-13.5), (-5.5,-11.5)). Loosened
# for every pair, to 2 px/frame, C2's alerts that pass the page gates nearly
# triple (2026-11-06..13: 9 to 26) for no comet; loosened only for pairs of
# strong candidates (INSTRUMENT.link_strong), replayed over C2's candidates
# of 2026-10-24..12-11 (scripts/link-replay.py over a fresh kreutz.run --n 4):
#   rule                         comets of 31   alerts past the gates
#   LINK_PX 3, LINK_DV 1 alone        15              65
#   pairs 7+ within 4 px, 2.0         15              72
#   pairs 7+ within 5 px, 2.5         16              74
#   pairs 7.5+ within 5 px, 2.5       15              67
#   pairs 6.5+ within 5 px, 2.5       17             112
# 7+/5/2.5 alerts on Ruan's comet at 23:24, 13 hours before his report was
# posted, and on four more 12 to 60 minutes sooner. Other instruments keep
# LINK_PX and LINK_DV for every pair (not measured there).
LINK_STRONG = INSTRUMENT.link_strong


def links(prev, c, steps):
    """How far c misses prev's prediction `steps` frames on, if the two may
    link (LINK_PX and LINK_DV, or LINK_STRONG's for a pair of strong
    candidates); None if they may not."""
    px, dv = LINK_PX, LINK_DV
    if LINK_STRONG and min(prev["score"], c["score"]) >= LINK_STRONG[0]:
        px, dv = LINK_STRONG[1], LINK_STRONG[2]
    d = link_miss(prev, c, steps)
    if d <= px * steps and np.hypot(c["vx"] - prev["vx"], c["vy"] - prev["vy"]) <= dv:
        return d
    return None


def link_miss(prev, c, steps):
    """How far candidate c lies from where chain-end `prev` puts it `steps`
    frames on, moving at the mean of the two windows' velocities: a Kreutz
    comet speeds up, and predicting with the older window's velocity alone
    falls behind it (Scott Holdren's CCOR-2 comet of 2026-11-11: 23:45 at
    (1353,1855) moving (-3.5,-4.0), 00:00 at (1350,1848) moving (-3.5,-5.0),
    3.04 px from the old prediction against LINK_PX 3, 2.55 from this one;
    the chain broke and the alert waited another 45 minutes)."""
    vx, vy = (prev["vx"] + c["vx"]) / 2, (prev["vy"] + c["vy"]) / 2
    return float(np.hypot(c["x"] - (prev["x"] + vx * steps), c["y"] - (prev["y"] + vy * steps)))
MATCH_PX = 8.0      # track vs reported position at a reported time


def load(paths):
    """Candidates by window time, filtered as search() now filters them
    (so runs made before a filter was added still score consistently)."""
    from .search import EDGE_PX, R_MIN, SPEED_MIN, consistent
    by_time = defaultdict(list)
    seen = set()  # the same window searched twice (a day rerun in chunks) counts once
    for ln in (ln for p in paths for ln in open(p)):
        c = json.loads(ln)
        key = (c["time"], c["x"], c["y"], c["vx"], c["vy"])
        if key in seen:
            continue
        seen.add(key)
        if np.hypot(c["vx"], c["vy"]) < SPEED_MIN:
            continue
        if np.hypot(c["x"] - SUN_XY[0], c["y"] - SUN_XY[1]) < R_MIN:
            continue
        if not consistent(c["per_frame"]) or not EDGE_PX <= c["x"] <= INSTRUMENT.shape[1] - 1 - EDGE_PX \
                or not EDGE_PX <= c["y"] <= INSTRUMENT.shape[0] - 1 - EDGE_PX:
            continue
        c["t"] = datetime.fromisoformat(c["time"])
        by_time[c["t"]].append(c)
    return by_time


# A chain must actually travel: over its linked windows the found
# positions have to move at least this fraction of what the windows'
# velocity says (and a couple of pixels at least). Linking alone lets a
# stationary blip through when its claimed velocity is ~1 px/frame and the
# tolerance is 3 px (live alert 2026-10-06 08:30).
MOVE_FRAC = 0.5
MOVE_MIN_PX = 2.0


def moves(chain):
    a, b = chain[0], chain[-1]
    n = (b["t"] - a["t"]) / FRAME
    if n <= 0:
        return True
    moved = np.hypot(b["x"] - a["x"], b["y"] - a["y"])
    expect = np.hypot(b["vx"], b["vy"]) * n
    return moved >= max(MOVE_MIN_PX, MOVE_FRAC * expect)


# Constant false-alarm rate: a window's threshold is the base threshold or
# its CFAR_K-th highest candidate score, whichever is higher. A normal
# 8-frame window has ~4 candidates above 6 sigma; in eclipse season
# (Aug-Oct 2026) GOES-19 passes through Earth's shadow near 05 UTC, frames
# are disturbed by stray light from ~03:45 to 07:15, and the background and
# star models built from them stay contaminated for hours after, so
# windows at 07-08 UTC have ~50 candidates above 6 sigma: structured
# residue that stacks like a track. 80% of the archive's unexplained
# tracks fired there. With CFAR_K = 10 those windows need a much higher
# score, the rest are untouched, and all 47 known comets in the Aug-Oct
# 2026 archive are still found while unexplained tracks drop by 77%.
# July 2025 shows no such window; the rule only engages where it's needed.
CFAR_K = 10


def window_thresholds(by_time, threshold, k=CFAR_K):
    """{window time: threshold} per the CFAR rule."""
    out = {}
    for t, cands in by_time.items():
        s = sorted((c["score"] for c in cands), reverse=True)
        out[t] = max(threshold, s[k - 1]) if len(s) >= k else threshold
    return out


def tracks(by_time, threshold, link, miss=0):
    """Chains of candidates in consecutive windows, each >= its window's
    threshold (window_thresholds); with `miss` a chain survives that many
    windows without a candidate (live.py --link-miss)."""
    times = sorted(by_time)
    thr = window_thresholds(by_time, threshold)
    open_ = []  # chains still growing
    done = []
    for t in times:
        cands = [c for c in by_time[t] if c["score"] >= thr[t]]
        used = set()
        grown = []
        for ch in open_:
            last = ch[-1]
            # whole steps for which window this is (LASCO's frames are a
            # few seconds off the 12 minutes), the true ones to predict
            steps = (t - last["t"]) / FRAME
            if round(steps) < 1:
                continue  # an earlier skipped window; keep waiting
            if round(steps) > 1 + MAX_MISSING + miss:
                done.append(ch)
                continue
            # across a missing frame the prediction is two frames out
            best, bd = None, None
            for k, c in enumerate(cands):
                if k in used:
                    continue
                d = links(last, c, steps)
                if d is not None and (bd is None or d <= bd):
                    best, bd = k, d
            if best is None:
                if round(steps) <= miss:
                    grown.append(ch)  # not seen this window: carried to the next
                else:
                    done.append(ch)
            else:
                used.add(best)
                grown.append(ch + [cands[best]])
        open_ = grown + [[c] for k, c in enumerate(cands) if k not in used]
    done += open_
    return [ch for ch in done if len(ch) >= link and moves(ch[:link])]


# One reporter measures on SWPC's public CCOR-1 image rather than the L1b
# frame: that image is the frame derotated to solar north up (the header's
# PC matrix), scaled by SWPC_SCALE, with the Sun at SWPC_SUN. Fitted on
# all nine of his Aug-Sep 2026 Kreutz reports against our tracks of the
# same comets: 93 of 123 point pairs within 20 px (the rest are pairings
# with the wrong track), median residual 3 px. Converting needs the frame
# at the report time for its rotation; without it the report is skipped.
SWPC_CANVAS_REPORTERS = {"Bill Collins"}
SWPC_SCALE = 0.4726
SWPC_SUN = (604.9, 603.4)
_HDR = {}


def _header_at(t):
    from .frames import L1B
    key = f"{t:%Y%m%dT%H%M}"
    if key not in _HDR:
        fs = sorted((L1B / f"{t:%Y/%m/%d}").glob(INSTRUMENT.glob(f"{key}*")))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the files carry a BLANK on float data
            _HDR[key] = fits.getheader(fs[0], 1) if fs else None
    return _HDR[key]


def swpc_canvas_to_report(t, x, y):
    """A point measured on SWPC's derotated image -> report coordinates in
    the L1b frame at time t, or None without that frame."""
    h = _header_at(t)
    if h is None:
        return None
    west, north = (x - SWPC_SUN[0]) / SWPC_SCALE, -(y - SWPC_SUN[1]) / SWPC_SCALE
    pc = np.array([[h["PC1_1"], h["PC1_2"]], [h["PC2_1"], h["PC2_2"]]])
    dcol, drow = np.linalg.solve(pc, [west, north])
    col, row = h["CRPIX1"] - 1 + dcol, h["CRPIX2"] - 1 + drow
    return float(col), float(h["NAXIS2"] - 1 - row)


# Sungrazer's LASCO positions are measured on the picture as SOHO shows
# it: the spacecraft holds ecliptic north up (it flips by 180 degrees
# every few months, and the pictures have the flip taken out), so solar
# north stands up to 7.25 degrees off the vertical through the year, and
# lasco.load turns every frame by the whole of CROTA1 to put it upright.
# A reported point is ours turned about the Sun by CROTA1 less the
# nearest multiple of 180: -4.6 deg in late October 2026, -6.75 on
# 12-10, 50-60 px at the edge of C2. Seen three ways
# (scripts/roll-check.py): of the 2026-10-24..12-10 C2 reports that lie
# along a track of ours moving the same way, all 16 of the other
# reporters' (seven of them) are 31-55 px off it as given and 1-7 px
# converted, and our own 1 px off as given (C3: our own, 3 px); C3's
# Kreutz reports of 2024-26 lie 14-35 px from the Kreutz family's orbits
# projected for their day as given and 1-5 px converted (medians of six
# half-years, 676 reports; C2's 12-29 px and 7-27, the turn that fits
# best changing sign with the roll's each half-year); and our 11
# confirmed C2 comets head 6.6 deg (mean) off the flow of a lane made
# from earlier years' reports as given, 4.0 with them turned. This was
# first taken for the habit of a few reporters, listed by name, and
# their points were turned by all of CROTA1 from a frame's header:
# after the flip of 2026-11-23 that put them on the far side of the
# Sun, and no C2 comet was matched to a report from then to 12-10
# (the comets of 11-15 and 11-26, NEW USER's and Boonplod's, stood as
# unreported, and Yang's of 12-10 was paged as one). The lanes of C2 and
# C3 (lane-samples-c2.json, -c3.json) were made from the reports as
# given and are remade converted; the page gates replayed over the
# watchers' alerts (scripts/flow-gate-check.py) keep the same comets
# either way and the faded alerts to within four of 63 and 73.
#
# The roll needs no frame: CROTA1 less its flips is LASCO_ROLL_OFFSET
# less the position angle of the Sun's axis from ecliptic north, to 0.02
# deg over 2026-10-24..12-10 on both cameras (C2 +0.48..+0.50, C3
# -0.23..-0.25), so the reports of the years with no frames on disk
# convert too.
LASCO_ROLL_OFFSET = {"C2": 0.49, "C3": -0.24}
SOLAR_INCLINATION = 7.25  # deg, the Sun's equator to the ecliptic
SOLAR_NODE = 75.76        # deg, its ascending node at J2000, +1.397 deg a century
# Our own LASCO reports were read off the watcher's report lines, which
# were in our north-up frame until the lines were turned to the picture as
# SOHO shows it, like everyone's (own_report_xy): a report of ours posted
# before then is matched as given, 1 px (C2, 2026-11-22) and 3 px (C3,
# 11-08) from our tracks where it would read 52 and 31 px off converted.
LASCO_NORTH_UP_UNTIL = {"Chris Wage": "2026-12-13T00:00:00Z"}


def measures_rolled(r):
    """Was this LASCO report measured on the picture as SOHO shows it
    (everyone's, and our own since LASCO_NORTH_UP_UNTIL)?"""
    until = LASCO_NORTH_UP_UNTIL.get(r.get("reporter"))
    return until is None or r.get("posted_utc", "") >= until


def solar_north_from_ecliptic(t):
    """Position angle in degrees, anticlockwise on the sky, of the Sun's
    north pole from ecliptic north at datetime t, seen from near Earth."""
    d = (t - datetime(2000, 1, 1, 12)).total_seconds() / 86400
    g = np.radians(357.528 + 0.9856003 * d)
    lon = 280.460 + 0.9856474 * d + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g)  # the Sun's ecliptic longitude
    node = SOLAR_NODE + 1.397 * d / 36525
    return float(np.degrees(np.arctan(-np.tan(np.radians(SOLAR_INCLINATION)) * np.cos(np.radians(lon - node)))))


def lasco_roll(t, telescope=None):
    """CROTA1 at datetime t less the nearest multiple of 180, in degrees:
    how far the picture as SOHO shows it is turned from solar north up."""
    return LASCO_ROLL_OFFSET[telescope or INSTRUMENT.telescope] - solar_north_from_ecliptic(t)


# While SOHO is upside down the picture shown is the frame turned half
# round about its own middle, not about the Sun, which isn't at the
# middle: a reported point is then also off by twice the Sun's distance
# from the middle, (-2.6, +10.0) px on C2 and (+13.4, -42.0) on C3.
# Yang's C2 point of 2026-12-10 13:36, (170, 931), lies 11 px from our
# track turned by the roll alone and 1 px with this; Boonplod's of
# 2026-11-26, 10 px and 2. Which way up SOHO is comes from a frame's
# header where one is on disk within FLIP_NEAR of the time, and from
# SOHO_FLIPS otherwise (scripts/soho-flips.py reads it out of NASA's
# archive: the days from which it alternates, the first of them the
# first day looked at, SOHO upside down already).
SOHO_FLIPS = ("2023-12-25", "2024-03-19", "2024-06-18", "2024-09-17", "2024-12-13", "2025-03-11", "2025-06-06", "2025-09-09",
              "2025-12-03", "2026-02-28", "2026-05-28", "2026-08-28", "2026-11-23T12:00")
FLIP_NEAR = timedelta(days=2)
_FLIP = {}


def soho_flipped(t, inst=None):
    """Was SOHO upside down at datetime t?"""
    inst = inst or INSTRUMENT
    key = (inst.key, t.date())
    if key not in _FLIP:
        _FLIP[key] = None
        best = None
        for d in (t - timedelta(days=1), t, t + timedelta(days=1)):
            for p in (inst.frames_dir / f"{d:%Y/%m/%d}").glob("*.fts"):
                try:
                    dt = abs(datetime.strptime(p.name.split("_")[2], "%Y%m%dT%H%M%S") - t)
                except (IndexError, ValueError):
                    continue
                if dt <= FLIP_NEAR and (best is None or dt < best[0]):
                    best = (dt, p)
        if best is not None:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    _FLIP[key] = bool(abs(fits.getheader(best[1], 0)["CROTA1"]) > 90)
            except (OSError, KeyError):
                pass
    if _FLIP[key] is not None:
        return _FLIP[key]
    return sum(t >= datetime.fromisoformat(f) for f in SOHO_FLIPS) % 2 == 1


def _flip_shift(t, inst):
    """What to add to a point on the picture SOHO shows to undo the half
    turn about the frame's middle (nothing while SOHO is upright)."""
    if not soho_flipped(t, inst):
        return 0.0, 0.0
    return 2 * inst.sun_xy[0] - (inst.shape[1] - 1), 2 * inst.sun_xy[1] - (inst.shape[0] - 1)


def lasco_rolled_to_report(t, x, y, inst=None):
    """A point measured on the LASCO picture as SOHO shows it at time t ->
    report coordinates in our north-up frame (`inst`'s: ours by default)."""
    inst = inst or INSTRUMENT
    sx, sy = inst.sun_xy
    fx, fy = _flip_shift(t, inst)
    th = np.radians(-lasco_roll(t, inst.telescope))
    dx, dy = x + fx - sx, y + fy - sy
    return float(sx + dx * np.cos(th) - dy * np.sin(th)), float(sy + dx * np.sin(th) + dy * np.cos(th))


def report_to_lasco_rolled(t, x, y, inst=None):
    """The other way: our north-up report coordinates -> the point on the
    picture as SOHO shows it."""
    inst = inst or INSTRUMENT
    sx, sy = inst.sun_xy
    fx, fy = _flip_shift(t, inst)
    th = np.radians(lasco_roll(t, inst.telescope))
    dx, dy = x - sx, y - sy
    return float(sx + dx * np.cos(th) - dy * np.sin(th) - fx), float(sy + dx * np.sin(th) + dy * np.cos(th) - fy)


def own_report_xy(t, x, y):
    """A position of ours at datetime t as Sungrazer's form wants it: on
    LASCO the point on the picture as SOHO shows it, elsewhere as it is."""
    return report_to_lasco_rolled(t, x, y) if INSTRUMENT.source == "lasco" else (x, y)


# A report gives each point's time of day (HHMM) and no date. Dating each
# point on its own (the posting's day, or the day before for a time after
# the posting) tore 31 of 2665 archived reports in two: a point a little
# after the posting (a reporter's clock or the frame time read running
# ahead, up to ~80 min on LASCO) went to the day before, as did the later
# half of an evening's observations posted the next afternoon
# (Barraclough's CCOR-2 Additional Observations of 2026-12-14 15:00-23:30,
# posted 12-15 19:18, whose audit then judged a torn track a MISS). The
# points are dated together instead: the shortest span of times that ends
# no later than POINT_SLACK after the posting. A report with one mistyped
# late time (2 in the archive) goes to the day before with it, as it did
# half-way before.
POINT_SLACK = timedelta(minutes=90)
# The report's own date (the form's "date") is believed when it puts the
# points two days or more before that: observations reported late, or
# archival finds. A new user's Additional Observations of Barraclough's
# CCOR-1 comet, posted 2026-12-17 and dated 12-15, lie on our track of it
# of 12-15 09:30-13:45 to a pixel, and dated from the posting were a MISS
# on 12-17; a C2 report posted 12-17, dated 11-20 (its last point 09:48,
# after the posting at 07:53), was a MISS on 12-16. A day's difference is
# the reporter's local date: posted on a US evening, dated that day, its
# points are UTC times after midnight (118 reports in the archive). 2% of
# reports (152 of 2673) date themselves two days or more back; one of
# them was wrong, Barraclough's CCOR-2 comet of 2026-12-15 dated 10-09.
DATE_BACK = 2


def point_times(r):
    """The datetimes of report r's points, in its order."""
    ts = _posted_times(r)
    try:
        day = datetime.strptime(r.get("date") or "", "%Y-%m-%d").date()
    except ValueError:
        return ts
    back = (min(ts).date() - day).days if ts else 0
    return [t - timedelta(days=back) for t in ts] if back >= DATE_BACK else ts


def _posted_times(r):
    """The report's points dated from its posting alone."""
    posted = datetime.strptime(r["posted_utc"], "%Y-%m-%dT%H:%M:%SZ")
    latest = posted + POINT_SLACK
    tod = [timedelta(hours=int(hhmm[:2]), minutes=int(hhmm[2:])) for hhmm, _, _ in r["points"]]
    best = None
    for end in tod:  # each point in turn as the last
        t_end = datetime.combine(latest.date(), time()) + end
        if t_end > latest:
            t_end -= timedelta(days=1)
        ts = [datetime.combine(t_end.date(), time()) + d for d in tod]
        ts = [t - timedelta(days=1) if t > t_end else t for t in ts]
        key = (t_end - min(ts), -t_end.timestamp())  # shortest, then latest
        if best is None or key < best[0]:
            best = (key, ts)
    return best[1] if best else []


def report_points(reports, day, inst=None):
    """(report, [(time, x, y)]) for reports with points on or around `day`,
    in L1b report coordinates (see swpc_canvas_to_report), from our
    instrument or `inst`. Points measured on SWPC's canvas convert only for
    our own instrument; another's are left out."""
    inst = inst or INSTRUMENT
    out = []
    for r in reports:
        if not r["points"] or r["telescope"] != inst.telescope:
            continue
        if inst is not INSTRUMENT and inst.swpc_canvas and r.get("reporter") in SWPC_CANVAS_REPORTERS:
            continue
        posted = datetime.strptime(r["posted_utc"], "%Y-%m-%dT%H:%M:%SZ")
        pts = []
        for t, (_, x, y) in zip(point_times(r), r["points"]):
            if INSTRUMENT.swpc_canvas and r.get("reporter") in SWPC_CANVAS_REPORTERS:
                xy = swpc_canvas_to_report(t.replace(second=INSTRUMENT.second), x, y)
                if xy is None:
                    continue
                x, y = xy
            elif INSTRUMENT.source == "lasco" and inst is INSTRUMENT and measures_rolled(r):
                x, y = lasco_rolled_to_report(t, x, y)
            pts.append((t, x, y))
        if pts and any(abs((t.date() - day).days) <= 1 for t, _, _ in pts):
            out.append((r, pts, posted))
    return out


# Reporters amend their reports with new ones, and Sungrazer doesn't link
# them: a Retracting Report (no points) withdraws the reporter's latest
# report on that telescope, and a Correction or Additional Observations
# carries the same comet's points, corrected or extended. Banach's CCOR-2
# comet of 2026-10-06 was "missed" by its original points, ~15 px off,
# and found by its correction's.
AMEND_WITHIN = timedelta(days=1)
AMEND_KINDS = ("Correction", "Additional Observations")
AMEND_PX = 60.0  # an amendment's points within this of the earlier report's path, extrapolated


def _posted(r):
    return datetime.strptime(r["posted_utc"], "%Y-%m-%dT%H:%M:%SZ")


def _earlier(r, reps):
    """The same reporter's reports on the same telescope (any, when r names
    none) posted up to AMEND_WITHIN before r, latest first."""
    t, scope = _posted(r), telescope_of(r)
    return sorted((q for q in reps if q is not r and q["reporter"] == r["reporter"]
                   and (scope is None or telescope_of(q) == scope)
                   and timedelta(0) < t - _posted(q) <= AMEND_WITHIN),
                  key=_posted, reverse=True)


def retracted(reps):
    """Ids of the reports their reporters withdrew: for each Retracting
    Report, the latest earlier report from the same reporter on the same
    telescope, or on any when the retraction names none (most don't), not
    itself a retraction."""
    out = set()
    for q in reps:
        if q.get("kind") == "Retracting Report":
            prior = [r for r in _earlier(q, reps) if r.get("kind") != "Retracting Report"]
            if prior:
                out.add(prior[0]["id"])
    return out


def _continues(pts, earlier):
    """Do points [(time, x, y)] lie within AMEND_PX of the path through
    `earlier` (2+ points), extrapolated in a straight line?"""
    t0 = earlier[0][0]
    tm = [(t - t0).total_seconds() for t, _, _ in earlier]
    fx = np.polyfit(tm, [x for _, x, _ in earlier], 1)
    fy = np.polyfit(tm, [y for _, _, y in earlier], 1)
    d = [np.hypot(x - np.polyval(fx, (t - t0).total_seconds()), y - np.polyval(fy, (t - t0).total_seconds()))
         for t, x, y in pts]
    return float(np.median(d)) <= AMEND_PX


def amended(rp):
    """{report id: the id of the first report in its chain} for the
    Corrections and Additional Observations in rp ({id: (report, points)})
    that amend an earlier report there: the reporter's latest one on the
    telescope within AMEND_WITHIN whose path the amendment's points
    continue."""
    reps = [r for r, _ in rp.values()]
    root = {}
    for r in sorted(reps, key=_posted):
        if r.get("kind") not in AMEND_KINDS:
            continue
        for q in _earlier(r, reps):
            if _continues(rp[r["id"]][1], rp[q["id"]][1]):
                root[r["id"]] = root.get(q["id"], q["id"])
                break
    return root


# How long before our first sighting another instrument's report of the
# same comet can have been observed. LASCO C3 looks much farther out, so
# it sees a Kreutz comet about a day before CCOR-1 does; CCOR-2 (at L1)
# and C2 see roughly what CCOR-1 sees when it sees it, give or take a
# few hours of field edge and reporting lag. A day for those would claim
# yesterday's comet for today's track (it did, on 2026-10-10).
OTHER_BEFORE = {"C3": timedelta(hours=24)}
OTHER_BEFORE_DEFAULT = timedelta(hours=6)
OTHER_AFTER = timedelta(hours=2)
OTHER_KINDS = ("Potential Comet", "Additional Observations", "Known Comet Now Entering")


def other_kreutz(reports, t_first, t_last):
    """Kreutz reports from instruments other than ours whose observed
    times (or, without points, posting time) fall within that instrument's
    OTHER_BEFORE of t_first to OTHER_AFTER of t_last. Their pixel coordinates can't be
    compared with ours, so this is matching by time; for a track in the
    Kreutz lane (lane.in_lane) that's nearly always the same object, since
    Kreutz comets arrive one at a time along one path."""
    out = []
    for r in reports or []:
        if r.get("group") != "Kreutz" or r.get("telescope") in (None, INSTRUMENT.telescope) \
                or r.get("kind") not in OTHER_KINDS:
            continue
        t0 = t_first - OTHER_BEFORE.get(r["telescope"], OTHER_BEFORE_DEFAULT)
        t1 = t_last + OTHER_AFTER
        posted = datetime.strptime(r["posted_utc"], "%Y-%m-%dT%H:%M:%SZ")
        times = point_times(r) or [posted]
        if any(t0 <= ot <= t1 for ot in times):
            newest = max(range(len(times)), key=lambda i: times[i]) if r["points"] else None
            out.append({"reporter": r["reporter"], "id": r["id"], "telescope": r["telescope"],
                        "posted_utc": r["posted_utc"], "kind": r["kind"],
                        "last_utc": max(times).isoformat(timespec="seconds"),  # its newest observed point
                        "last_xy": [float(r["points"][newest][1]), float(r["points"][newest][2])]
                        if newest is not None else None})
    return sorted(out, key=lambda o: o["posted_utc"])


def matches(track, pts):
    """Does the track pass within MATCH_PX of the report at a shared time?
    Positions are extrapolated along the track's velocity to report times
    within its span (+-2 frames)."""
    for t, x, y in pts:
        for c in track:
            k = (t - c["t"]) / FRAME
            if abs(k) <= 2:
                if np.hypot(c["x"] + c["vx"] * k - x, c["y"] + c["vy"] * k - y) <= MATCH_PX:
                    return True
    return False


def evaluate(runs, threshold, link):
    by_time = load(runs)
    reps = [json.loads(l) for p in (DATA / "reports").glob("*.jsonl") for l in open(p)]
    confirmed = {c["report"]["id"]: c["num"] for p in (DATA / "reports").glob("confirmed-*.json")
                 for c in json.load(open(p)) if c.get("report")}
    lo, hi = min(by_time), max(by_time)
    rp = [(r, pts, posted) for d in {t.date() for t in by_time}
          for r, pts, posted in report_points(reps, d)
          if any(lo <= t <= hi for t, _, _ in pts)]
    rp = list({r["id"]: (r, pts, posted) for r, pts, posted in rp}.values())
    trs = tracks(by_time, threshold, link)
    # Match as the shortlist does: along the report's path, extrapolated
    # forward (straight) and, for Kreutz reports, backward along the lane.
    from .lane import field_or_none
    from .shortlist import FRAME_COLS, FRAME_ROWS, _known_by_position
    field = field_or_none((FRAME_ROWS, FRAME_COLS), when=lo)
    fired = []
    for tr in trs:
        fire = tr[link - 1]  # the window where it qualified
        hit = [(r, posted) for r, pts, posted in rp
               if matches(tr, pts) or _known_by_position(tr, [(r, pts)], field) is not None]
        fired.append((tr, fire, hit))
    return fired, rp, confirmed, by_time


_SEQ = {}


def _persist(track, link):
    """persist.persistence for a fired track, sharing one Sequence per day
    so significance maps are computed once."""
    from .frames import BG_FRAMES, BG_SKIP, STAR_FRAMES, Sequence, frame_paths
    from .persist import persistence
    fire = track[link - 1]
    day = fire["t"].date()
    if day not in _SEQ:
        _SEQ.clear()  # one day's maps at a time
        start = datetime.combine(day, datetime.min.time())
        warm = FRAME * (BG_FRAMES + BG_SKIP + STAR_FRAMES + 2)
        _SEQ[day] = Sequence(frame_paths(start - warm, start + timedelta(days=1, hours=3)))
    seq = _SEQ[day]
    last = seq.times.index(fire["t"])
    return persistence(seq, last, track[:link])[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--threshold", type=float, nargs="+", default=[5.0, 5.5, 6.0, 7.0])
    ap.add_argument("--link", type=int, default=3)
    ap.add_argument("--persist", action="store_true",
                    help="score each fired track's persistence in the frames after it (slow)")
    args = ap.parse_args()
    for th in args.threshold:
        fired, rp, confirmed, by_time = evaluate(args.runs, th, args.link)
        hours = len(by_time) * FRAME / timedelta(hours=1)
        real = [f for f in fired if f[2]]
        print(f"threshold {th}: {len(fired)} tracks fired over {hours:.0f} h, "
              f"{len(real)} on reported objects, {len(fired) - len(real)} unexplained")
        for r, pts, posted in rp:
            num = confirmed.get(r["id"])
            ours = [f for f in fired if any(h[0] is r for h in f[2])]
            label = f"{r['id']} ({r['reporter']}, {r['kind']}" + (f", confirmed {num})" if num else ")")
            if not ours:
                print(f"   missed  {label}, first point {pts[0][0]:%H:%M}")
                continue
            first = min(ours, key=lambda f: f[1]["t"])[1]
            we_post = first["t"] + PUBLISH_DELAY
            lead = (posted - we_post).total_seconds() / 60
            print(f"   found   {label}: our last frame {first['t']:%H:%M}, could post ~{we_post:%H:%M}; "
                  f"they posted {posted:%H:%M}Z -> lead {lead:+.0f} min; their first point {pts[0][0]:%H:%M}")
        for tr, fire, hit in fired:
            p = ""
            if args.persist:
                p = f" persistence {_persist(tr, args.link):+.1f}"
            if not hit:
                print(f"   unexplained: {fire['t']:%Y-%m-%d %H:%M} ({fire['x']:.0f},{fire['y']:.0f}) "
                      f"v=({fire['vx']:+.1f},{fire['vy']:+.1f}) scores {[c['score'] for c in tr]}{p}")
            elif args.persist:
                print(f"   REAL ({hit[0][0]['id']}): {fire['t']:%Y-%m-%d %H:%M}{p}")


if __name__ == "__main__":
    main()
