"""Lane-constrained search: shift-and-stack along the Kreutz flow.

All Kreutz comets are pieces of one parent on nearly the same orbit, so in
CCOR-1 they all come in along the same lane at nearly the same speed for a
given spot (Aug-Oct 2026: entering near (1950, 1125), 9 px/frame, curving
in to (1450, 1030) at 12 px/frame). search.py tries ~1900 velocities over
the whole right half of the frame; here the velocity is known from where a
pixel is, up to a small offset, and only the lane is searched. Fewer trials
means fewer noise peaks at a given threshold, so the threshold can go
down, and the predicted path follows the comet as it speeds up, so the
stack can be 16 frames (4 hours) long without smearing.

The flow field is built from observed comet tracks (lane-samples.json, shipped
with the package; lane-samples-ccor2.json for CCOR-2 once it has one: every window of the bright lane tracks an archive
search over Aug-Oct 2026 found): each
pixel's velocity is the distance-weighted mean of the nearest samples'.
The band searched is everywhere within BAND_PX of a sample.
"""

import json
import sys
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np
from scipy.ndimage import binary_dilation, maximum_filter
from scipy.spatial import cKDTree

from . import DATA
from .frames import INSTRUMENT, Sequence
from .search import CLIP_SIGMA, FRAME_KEEP, FRAME_KEEP_FRAC, Candidate, _dedupe, window_frames

BAND_PX = 40
K_NEAREST = 20
DV = np.arange(-1.5, 1.51, 0.5)  # allowed offset from the flow, px/frame


@dataclass
class Field:
    rows: slice           # bounding box of the band, array coords
    cols: slice
    band: np.ndarray      # bool, (h, w) inside the box
    vrow: np.ndarray      # flow per frame, array coords (row, col), (h, w)
    vcol: np.ndarray
    tree: object          # cKDTree of the samples' (row, col), for in_lane
    svr: np.ndarray       # the samples' flow, array coords
    svc: np.ndarray


def field_or_none(shape, when=None):
    """The instrument's lane field (the season's around `when`, see
    build_field), or None while it has no samples yet (callers that only
    use the lane to extrapolate known comets backward do without)."""
    try:
        return build_field(shape, when=when)
    except FileNotFoundError:
        return None


_SAMPLES: dict[date | None, list] = {}


def lane_samples(when=None):
    """The instrument's lane samples: the file's (archive-search tracks),
    topped up with the points of the Kreutz reports from outside the span
    the file covers, earlier years and the weeks since (lanesamples.from_reports,
    from the report archive in data/reports, which the audit loop
    refreshes daily); within the span the file's tracks are the better
    samples. The lane swings
    right round the Sun over a year (CCOR-1's reports: -11 deg in
    September, -50 in November, -124 in December, -168 in March), and a
    file built from one season's archive runs goes stale: CCOR-2's ended
    on 2026-10-16 at -37 deg, and Banach's comet of 2026-11-09 came in at
    -65, outside the sector made from it. Re-read once a day."""
    # The archive shortlist passes a date, the live watcher a timestamp.
    key = when.date() if isinstance(when, datetime) else when
    if key not in _SAMPLES:
        f = INSTRUMENT.lane_samples
        if not f.exists():
            raise FileNotFoundError(f"no Kreutz lane for {INSTRUMENT.label} yet: {f.name} is missing")
        samples = json.load(open(f))
        times = [s[5] for s in samples if len(s) > 5]
        oldest, newest = (min(times), max(times)) if times else ("9", "")
        fresh = [s for s in _report_samples() if not oldest <= s[5] <= newest]
        if len(_SAMPLES) > 8:  # callers ask for a few dates around today; keep them all
            _SAMPLES.clear()
        _SAMPLES[key] = samples + fresh
    return _SAMPLES[key]


_REPORT_SAMPLES: dict[tuple[tuple[str, int], ...], list] = {}


def _report_samples():
    """Read the archive once per revision. The live watcher asks for
    the lane under two dates at once (today's and a backfilled frame's).
    Both can use the same report samples."""
    try:
        sig = tuple(sorted((p.name, p.stat().st_mtime_ns) for p in (DATA / "reports").glob("*.jsonl")))
    except OSError:
        sig = ()
    if sig not in _REPORT_SAMPLES:
        try:
            from .lanesamples import from_reports  # (lanesamples imports this module)
            got = from_reports(quiet=True)
        except Exception as e:  # the archive is a convenience; the file alone is a lane
            print(f"lane: report samples unavailable ({e})", file=sys.stderr)
            got = []
        _REPORT_SAMPLES.clear()
        _REPORT_SAMPLES[sig] = got
    return _REPORT_SAMPLES[sig]


# A season's lane needs this many samples; where the reports are thin
# (C2 in February: 7 within 15 days) the window doubles until it has them,
# up to SEASON_WIDEN times INSTRUMENT.season_days.
SEASON_MIN = 40
SEASON_WIDEN = 4


def season_samples(samples, when):
    """The samples taken within INSTRUMENT.season_days of `when`'s day of
    the year, in any year (more, see SEASON_MIN): all of them for an
    instrument whose lane doesn't move with the seasons, or without a date."""
    if not INSTRUMENT.season_days or when is None:
        return samples
    doy = when.timetuple().tm_yday
    apart = []
    for s in samples:
        d = abs(datetime.fromisoformat(s[5]).timetuple().tm_yday - doy)
        apart.append(min(d, 365 - d))
    days = INSTRUMENT.season_days
    while True:
        near = [s for s, d in zip(samples, apart) if d <= days]
        if len(near) >= SEASON_MIN or days >= SEASON_WIDEN * INSTRUMENT.season_days:
            return near
        days *= 2


# The lane from the group's orbit instead of from past comets: every orbit
# of the family (orbitsearch.family), at every time before perihelion
# ORBIT_TAU apart that puts the comet in the search annulus on the day.
ORBIT_TAU = np.arange(2.0, 96.01, 0.5) / 24  # days before perihelion
ORBIT_FRAME_DAYS = 3  # a CCOR frame this near the date gives its WCS (the roll turns under a degree a day)
_ORBIT: dict[tuple[date, int], list] = {}


def _sky_to_report(when):
    """A function taking helioprojective (tx, ty) arrays in degrees to
    report (x, y) on `when`: LASCO through its Sun centre and plate scale
    (its frames are held solar north up), CCOR through the WCS of the frame
    on disk nearest `when`; None without one within ORBIT_FRAME_DAYS."""
    if INSTRUMENT.arcsec_px:
        sx, sy = INSTRUMENT.sun_xy
        k = 3600.0 / INSTRUMENT.arcsec_px
        return lambda tx, ty: (sx + tx * k, sy - ty * k)
    from .orbitsearch import _wcs  # (orbitsearch imports search, as this module does)
    best = None
    for off in range(-ORBIT_FRAME_DAYS, ORBIT_FRAME_DAYS + 1):
        d = when + timedelta(days=off)
        for p in (INSTRUMENT.frames_dir / f"{d:%Y/%m/%d}").glob(INSTRUMENT.glob()):
            m = INSTRUMENT.name_re.search(p.name)
            if not m:
                continue
            gap = abs(datetime.strptime(m.group(1), "%Y%m%dT%H%M%S") - when)
            if best is None or gap < best[0]:
                best = (gap, p)
    if best is None or best[0] > timedelta(days=ORBIT_FRAME_DAYS):
        return None
    w, H, _ = _wcs(best[1])

    def to_report(tx, ty):
        col, row = w.wcs_world2pix(tx, ty, 0)
        return col, H - 1 - row
    return to_report


def orbit_samples(when):
    """Lane samples [x, y, vx, vy, 0, time] for `when` from the Kreutz
    family's orbits as the instrument sees them that day, inside the
    search annulus and the frame; [] without the frame a CCOR needs
    (_sky_to_report). The lane swings round the Sun through the year, in
    CCOR-1 some 20 deg in the first ten days of December, and samples
    pooled from the weeks either side of a date lie where it was and
    where it will be (season_sector)."""
    key = (when.date(), when.hour)
    if key not in _ORBIT:
        from . import orbit
        from .orbitsearch import _sky, family
        to_report = _sky_to_report(when)
        out = []
        if to_report is not None:
            obs = orbit.observer([when], "earth" if INSTRUMENT.key == "ccor1" else "l1")[0]
            step = INSTRUMENT.cadence / timedelta(days=1)
            sx, sy = INSTRUMENT.sun_xy
            H, W = INSTRUMENT.shape
            edge = INSTRUMENT.edge_px
            for e in family():
                x0, y0 = to_report(*_sky(e, -ORBIT_TAU, obs))
                x1, y1 = to_report(*_sky(e, -ORBIT_TAU + step, obs))
                r = np.hypot(x0 - sx, y0 - sy)
                ok = ((r >= INSTRUMENT.r_min) & (r <= INSTRUMENT.r_max) & (x0 >= edge) & (x0 < W - edge)
                      & (y0 >= edge) & (y0 < H - edge))
                out += [[float(a), float(b), float(c - a), float(d - b), 0.0, when.isoformat()]
                        for a, b, c, d in zip(x0[ok], y0[ok], x1[ok], y1[ok])]
        if len(_ORBIT) > 16:
            _ORBIT.clear()
        _ORBIT[key] = out
    return _ORBIT[key]


# The search sector of an instrument that takes it from the lane: the
# samples' position angles about the Sun within SECTOR_CORE of their
# median (some reports are of other things: in C3 in October a tenth of
# them lie 30 deg or more off the rest, in C2 in January a comet came in
# from the upper right), 2nd to 98th percentile, widened by SECTOR_MARGIN.
SECTOR_CORE = 45.0
SECTOR_MARGIN = 15.0


def sample_sector(when, sun_xy):
    """(center, half-width) in degrees counterclockwise from straight right
    of the Sun from the season's lane samples around `when`; None without
    samples."""
    try:
        S = np.array([s[:2] for s in season_samples(lane_samples(when), when)], dtype=float)
    except FileNotFoundError:
        return None
    if len(S) == 0:
        return None
    ang = np.arctan2(-(S[:, 1] - sun_xy[1]), S[:, 0] - sun_xy[0])
    center = np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()))
    center += np.median((np.degrees(ang) - center + 180) % 360 - 180)
    dev = (np.degrees(ang) - center + 180) % 360 - 180
    lo, hi = np.percentile(dev[np.abs(dev) <= SECTOR_CORE], [2, 98])
    mid = center + (lo + hi) / 2
    return float(mid), float((hi - lo) / 2 + SECTOR_MARGIN)


def _span(ang):
    """(lo, hi) of angles (deg, array) about their circular mean."""
    c = np.degrees(np.arctan2(np.sin(np.radians(ang)).mean(), np.cos(np.radians(ang)).mean()))
    dev = (ang - c + 180) % 360 - 180
    return float(c + dev.min()), float(c + dev.max())


def season_sector(when, sun_xy):
    """(center, half-width) in degrees counterclockwise from straight right
    of the Sun, for search._roi; None with nothing to make one from (search
    the whole annulus). For an instrument with orbit_sector it's where the
    family's orbits lie on the day (orbit_samples), widened by
    SECTOR_MARGIN; else, or without the frame that needs, the season's
    samples' (sample_sector)."""
    S = orbit_samples(when) if INSTRUMENT.orbit_sector else []
    if not S:
        return sample_sector(when, sun_xy)
    A = np.array([s[:2] for s in S])
    lo, hi = _span(np.degrees(np.arctan2(-(A[:, 1] - sun_xy[1]), A[:, 0] - sun_xy[0])))
    return (lo + hi) / 2, (hi - lo) / 2 + SECTOR_MARGIN


def build_field(shape, samples=None, when=None):
    """Flow field and search band from lane samples [(x, y, vx, vy, ...)]:
    the instrument's, and for one whose lane moves with the seasons
    (season_samples) those of the season around `when`."""
    if samples is None:
        samples = lane_samples(when)
    samples = season_samples(samples, when)
    if not samples:
        raise FileNotFoundError(f"no {INSTRUMENT.label} lane samples within {INSTRUMENT.season_days} days "
                                f"of {when:%b %d}")
    S = np.array([s[:4] for s in samples], dtype=float)
    H, W = shape
    # report (x, y, vx, vy) -> array (row, col, vrow, vcol)
    r, c = H - 1 - S[:, 1], S[:, 0]
    vr, vc = -S[:, 3], S[:, 2]
    r0, r1 = int(max(r.min() - BAND_PX, 0)), int(min(r.max() + BAND_PX + 1, H))
    c0, c1 = int(max(c.min() - BAND_PX, 0)), int(min(c.max() + BAND_PX + 1, W))
    hh, ww = r1 - r0, c1 - c0
    near = np.zeros((hh, ww), bool)
    near[np.clip(np.round(r - r0).astype(int), 0, hh - 1),
         np.clip(np.round(c - c0).astype(int), 0, ww - 1)] = True
    band = binary_dilation(near, iterations=BAND_PX)
    gr, gc = np.mgrid[r0:r1, c0:c1]
    tree = cKDTree(np.stack([r, c], 1))
    d, k = tree.query(np.stack([gr.ravel(), gc.ravel()], 1), k=min(K_NEAREST, len(S)))
    w = 1 / (d + 5.0)
    vrow = ((vr[k] * w).sum(1) / w.sum(1)).reshape(hh, ww).astype(np.float32)
    vcol = ((vc[k] * w).sum(1) / w.sum(1)).reshape(hh, ww).astype(np.float32)
    return Field(slice(r0, r1), slice(c0, c1), band, vrow, vcol, tree, vr, vc)


def _flow_at(field, rr, cc):
    """Flow (vrow, vcol) at array positions, nearest grid cell, clamped to
    the box (the lane's flow continues smoothly past its sampled ends)."""
    i = np.clip(np.round(rr - field.rows.start).astype(int), 0, field.vrow.shape[0] - 1)
    j = np.clip(np.round(cc - field.cols.start).astype(int), 0, field.vrow.shape[1] - 1)
    return field.vrow[i, j], field.vcol[i, j]


# For deciding a track is a Kreutz-lane object (not for searching): within
# MATCH_PX of a lane sample and moving within MATCH_DV of the samples'
# flow there. Looser than the search band because the lane shifts through
# the season and the samples cover Aug-Oct 2026. MATCH_PX is also how far
# from the lane a live candidate may be and still page: every real alert
# since 2026-10-08 was within 50 px of a sample and every October report
# on Sungrazer starts within 150 px, while 22 of the 28 false alerts were
# farther out (stray-light ghosts, lines and corner noise).
MATCH_PX = 150
MATCH_DV = 3.0


def lane_px(field, x, y, H):
    """How far a report position is from the nearest lane sample, in px."""
    return float(field.tree.query([H - 1 - y, x], k=1)[0])


def in_lane(field, x, y, vx, vy, H):
    """Is a track (report coords) in the Kreutz lane, moving with its
    flow? Used to decide that a Kreutz report from another instrument at
    the same time is the same object."""
    r, c = H - 1 - y, x
    d, k = field.tree.query([r, c], k=min(K_NEAREST, len(field.svr)))
    if d.min() > MATCH_PX:
        return False
    w = 1 / (d + 5.0)
    fvr, fvc = (field.svr[k] * w).sum() / w.sum(), (field.svc[k] * w).sum() / w.sum()
    return bool(np.hypot(fvc - vx, -fvr - vy) <= MATCH_DV)


# For vetting a measured motion: along the flow at that spot to within
# FLOW_ANGLE. Direction only, since a comet speeds up past the samples'
# flow as it nears the Sun (the 2026-10-08 comet was doing 15 px/frame at
# 1400 px where the flow says 11, which in_lane's velocity match rejects).
# This season's real tracks were within 12 deg of the flow; the stray-light
# features that fired on eclipse-season mornings were 54 deg off and more.
FLOW_ANGLE = 45.0


def flow_at(field, x, y, H):
    """The lane flow (vx, vy), report coords, at a report position: the
    distance-weighted mean of the nearest samples', anywhere in the frame."""
    d, k = field.tree.query([H - 1 - y, x], k=min(K_NEAREST, len(field.svr)))
    w = 1 / (d + 5.0)
    return float((field.svc[k] * w).sum() / w.sum()), float(-(field.svr[k] * w).sum() / w.sum())


def off_flow(field, x, y, vx, vy, H):
    """Why a motion (report coords) isn't the lane's at (x, y), or None."""
    fx, fy = flow_at(field, x, y, H)
    cos = (vx * fx + vy * fy) / (np.hypot(vx, vy) * np.hypot(fx, fy) + 1e-30)
    ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    if ang > FLOW_ANGLE:
        return f"{ang:.0f} deg off the lane flow, ({vx:+.1f},{vy:+.1f}) where it runs ({fx:+.1f},{fy:+.1f})"
    return None


def lane_search(seq: Sequence, last: int, n: int, threshold: float, field: Field):
    """Candidates in the lane for the window of n frames ending at `last`."""
    idx, back = window_frames(seq, last, n)
    H, W = seq.shape
    # frames by how many steps before the last they are; None where missing
    frames: list[np.ndarray | None] = [None] * n
    for i, b in zip(idx, back):
        s = seq.significance(i)
        frames[b] = np.clip(np.nan_to_num(s, nan=0.0), -CLIP_SIGMA, CLIP_SIGMA)
    present = [k for k in range(n) if frames[k] is not None]
    br, bc = np.nonzero(field.band)
    pr0 = (br + field.rows.start).astype(np.float32)
    pc0 = (bc + field.cols.start).astype(np.float32)
    best = np.full(len(br), -np.inf, np.float32)
    best_dv = np.zeros((len(br), 2), np.float32)
    best_per = np.zeros((len(br), len(present)), np.float32)
    for dvr in DV:
        for dvc in DV:
            pr, pc = pr0.copy(), pc0.copy()
            acc = np.zeros(len(br), np.float32)
            per = np.zeros((len(br), len(present)), np.float32)
            col = 0
            for k in range(n):  # k steps before the last frame
                frame = frames[k]
                if frame is not None:
                    ir, ic = np.round(pr).astype(int), np.round(pc).astype(int)
                    ok = (ir >= 0) & (ir < H) & (ic >= 0) & (ic < W)
                    v = np.zeros(len(br), np.float32)
                    v[ok] = frame[ir[ok], ic[ok]]
                    acc += v
                    per[:, col] = v
                    col += 1
                # one frame back: undo one frame of motion along the flow
                fr, fc = _flow_at(field, pr, pc)
                pr -= fr + dvr
                pc -= fc + dvc
            better = acc > best
            best[better] = acc[better]
            best_dv[better] = (dvr, dvc)
            best_per[better] = per[better]
    best /= np.sqrt(len(present))

    img = np.full(field.band.shape, -np.inf, np.float32)
    img[br, bc] = best
    peaks = (img >= threshold) & (img == maximum_filter(img, size=9))
    idx = {(a, b): i for i, (a, b) in enumerate(zip(br, bc))}
    out = []
    for a, b in zip(*np.nonzero(peaks)):
        i = idx[(a, b)]
        per = best_per[i][::-1]  # oldest frame first, like search.py
        if np.sum(per >= FRAME_KEEP) < np.ceil(FRAME_KEEP_FRAC * len(per)):
            continue
        r, c = a + field.rows.start, b + field.cols.start
        fr, fc = _flow_at(field, np.array([r]), np.array([c]))
        vrow, vcol = float(fr[0] + best_dv[i][0]), float(fc[0] + best_dv[i][1])
        x, y = seq.rc_to_report(r, c)
        out.append(Candidate(last, float(x), float(y), vcol, -vrow,
                             round(float(best[i]), 2), [round(float(v), 1) for v in per]))
    return _dedupe(sorted(out, key=lambda c: -c.score))
