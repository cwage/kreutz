"""Orbit-constrained search: shift-and-stack along Kreutz orbits.

search.py tries every velocity at every pixel of the sector, about 760
million trials per window, and the noise among that many trials sets the
threshold. A Kreutz comet's track is fixed by its orbit, and the group's
orbits are nearly one (orbit.py: nine comets of October 2026 fitted to a
pixel or so with the node within 5..17 deg and the argument of perihelion
tied to it, peri = 79.4 + 0.8 node, give or take 1.3 deg). So here the
trials are orbits: a family of node values with the perihelion argument
tied to it, a small offset either side, and every perihelion time that puts
the comet in the frame, a minute apart. For each, the comet's predicted
position in every frame of the window comes from the orbit and the frame's
WCS, and the significance there is summed, as search.py sums along a
straight line. A few hundred thousand trials instead of 760 million; and
the predicted path curves and speeds up with the comet, so long windows
don't smear.

Needs a helioprojective WCS (CCOR-1, CCOR-2). Candidates come out as
search.Candidate, positions and velocities in report coordinates.
"""

import warnings
from datetime import datetime, timedelta, timezone
from functools import lru_cache

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import maximum_filter

from . import orbit
from .frames import CADENCE, Sequence, frame_time
from .instrument import CURRENT as INSTRUMENT
from .search import CLIP_SIGMA, Candidate, window_frames

NODES = np.arange(4.0, 18.01, 1.0)       # deg
PERI_OFFSETS = (-2.0, 0.0, 2.0)          # deg about the node relation
PERI_A, PERI_B = 79.41, 0.798            # peri = A + B * node (orbit fits of 2026-10)
INCLINATION = 143.9
T_STEP = timedelta(minutes=1)
# perihelion times searched: the comet at the window's last frame between
# these before perihelion (CCOR-1's outer edge is ~2 days out, the occulter
# a few hours)
TAU_MAX = timedelta(days=3.0)
TAU_MIN = timedelta(hours=2)
SEP_PX = 12  # candidates closer than this at the last frame are one
# One orbit through a report's points and our track: the same comet fits
# within ~10-170" (Collins' canvas-offset points the worst), two comets of
# the same few days not within ~1900" (2026-10-23..25, CCOR-1 and CCOR-2).
SAME_RMS = 400.0


def family():
    """The original family, also used to define the full search's sector."""
    out = []
    for node in NODES:
        for dp in PERI_OFFSETS:
            out.append(orbit.Elements(T=None, node=float(node), peri=float(PERI_A + PERI_B * node + dp),
                                      i=INCLINATION))
    return out


def search_family():
    """Orbits to stack. Keep the wider CCOR-2 trials out of the sector
    and report matcher, which have different costs for a false positive.

    The October family misses two measured November tracks by over 90 px.
    Varying the node alone doesn't cover them. Sample two more slices in
    (inclination, perihelion distance), and extend the other edge of the
    October family for December. These are templates for short arcs, not
    determinations of the comets' orbital elements. See scripts/orbit-coverage.py.
    """
    out = family()
    if INSTRUMENT.key == "ccor2":
        for inc, q, nodes, offsets in (
            (INCLINATION, 0.0055, range(19, 27), PERI_OFFSETS),
            (141.7, 0.00625, range(-20, 19, 2), PERI_OFFSETS),
            (139.5, 0.007, range(-20, 7, 2), (0, 2, 4)),
        ):
            for node in nodes:
                for offset in offsets:
                    out.append(orbit.Elements(T=None, node=node, peri=PERI_A + PERI_B * node + offset,
                                              i=inc, q=q))
    return out


def trial_offsets(extra=0):
    """Days from the last frame to each trial perihelion."""
    return np.arange(TAU_MIN / T_STEP, TAU_MAX / T_STEP + 1 + extra) * (T_STEP / timedelta(days=1))


_WCS = {}


def _wcs(path):
    if path not in _WCS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            h = fits.getheader(path, 1)
            _WCS[path] = (WCS(h), h["NAXIS2"], h["NAXIS1"])
    return _WCS[path]


def signed_lon(lon):
    """A helioprojective longitude (deg) as -180..180. The CCOR WCS gives
    HPLN as 0..360, so a point east of the Sun came out at 359.x deg:
    sky_place put the CCOR-2 alert of 2026-11-22 01:30 (1019,1507, south
    of the Sun and just east) 1345 Rsun out, and the orbit fits measured
    such points against _sky's longitudes, which are -180..180."""
    return (float(lon) + 180.0) % 360.0 - 180.0


def _sky(e, dt_days, obs):
    """Helioprojective (deg) of orbit e at times dt_days from perihelion
    (array), seen from heliocentric `obs` (3,)."""
    W = 3 * np.sqrt(orbit.K2 / (2 * e.q ** 3)) * dt_days
    y = np.cbrt(W / 2 + np.sqrt(W ** 2 / 4 + 1))
    s = y - 1 / y
    r = e.q * (1 + s ** 2)
    nu = 2 * np.arctan(s)
    c = np.stack([r * np.cos(nu), r * np.sin(nu), np.zeros_like(r)], 1) @ orbit._orbit_to_icrs(e).T
    u = -obs / np.linalg.norm(obs)
    v = c - obs
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    n = orbit.SOLAR_POLE - (u @ orbit.SOLAR_POLE) * u
    n /= np.linalg.norm(n)
    w = np.cross(u, n)
    return np.degrees(np.arctan2(v @ w, v @ u)), np.degrees(np.arcsin(np.clip(v @ n, -1, 1)))


@lru_cache(maxsize=20)
def _pixels(wcs, shape, observer, templates, phase, extra):
    """Flat pixel indices for one frame, -1 off detector. Successive
    windows shift the perihelion grid by whole minutes. Project once for
    all 16 windows that can share this frame (~3 MB per CCOR-2 frame).
    Only geometry is cached, never significance or a detection decision."""
    h, w = shape
    dt = -trial_offsets(extra) - phase / timedelta(days=1)
    obs = np.asarray(observer)
    pixels = np.empty((len(templates), len(dt)), np.int32)
    for row, e in zip(pixels, templates):
        x, y = wcs.wcs_world2pix(*_sky(e, dt, obs), 0)
        r, c = np.rint(y).astype(np.int32), np.rint(x).astype(np.int32)
        ok = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        row[:] = np.where(ok, r * w + c, -1)
    return pixels


def _peaks(score, templates, threshold):
    """Keep the original search intact. Adjacent rows across a change of
    inclination or perihelion distance can also be far apart on the sky."""
    core = len(NODES) * len(PERI_OFFSETS)
    peaks = np.empty_like(score, dtype=bool)
    start = 0
    for end in range(1, len(templates) + 1):
        if end < len(templates) and end != core:
            a, b = templates[end - 1], templates[end]
            if (a.i, a.q) == (b.i, b.q):
                continue
        part = score[start:end]
        peaks[start:end] = (part >= threshold) & (part == maximum_filter(part, size=(3, 31), mode="nearest"))
        start = end
    return peaks


def orbit_search(seq: Sequence, last: int, n: int, threshold: float):
    """Candidates for the window of n frames ending at `last`."""
    idx, _ = window_frames(seq, last, n)
    if len(idx) < 2:
        raise ValueError("need two frames for an orbit velocity")
    if len(_WCS) > 4 * len(seq.paths):  # a live watcher's frames move on
        keep = set(seq.paths)
        for p in [p for p in _WCS if p not in keep]:
            del _WCS[p]
    t_last = seq.times[last]
    where = "l1" if INSTRUMENT.key == "ccor2" else "earth"
    # an incoming comet reaches perihelion after t_last: T = t_last + tau,
    # tau from TAU_MIN to TAU_MAX in steps of T_STEP (days)
    taus = trial_offsets()
    fams = tuple(search_family())
    obs = orbit.observer([seq.times[i] for i in idx], where)
    score = np.zeros((len(fams), len(taus)), np.float32)
    per = np.empty((len(idx), len(fams), len(taus)), np.float32)
    for k, (i, o) in enumerate(zip(idx, obs)):
        w, _, _ = _wcs(seq.paths[i])
        start, phase = divmod(t_last - seq.times[i], T_STEP)
        grid = _pixels(w, seq.shape, tuple(o), fams, phase, max(start, 15 * CADENCE // T_STEP))
        pixels = grid[:, start:start + len(taus)]
        v = per[k]
        v[:] = seq.significance(i).ravel()[pixels]
        v[pixels < 0] = 0
        np.nan_to_num(v, copy=False, nan=0.0)
        np.clip(v, -CLIP_SIGMA, CLIP_SIGMA, out=v)
        score += v
        if i == last:
            score[pixels < 0] = -np.inf
    score /= np.sqrt(len(idx))
    # The peaks need sub-pixel positions for velocity. Project just those
    # trials again, at the actual time of each of the last two frames.
    def point(k, m, j):
        wcs, _, _ = _wcs(seq.paths[idx[k]])
        days = (seq.times[idx[k]] - t_last) / timedelta(days=1) - taus[j:j+1]
        col, row = wcs.wcs_world2pix(*_sky(fams[m], days, obs[k]), 0)
        return seq.rc_to_report(row[0], col[0])

    steps = (t_last - seq.times[idx[-2]]) / CADENCE
    cands = []
    for m, j in zip(*np.nonzero(_peaks(score, fams, threshold))):
        x, y = point(-1, m, j)
        px, py = point(-2, m, j)
        cands.append(Candidate(frame=last, x=float(np.round(x)), y=float(np.round(y)),
                               vx=float(np.round((x - px) / steps * 2) / 2), vy=float(np.round((y - py) / steps * 2) / 2),
                               score=float(score[m, j]), per_frame=[round(float(a), 1) for a in per[:, m, j]]))
    # one candidate per object: the best within SEP_PX at the last frame
    cands.sort(key=lambda c: -c.score)
    out: list[Candidate] = []
    for c in cands:
        if all(np.hypot(c.x - o.x, c.y - o.y) > SEP_PX for o in out):
            out.append(c)
    return out


def _where(inst=None):
    return "l1" if (inst or INSTRUMENT).key == "ccor2" else "earth"


_LISTING = {}


def _frame_near(inst, t, *, available=None):
    """Nearest available frame on this camera within half a cadence of t.
    A replay can restrict the cached listing to files already delivered."""
    best = None
    for d in sorted({(t - inst.cadence / 2).date(), (t + inst.cadence / 2).date()}):
        key = (inst.key, d)
        if key not in _LISTING or d >= datetime.now(timezone.utc).date() - timedelta(days=1):  # today's still growing
            _LISTING[key] = [(datetime.strptime(inst.name_re.search(p.name).group(1), "%Y%m%dT%H%M%S"), p)
                             for p in (inst.frames_dir / f"{d:%Y/%m/%d}").glob(inst.glob())
                             if inst.name_re.search(p.name)]
        for ft, p in _LISTING[key]:
            if (abs(ft - t) <= inst.cadence / 2 and (best is None or abs(ft - t) < abs(best[0] - t))
                    and (available is None or available(p))):
                best = (ft, p)
    return best[1] if best else None


def trial_rms(pts, templates):
    """Smallest 2-D RMS in pixels per template on the search's time
    grid. One perihelion time must fit all positions. Uses only frame
    headers, so this can also check an observer's reported positions."""
    frames = []
    for t, x, y in pts:
        path = _frame_near(INSTRUMENT, t)
        if path is None:
            return []
        wcs, h, _ = _wcs(path)
        frames.append((frame_time(path), wcs, x, h - 1 - y))
    if not frames:
        return []
    obs = orbit.observer([f[0] for f in frames], _where())
    taus = trial_offsets()
    days = [(t - frames[-1][0]) / timedelta(days=1) - taus for t, *_ in frames]
    rms = []
    for e in templates:
        ss = np.zeros(len(taus))
        for (_, wcs, x, y), dt, observer in zip(frames, days, obs):
            col, row = wcs.wcs_world2pix(*_sky(e, dt, observer), 0)
            ss += (col - x) ** 2 + (row - y) ** 2
        rms.append(float(np.sqrt(np.nanmin(ss) / len(frames))))
    return rms


def sky_points(pts, inst=None):
    """[(time, x, y)] in `inst`'s (default ours) report coordinates to
    (times, Tx, Ty) in deg, each through the WCS of that instrument's frame
    within half a cadence of it; points with no such frame on disk are
    dropped."""
    inst = inst or INSTRUMENT
    ts, tx, ty = [], [], []
    for t, x, y in pts:
        path = _frame_near(inst, t)
        if path is None:
            continue
        w, H, _ = _wcs(path)
        lon, lat = w.wcs_pix2world([[x, H - 1 - y]], 0)[0]
        ts.append(t)
        tx.append(signed_lon(lon))
        ty.append(float(lat))
    return ts, tx, ty


def orbit_of(pts):
    """The family orbit (node on NODES, perihelion argument on the node
    relation, perihelion time free) that best fits [(time, x, y)], and its
    rms in arcsec; None with fewer than 3 points on frames on disk."""
    ts, tx, ty = sky_points(pts)
    if len(ts) < 3:
        return None
    best = None
    for node in NODES:
        for ahead in (6, 24):
            e0 = orbit.Elements(T=ts[-1] + timedelta(hours=ahead), node=float(node),
                                peri=float(PERI_A + PERI_B * node), i=INCLINATION)
            e, rms = orbit.fit(ts, tx, ty, e0, _where(), free=("T",))
            if best is None or rms < best[1]:
                best = (e, rms)
    return best


# The other sunskirting groups Sungrazer files reports under, as rough
# group means (q AU; i, node, peri deg, J2000 ecliptic): starting points
# for family_rms, which frees all of them. A fit that wanders farther than
# FAMILY_ANGLE from these, or out of FAMILY_Q, isn't that group's orbit.
FAMILIES = {"Marsden": dict(q=0.047, i=26.6, node=79.5, peri=24.3),
            "Kracht": dict(q=0.046, i=13.4, node=44.1, peri=58.9),
            "Kracht2": dict(q=0.046, i=13.4, node=44.1, peri=58.9),
            "Meyer": dict(q=0.036, i=72.5, node=73.4, peri=57.4)}
FAMILY_ANGLE = 20.0
FAMILY_Q = (0.02, 0.1)
FAMILY_T_STARTS = (-48, -24, -12, -6, 0, 6, 12, 24)  # h from our first point


def family_rms(group, pts, others, inst=None):
    """The rms (arcsec) of the best orbit of `group`'s shape (FAMILIES, all
    elements free) through our points and `others` (in `inst`'s
    coordinates), each seen from its own instrument; inf when there's too
    little to fit or nothing stays that group's orbit. The Marsden comet
    of 2026-10-28, which curved through CCOR-1 after perihelion: our
    track and Boonplod's report of it fit to 7", our track alone to 5",
    our track and Ruan's fragment (another object) to 829"."""
    fam = FAMILIES[group]
    a, b = sky_points(pts), sky_points(others, inst)
    ts, tx, ty = (x + y for x, y in zip(a, b))
    if len(a[0]) < 2 or not b[0] or len(ts) < 4:
        return float("inf")
    where = [_where()] * len(a[0]) + [_where(inst)] * len(b[0])
    best = float("inf")
    for dT in FAMILY_T_STARTS:
        e0 = orbit.Elements(T=min(ts) + timedelta(hours=dT), **fam)
        try:
            e, rms = orbit.fit(ts, tx, ty, e0, where, free=("T", "q", "i", "node", "peri"))
        except Exception:  # a start the fit can't use; the others may
            continue
        off = max(abs((getattr(e, k) - fam[k] + 180) % 360 - 180) for k in ("i", "node", "peri"))
        if off <= FAMILY_ANGLE and FAMILY_Q[0] <= e.q <= FAMILY_Q[1]:
            best = min(best, rms)
    return best


def joint_rms(e, pts, others, inst=None):
    """The rms (arcsec) of one orbit, started from e with its perihelion
    time free, through our points and `others` (in `inst`'s coordinates,
    default ours), each seen from its own instrument: under SAME_RMS, one
    comet."""
    a, b = sky_points(pts), sky_points(others, inst)
    ts, tx, ty = (x + y for x, y in zip(a, b))
    if len(ts) < 3 or not b[0]:
        return float("inf")
    where = [_where()] * len(a[0]) + [_where(inst)] * len(b[0])
    return orbit.fit(ts, tx, ty, e, where, free=("T",))[1]
