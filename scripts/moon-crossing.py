"""A close-up animation of something bright and extended crossing the
field (the earthlit Moon through CCOR-1, 2026-11-08 09:30-13:15 UTC),
from the raw level 1b frames at native resolution: each frame minus the
pixelwise minimum of the previous day (the static corona and glare
cancel), lightly smoothed, cropped to a box around the crossing,
stretched like scripts/field-headroom.py (sky linear to gray 150, the
rest of the gray scale for what's above that), and enlarged with Lanczos
so the disk is a few hundred pixels across in the video.

    docker compose run --rm -T -w /srv -e PYTHONPATH=/srv -v $PWD/scripts:/srv/scripts:ro --entrypoint python kreutz scripts/moon-crossing.py --from 2026-11-08T09:00 --to 2026-11-08T13:45 --box 150 950 1560 2048 --out /data/render/moon-20261108

-> <out>/NNN.png and <out>.mp4 (ffmpeg on the host if the container
lacks it). --box is rows r0 r1 and columns c0 c1 of the crop in the
frame as stored (row 0 at the top of the array), --zoom the enlargement
(default 3), --smooth the gaussian sigma in px (default 0.8), --fps the
frame rate (default 4). --headroom X ends the headroom at X times the
top of the sky stretch instead of at the brightest pixels' 99.5th
percentile, for a box that takes in the occulter: its rim, 200,000 times
the sky, took the whole headroom in the Moon's loop of 2026-08-12 05:00
to 08-13 05:30 and left the inner corona one flat gray with the Moon lost
in it; at 40 the corona grades to white and the Moon shows against it,
earthlit where the corona is fainter than it is (beyond about 3 deg from
the Sun that day) and a silhouette where the corona is brighter.

--mark PATH ticks a point body in every frame, at the position
scripts/field-visitors.py --track BODY --json PATH gives for the frame's
time (between its times, on the line from one to the next): Mercury
through C3 on 2026-11-01..08 is one dot among the stars, all drifting the
same way. Several files tick several bodies, each with its name.

--fill N fills what the frame lacks in runs of up to N px along a column
from the px above and below (Venus's bleed line through C3, 2026-10-23
to 10-30, masked: a black bar across every frame).

--log puts the headroom on a logarithmic scale, each tenfold step the
same share of it, for what runs from a little over the sky to a thousand
times it: the eruption of 2026-11-03 in C2 was one flat white at 40
times the sky, on a straight scale, with the streamers beside it.

A pass of days: --every N shows every Nth frame, and --rolling takes
from each frame the minimum of the --background-hours before it instead
of the day before the first, which by the fourth day is another corona.

--disk PATH (the same file, of a body with a radius: the Moon) exposes
the body's disk on its own. The Moon hides the corona behind it, so the
background taken off the rest of the frame is not behind the disk, and
what is left there is the Moon less the corona: with one stretch for the
frame the disk of 2026-08-12 was a flat light gray 5 deg out (earthshine
1.4e-10 above the sky in a headroom of 6e-10), black inside 3 deg where
the corona is the brighter, and black maria on gray highlands between.
Inside the disk the least-squares plane through the disk is taken off
instead (the corona that was taken off and isn't there, and its slope
across the disk; with it goes any slope of the Moon's own, the same in
every frame), and what is left is shown on one scale for all frames: from
the 1st to the 99.7th percentile of a whole disk (the median of each over
the frames), gray DISK_LO to white. The frame as it was read, less its
median, does as well in the open field and not beside the pylon, where
the frame steps by more than the Moon's whole range along a line the
background has too. The disk is where the ephemeris puts it, moved to
where its limb is in the frame (the steepest ring of about that radius
within DISK_SHIFT px, then the circle through the limb's step along 90
rays from there), the moves smoothed over the frames and carried across
those where less than half the limb shows. Where the background is over
GLARE_MAX times the disk's range (beside the pylon and the occulter's
rim) there is no Moon to show under the glare's noise, and the disk fades
to one plain gray, its plane's, by twice that. Its edge is feathered over 2
px, and the 3 px outside it take the brighter of themselves and the frame
5 px farther out (the limb's blur, and a px of misfit, left a dark arc of
the silhouette along one side).

A background frame whose level over the box (its median) is under
DARK_FRAME of the frames' median level is left out of the minimum:
GOES-19 passes through Earth's shadow around 04:45 UTC each day near the
equinoxes, and the frames of 2026-10-09 04:30-05:00 read 0.6 to 0.85 of
the rest, so the minimum was the shadow and took nothing of the glare off
the frames of 10-10 (the frames either side of the shadow are up to 2.9
times brighter instead, the Sun through Earth's limb). Of the frames
shown, CCOR-1's under DARK_FRAME or over GLARE_FRAME of their median
level are left out, so a pass can run through the shadow; --all-frames
keeps them, for what happens in that hour (the satellite glint of
2026-10-21 05:30-06:30 and the ghost that came back at 05:15 for days
are both in it).
"""
import argparse
import json
import subprocess
import sys
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, gaussian_filter, map_coordinates, median_filter
from scipy.signal import fftconvolve

warnings.simplefilter("ignore")

from kreutz.frames import INSTRUMENT, frame_paths, frame_time, load  # noqa: E402

MARK = (255, 220, 90)  # the ticks' color, as kreutz/style.py
MARK_GAP, MARK_LEN = 16, 8  # px in the enlarged frame from the body to each tick, and the tick's length
GLARE_FRAME = 1.1  # of the shown frames' median level: one over this has the Sun in Earth's limb
FILL_GROW = 2  # px either side of a filled gap that are filled with it
FLOODED = 5  # times the frames' median spread from sky to 90th percentile: a frame over this is left out
DARK_FRAME = 0.9  # of the background frames' median level: one under this is in Earth's shadow
DISK_LO = 110  # gray of the darkest of the disk (the sky stretch ends at --top)
# px the disk may be moved from the ephemeris to its limb in the frame: on 2026-08-12 the limb was 8 to
# 14 px from where GOES-19 at 75.2 W and the frame's WCS put the Moon, the same way all the way round
DISK_SHIFT = 45
DISK_PAD = 6  # px of frame kept around that
DISK_RADII = (-2, -1, 0, 1, 2, 3)  # px about the ephemeris radius the limb is tried at
LIMB_RAYS, LIMB_REACH = 90, 7  # rays the limb is measured along, and px either side of the radius it is looked for
RIM, RIM_FROM = 3, 5  # px outside the limb that take the brighter of themselves and the frame this much farther out
GLARE_MAX = 20  # times the disk's range from dark to light: where the background is over this the disk is shown plain
DEAD = 0.05  # of the background's median: under this there is no frame (behind the occulter and its pylon)
DISK_INNER = 3  # px inside the limb the disk is measured (its level, slope and scale)


def _plane(v, yy, xx, use):
    """The least-squares plane through v where `use`, once more without what lies 3 sigma off it."""
    A = np.stack([np.ones(use.sum()), yy[use], xx[use]], axis=1)
    c = np.linalg.lstsq(A, v[use], rcond=None)[0]
    res = v[use] - A @ c
    keep = np.abs(res - np.median(res)) <= 3 * 1.4826 * np.median(np.abs(res - np.median(res))) + 1e-30
    if keep.sum() >= 50:
        c = np.linalg.lstsq(A[keep], v[use][keep], rcond=None)[0]
    return c[0] + c[1] * yy + c[2] * xx


def _limb(sub, seen, cy, cx, R):
    """(row, col, radius, points kept) of the circle through the limb about (cy, cx): along LIMB_RAYS rays
    the radius within LIMB_REACH px of R where the frame steps most, and the least-squares circle through
    those, twice more without the points over 1.5 px off it. Every ray counts the same, so a limb that
    is sharp on the side toward the Sun and faint on the other doesn't pull the circle (the steepest
    ring of the ephemeris radius sat 2-3 px toward the sharp side and left a sliver of the Moon out)."""
    rr = np.arange(R - LIMB_REACH, R + LIMB_REACH + 0.25, 0.5)
    pts = []
    filled = np.where(np.isfinite(sub), sub, np.nanmedian(sub))
    for th in np.linspace(0, 2 * np.pi, LIMB_RAYS, endpoint=False):
        y, x = cy + rr * np.sin(th), cx + rr * np.cos(th)
        if map_coordinates(seen.astype(float), [y, x], order=1, cval=0.0).min() < 0.99:
            continue
        prof = gaussian_filter(map_coordinates(filled, [y, x], order=1), 1.5)
        i = int(np.argmax(np.abs(np.gradient(prof))[2:-2])) + 2
        pts.append((y[i], x[i]))
    if len(pts) < LIMB_RAYS // 2:
        return None
    pts = np.array(pts)
    for _ in range(3):
        A = np.stack([2 * pts[:, 0], 2 * pts[:, 1], np.ones(len(pts))], axis=1)
        a, b, c = np.linalg.lstsq(A, (pts ** 2).sum(axis=1), rcond=None)[0]
        rad = np.sqrt(max(c + a * a + b * b, 0))
        keep = np.abs(np.hypot(pts[:, 0] - a, pts[:, 1] - b) - rad) <= 1.5
        if keep.sum() < LIMB_RAYS // 2:
            return None
        pts = pts[keep]
    return a, b, rad, len(pts)


def disk_layers(args, paths, cube, bg, origin):
    """{frame index: ((row slice, col slice), gray levels, weights)} of the
    body's disk exposed on its own, for the frames it is in."""
    r0, c0 = origin
    track = json.loads(args.disk.read_text())
    tt = np.array([datetime.fromisoformat(m["time"]).timestamp() for m in track])
    H, W = cube.shape[1:]
    # behind the occulter and its pylon the frames hold 0 or a fill of 1e-14 where they aren't NaN, the
    # darkest sky 2.6e-11: no frame there
    dead = ~(bg > DEAD * np.nanmedian(bg[bg > 0]))
    found = {}
    for k, p in enumerate(paths):
        t = frame_time(p).timestamp()
        if not (len(tt) and tt[0] <= t <= tt[-1]):
            continue
        row, col, R = (float(np.interp(t, tt, [m[key] for m in track])) for key in ("row", "col", "radius"))
        row, col = row - r0, col - c0
        pad = R + DISK_SHIFT + DISK_PAD
        ya, yb, xa, xb = int(max(0, row - pad)), int(min(H, row + pad + 1)), int(max(0, col - pad)), int(min(W, col + pad + 1))
        if R <= 0 or yb - ya < 8 or xb - xa < 8:
            continue
        sub = np.where(dead[ya:yb, xa:xb], np.nan, cube[k, ya:yb, xa:xb])
        ok = np.isfinite(sub)
        if ok.mean() < 0.1:
            continue
        # the limb: the steepest ring in the frame less its background (the corona's own slope and the
        # occulter's rim are in the background), as the mean slope along the ring
        gy, gx = np.gradient(np.where(ok, sub, np.nanmedian(sub)))
        seen = ~binary_dilation(~ok, iterations=3)
        edge = np.where(seen, np.hypot(gy, gx), 0.0)
        yy, xx = np.mgrid[ya:yb, xa:xb]
        near = np.hypot(yy - row, xx - col) <= DISK_SHIFT
        best = None
        for dr in DISK_RADII:
            n = int(R + dr) + 3
            ky, kx = np.mgrid[-n:n + 1, -n:n + 1]
            ring = (np.abs(np.hypot(ky, kx) - R - dr) <= 1.5).astype(float)
            total = fftconvolve(edge, ring, mode="same")
            count = fftconvolve(seen.astype(float), ring, mode="same")
            score = np.where((count >= 0.4 * ring.sum()) & near, total / np.maximum(count, 1), -np.inf)
            if not np.isfinite(score).any():
                continue
            y, x = np.unravel_index(np.argmax(score), score.shape)
            if best is None or score[y, x] > best[0]:
                # to a fraction of a px: the scores' centre of mass over the 5x5 about the peak
                w = score[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
                wy, wx = np.mgrid[max(0, y - 2):max(0, y - 2) + w.shape[0], max(0, x - 2):max(0, x - 2) + w.shape[1]]
                w = np.where(np.isfinite(w), w, 0.0)
                w = np.clip(w - w[w > 0].min(), 0, None) if (w > 0).any() else w
                cy, cx = ((wy * w).sum() / w.sum(), (wx * w).sum() / w.sum()) if w.sum() > 0 else (y, x)
                best = (score[y, x], ya + cy - row, xa + cx - col, dr)
        if best:
            fit = _limb(sub, seen, row + best[1] - ya, col + best[2] - xa, R + best[3])
            best = (fit[3], ya + fit[0] - row, xa + fit[1] - col, fit[2] - R) if fit and abs(fit[2] - R) <= 4 else None
        found[k] = dict(row=row, col=col, R=R, box=(ya, yb, xa, xb), sub=sub, fit=best)
    if not found:
        return {}
    ks = sorted(found)
    fits = [k for k in ks if found[k]["fit"]]
    if fits:
        sh = np.array([[np.interp(k, fits, [found[f]["fit"][i] for f in fits]) for i in (1, 2)] for k in ks])
        sh = gaussian_filter(median_filter(sh, size=(7, 1), mode="nearest"), (2, 0), mode="nearest")
        grow = float(np.median([found[f]["fit"][3] for f in fits]))
    else:
        sh, grow = np.zeros((len(ks), 2)), 0.0
    for k, (dy, dx) in zip(ks, sh):
        f = found[k]
        ya, yb, xa, xb = f["box"]
        f["yy"], f["xx"] = np.mgrid[ya:yb, xa:xb].astype(float)
        f["R"] += grow
        f["center"] = (f["row"] + dy, f["col"] + dx)
        f["r"] = np.hypot(f["yy"] - f["row"] - dy, f["xx"] - f["col"] - dx)
        f["bg"] = bg[ya:yb, xa:xb]
        f["inner"] = (f["r"] <= f["R"] - DISK_INNER) & np.isfinite(f["sub"])

    def flatten(usable_of):
        """Each frame's disk less its own plane over its usable px, and that's 1st and 99.7th percentile."""
        levels, part = {}, {}
        for k in ks:
            f = found[k]
            use = usable_of(f)
            part[k] = use.sum() / (np.pi * (f["R"] - DISK_INNER) ** 2)
            if use.sum() < 50:  # all of it in the glare: plain
                f["flat"] = np.zeros_like(f["sub"])
                continue
            # what the Moon hides is in the background that was taken off: the disk less its own plane
            # (less its own median where too little of it shows to tell a slope)
            f["flat"] = f["sub"] - (_plane(f["sub"], f["yy"], f["xx"], use) if part[k] >= 0.5 else np.median(f["sub"][use]))
            levels[k] = np.percentile(f["flat"][use], [1, 99.7])
        return levels, part

    # the scale: each whole disk's own 1st and 99.7th percentile, and the median of those over the frames
    # where the glare behind it is least (the darker half)
    levels, part = flatten(lambda f: f["inner"])
    whole = [k for k in ks if part[k] >= 0.7 and k in levels]
    glare = {k: np.nanmax(found[k]["bg"][found[k]["inner"]]) for k in whole}
    dark = [k for k in whole if glare[k] <= np.median(list(glare.values()))]
    lo, hi = np.median([levels[k] for k in dark], axis=0) if dark else (0.0, 1.0)
    # and again over the px where the glare leaves a Moon to show: the background climbs from 7e-10 at
    # 165 px from the pylon to 2e-8 at 15 and 2.5e-6 at its edge, its noise half a percent of it, against
    # a disk of 1.6e-10 from maria to highlands, and no plane fits that climb
    limit = GLARE_MAX * (hi - lo)
    levels, part = flatten(lambda f: f["inner"] & (f["bg"] <= limit))
    whole = [k for k in ks if part[k] >= 0.7 and k in levels]
    for k, (dy, dx) in list(zip(ks, sh))[::6]:
        print(f"  {frame_time(paths[k]):%m-%d %H:%M}  limb {dy:+.1f} rows {dx:+.1f} cols from the ephemeris", flush=True)
    print(f"disk: in {len(ks)} frames, whole in {len(whole)}; its limb {np.median(np.hypot(*sh.T)):.1f} px from the ephemeris in the "
          f"median, {np.hypot(*sh.T).max():.1f} at most, measured in {len(fits)}, radius {grow:+.1f} px; {lo:.3g}..{hi:.3g} about its plane -> {DISK_LO}..255", flush=True)
    out = {}
    mid = DISK_LO + (255 - DISK_LO) * float(np.clip(-lo / (hi - lo), 0, 1))  # the gray of the disk's plane
    for k in ks:
        f = found[k]
        if "flat" not in f:
            continue
        ya, yb, xa, xb = f["box"]
        gray = DISK_LO + (255 - DISK_LO) * np.clip((f["flat"] - lo) / (hi - lo), 0, 1)
        w = np.clip((f["R"] - 0.5 - f["r"]) / 2 + 0.5, 0, 1)
        w[~np.isfinite(f["sub"])] = 0
        shown = np.nan_to_num(np.clip(2 - f["bg"] / limit, 0, 1))
        gray = gray * shown + mid * (1 - shown)
        # the rim: the px just outside the limb, and from where to fill them (RIM_FROM px farther out)
        cy, cx = f["center"]
        yy, xx = f["yy"], f["xx"]
        rim = (f["r"] > f["R"] - 1.5) & (f["r"] <= f["R"] + RIM)
        k_out = (f["r"][rim] + RIM_FROM) / np.maximum(f["r"][rim], 1e-6)
        src = np.stack([cy + (yy[rim] - cy) * k_out - ya, cx + (xx[rim] - cx) * k_out - xa])
        out[k] = ((slice(ya, yb), slice(xa, xb)), np.nan_to_num(gray), w, rim, src)
    return out


def filled(d, most):
    """d with its gaps of up to `most` px along a column filled on the line from the px above the gap
    to the px below it: the bleed line of a saturated planet, masked in the frame, is a bar a few px
    thick across the field, and what was under it is gone, but the sky either side of it carries over."""
    ok = np.isfinite(d)
    rows = np.arange(d.shape[0])[:, None]
    # the px beside a gap that short go with it: the two rows either side of the bleed line's mask read low
    up = np.maximum.accumulate(np.where(ok, rows, -1), axis=0)
    down = np.minimum.accumulate(np.where(ok, rows, d.shape[0])[::-1], axis=0)[::-1]
    short = ~ok & (up >= 0) & (down < d.shape[0]) & (down - up - 1 <= most)
    ok = ok & ~binary_dilation(short, structure=np.ones((2 * FILL_GROW + 1, 1), bool))
    most = most + 2 * FILL_GROW
    up = np.maximum.accumulate(np.where(ok, rows, -1), axis=0)
    down = np.minimum.accumulate(np.where(ok, rows, d.shape[0])[::-1], axis=0)[::-1]
    gap = ~ok & (up >= 0) & (down < d.shape[0]) & (down - up - 1 <= most)
    a = np.take_along_axis(d, np.clip(up, 0, None), axis=0)
    b = np.take_along_axis(d, np.clip(down, None, d.shape[0] - 1), axis=0)
    w = (rows - up) / np.maximum(down - up, 1)
    return np.where(gap, a + (b - a) * w, d)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--from", dest="start", type=datetime.fromisoformat, required=True)
    ap.add_argument("--to", dest="end", type=datetime.fromisoformat, required=True)
    ap.add_argument("--box", type=int, nargs=4, metavar=("R0", "R1", "C0", "C1"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--zoom", type=int, default=3)
    ap.add_argument("--smooth", type=float, default=0.8)
    ap.add_argument("--fps", type=int, default=4)
    ap.add_argument("--top", type=int, default=150, help="gray level where the sky stretch ends (default 150)")
    ap.add_argument("--background-hours", type=float, default=24.0)
    ap.add_argument("--headroom", type=float, help="white at this many times the top of the sky stretch")
    ap.add_argument("--log", action="store_true", help="the headroom on a logarithmic scale")
    ap.add_argument("--mark", type=Path, nargs="+", default=[], help="positions to tick, from field-visitors.py --track BODY --json")
    ap.add_argument("--every", type=int, default=1, help="show every Nth frame")
    ap.add_argument("--fill", type=int, default=0, help="fill gaps of up to this many px along a column from the px either side")
    ap.add_argument("--all-frames", action="store_true", help="keep the frames far off the rest in level (CCOR-1's in Earth's shadow and its glare)")
    ap.add_argument("--rolling", action="store_true", help="background: the minimum of the --background-hours before each frame")
    ap.add_argument("--disk", type=Path, help="the same file for a body with a disk: expose the disk on its own")
    args = ap.parse_args()
    r0, r1, c0, c1 = args.box
    paths = frame_paths(args.start, args.end)[::args.every]
    if not paths:
        raise SystemExit("no frames to show")

    def smoothed(d):
        if args.fill:
            d = filled(d, args.fill)
        bad = ~np.isfinite(d)
        s = gaussian_filter(np.nan_to_num(d), args.smooth) if args.smooth else np.nan_to_num(d)
        s[bad] = np.nan
        return s
    subs, level = [], []
    if args.rolling:
        # a pass of days: the day before the first frame isn't the corona of the last. Each frame less the
        # minimum of the frames (every Nth too) of the hours before it; a dim one is left out as below
        before = frame_paths(args.start - timedelta(hours=args.background_hours), args.start - timedelta(seconds=1))[::args.every]
        if not before:
            raise SystemExit("no frames before the first for its background")
        window = [(frame_time(p), load(p)[0][r0:r1, c0:c1].astype(np.float32)) for p in before]
        typical = np.median([np.nanmedian(d[::4, ::4]) for _, d in window])
        window = [(t, d) for t, d in window if np.nanmedian(d[::4, ::4]) >= DARK_FRAME * typical]
        bg = None
        for p in paths:
            d = load(p)[0][r0:r1, c0:c1].astype(np.float32)
            level.append(np.nanmedian(d[::4, ::4]))
            window = [(t, w) for t, w in window if t >= frame_time(p) - timedelta(hours=args.background_hours)]
            if window:
                # the third lowest, not the lowest, where there are frames enough: one frame a little low all
                # over (not low enough to be left out) is the minimum of every px for a day after it
                stack = np.stack([w for _, w in window])
                k = min(2, len(stack) // 3)
                bg = np.partition(np.where(np.isfinite(stack), stack, np.inf), k, axis=0)[k]
                bg[~np.isfinite(bg)] = np.nan
            subs.append(smoothed(d - bg))
            if level[-1] >= DARK_FRAME * typical:
                window.append((frame_time(p), d))
        print(f"background: for each frame the minimum of the {args.background_hours:g} hours before it", flush=True)
    else:
        bg_paths = frame_paths(args.start - timedelta(hours=args.background_hours), args.start - timedelta(seconds=1))
        if not bg_paths:
            raise SystemExit("no frames before the first for the background")
        bgs = [load(p)[0][r0:r1, c0:c1].astype(np.float32) for p in bg_paths]
        level_bg = np.array([np.nanmedian(d[::4, ::4]) for d in bgs])
        lit = level_bg >= DARK_FRAME * np.median(level_bg)
        bg = None
        for d in (d for d, ok in zip(bgs, lit) if ok):
            bg = d if bg is None else np.fmin(bg, d)
        del bgs
        print(f"background: the minimum of {lit.sum()} frames" + (f", {(~lit).sum()} dim ones left out" if not lit.all() else ""), flush=True)
        for p in paths:
            d = load(p)[0][r0:r1, c0:c1].astype(np.float32)
            level.append(np.nanmedian(d[::4, ::4]))
            subs.append(smoothed(d - bg))
    if not args.all_frames:
        # GOES-19's own shadow passage; an L1 instrument has none, and only a frame far off the rest goes
        # (C3's of 2026-11-23/24 in the Scorpius pass: a stretch flooded white)
        low, high = (DARK_FRAME, GLARE_FRAME) if INSTRUMENT.key == "ccor1" else (0.5, 1.5)
        level = np.array(level) / np.median(level)
        lit = (level >= low) & (level <= high)
        if not lit.all():
            print(f"{(~lit).sum()} frames left out, their level under {low} or over {high} of the median "
                  f"(CCOR-1: Earth's shadow and the glare either side of it)", flush=True)
            paths, subs = [p for p, ok in zip(paths, lit) if ok], [s for s, ok in zip(subs, lit) if ok]
    if not args.all_frames and len(subs) > 8:
        # and a frame its background doesn't fit: SOHO turns half round every three months (2026-11-23
        # in the Scorpius pass), the pylon and the vignetting with it, and for a day after the hours
        # before are another picture: a tenth of the frame or more is FLOODED times as far above the
        # sky as in the rest
        high = np.array([np.nanpercentile(s[::4, ::4], 90) - np.nanmedian(s[::4, ::4]) for s in subs])
        fine = high <= FLOODED * np.median(high)
        if not fine.all():
            print(f"{(~fine).sum()} frames left out, flooded where their background doesn't fit", flush=True)
            paths, subs = [p for p, ok in zip(paths, fine) if ok], [s for s, ok in zip(subs, fine) if ok]
    cube = np.stack(subs)
    v = cube[np.isfinite(cube)]
    med = np.median(v)
    sig = np.median(np.abs(v - med)) / 0.6745
    lo, hi = med - 2 * sig, med + 10 * sig
    over = v[v > hi]
    top = hi * args.headroom if args.headroom else float(np.percentile(over, 99.5)) if over.size else hi
    print(f"sky {lo:.3g}..{hi:.3g} -> 0..{args.top}; headroom to {top:.3g} -> 255 ({top / hi:.0f}x)", flush=True)
    disks = disk_layers(args, paths, cube, bg, (r0, c0)) if args.disk else {}
    marks = []
    for f in args.mark:
        pts = json.loads(f.read_text())
        marks.append((pts[0].get("name", f.stem), np.array([datetime.fromisoformat(m["time"]).timestamp() for m in pts]),
                      [m["row"] for m in pts], [m["col"] for m in pts]))
    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("*.png"):
        old.unlink()
    for k, (p, a) in enumerate(zip(paths, cube)):
        img = np.clip((a - lo) / (hi - lo), 0, 1) * args.top
        m = a > hi
        if args.log:
            img[m] = args.top + (255 - args.top) * np.clip(np.log(a[m] / hi) / np.log(top / hi), 0, 1)
        else:
            img[m] = args.top + (255 - args.top) * np.clip((a[m] - hi) / (top - hi), 0, 1)
        if k in disks:
            (ys, xs), gray, w, rim, src = disks[k]
            win = np.nan_to_num(img[ys, xs])
            win[rim] = np.maximum(win[rim], map_coordinates(win, src, order=1, mode="nearest"))
            img[ys, xs] = win * (1 - w) + gray * w
        img8 = np.where(np.isfinite(a), img, 0).astype(np.uint8)[::-1]  # north up
        im = Image.fromarray(img8)
        im = im.resize((im.width * args.zoom, im.height * args.zoom), Image.LANCZOS).convert("RGB")
        draw = ImageDraw.Draw(im)
        draw.text((6, 4), f"{frame_time(p):%Y-%m-%d %H:%M} UTC", fill=(255, 255, 255))
        t = frame_time(p).timestamp()
        for name, mt, rows, cols in marks:
            if not mt[0] <= t <= mt[-1]:
                continue
            row, col = np.interp(t, mt, rows), np.interp(t, mt, cols)
            if r0 <= row < r1 and c0 <= col < c1:
                x, y = (col - c0 + 0.5) * args.zoom, (r1 - 1 - row + 0.5) * args.zoom
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    draw.line([(x + dx * MARK_GAP, y + dy * MARK_GAP), (x + dx * (MARK_GAP + MARK_LEN), y + dy * (MARK_GAP + MARK_LEN))],
                              fill=MARK, width=1)
                if len(marks) > 1:
                    draw.text((x + MARK_GAP + 2, y - MARK_GAP - MARK_LEN - 4), name.capitalize(), fill=MARK)
        im.save(args.out / f"{k:03d}.png")
    mp4 = args.out.with_suffix(".mp4")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i", str(args.out / "%03d.png"),
           "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2,format=yuv420p", "-c:v", "libx264", "-crf", "18",
           "-movflags", "+faststart", str(mp4)]
    try:
        subprocess.run(cmd, check=True)
        print(f"{len(paths)} frames -> {args.out}/ and {mp4}")
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"{len(paths)} frames in {args.out}/; ffmpeg failed or is missing here ({e}); run on the host:\n  "
              + " ".join(cmd))


if __name__ == "__main__":
    sys.exit(main())
