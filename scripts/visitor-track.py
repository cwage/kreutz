"""Follow one bright point through LASCO frames from a seed position and
print where it is, on the sky and in the frame, and how bright: for
identifying something odd that someone else spotted, by its track and
light curve rather than by eye.

    KREUTZ_INSTRUMENT=c3 docker compose run --rm -T -w /srv -e PYTHONPATH=/srv -v $PWD/scripts:/srv/scripts:ro --entrypoint python kreutz scripts/visitor-track.py 2026-12-15T19:00 2026-12-16T00:00 --seed 2026-12-15T20:18 241 648

The seed is the raw array's column and row (0-based, as stored: SOHO's
roll not taken out) in the frame nearest the seed time. From there the
point is followed forwards and backwards. Each frame has the median of
its neighbours (2 to 6 frames away) taken off, which removes the corona
and the stars but not something that moves a few px a frame; the
predicted place (the last two positions' motion) is searched within
--radius px for the peak, and a peak below --min-snr times the scatter
of the difference ends the track. The position is a centroid over 5x5 px,
or where the point saturates and bleeds along its row (local_bleed), the
bleed's middle row and the peak of the rows just off it.

Sky positions are helioprojective, as SOHO sees it: Tx west, Ty north,
in arcsec from the Sun's centre (CRPIX; level 0.5 puts the Sun there),
with the roll (CROTA1) taken out. Elongation from the Sun and position
angle (north through east) follow. Flux is the difference image's sum
within 4 px, in DN/s; where it bleeds ("sat") a lower limit. --json PATH
writes the rows.
"""
import argparse
import json
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
from astropy.io import fits

warnings.simplefilter("ignore")

from kreutz.frames import frame_paths  # noqa: E402
from kreutz.instrument import CURRENT as INSTRUMENT  # noqa: E402


def frame_time(h):
    return datetime.strptime(f"{h['DATE-OBS']} {h['TIME-OBS'][:8]}", "%Y/%m/%d %H:%M:%S")


def load_raw(path):
    with fits.open(path) as f:
        raw = f[0].data.astype(np.float32)
        h = f[0].header.copy()
    img = (raw - h["OFFSET"]) / h["EXPTIME"]
    return img, raw, h


def local_bleed(rawcut, pr, pc, frac=0.7, run=15):
    """Pixels of rawcut in a bleed through (pr, pc): runs along rows of run
    or more pixels at frac of the peak near there or above. lasco.bleed_mask
    wants 150 px runs at frac of the frame's maximum, for planets; a
    smaller source bleeds less far."""
    peak = rawcut[max(pr - 3, 0):pr + 4, max(pc - 3, 0):pc + 4].max()
    hot = rawcut >= frac * peak
    mask = np.zeros_like(hot)
    for r in range(max(pr - 4, 0), min(pr + 5, hot.shape[0])):
        row = np.concatenate([[False], hot[r], [False]])
        edges = np.flatnonzero(row[1:] != row[:-1])
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a >= run:
                mask[r, a:b] = True
    return mask


def measure(diff, raw, h, col, row, radius, min_snr):
    """Peak of diff near (col, row): refined position, snr, flux, saturated; or None."""
    r0, r1 = int(max(row - radius - 30, 0)), int(min(row + radius + 31, diff.shape[0]))
    c0, c1 = int(max(col - radius - 30, 0)), int(min(col + radius + 31, diff.shape[1]))
    cut = np.nan_to_num(diff[r0:r1, c0:c1])
    rr, cc = np.indices(cut.shape)
    near = np.hypot(rr + r0 - row, cc + c0 - col) <= radius
    if not near.any():
        return None
    noise = 1.4826 * np.median(np.abs(cut - np.median(cut)))
    k = np.argmax(np.where(near, cut, -np.inf))
    pr, pc = np.unravel_index(k, cut.shape)
    snr = cut[pr, pc] / noise if noise > 0 else 0.0
    if snr < min_snr:
        return None
    bleed = local_bleed(raw[r0:r1, c0:c1], pr, pc)
    near_bleed = bleed[max(pr - 4, 0):pr + 5].any()
    if near_bleed:
        # The source sits on the bleed row: its row is the bleed's middle
        # there, its column the peak of the rows just off the bleed.
        brows = np.nonzero(bleed.any(axis=1))[0]
        lo, hi = brows.min(), brows.max()
        off = np.zeros(cut.shape[1])
        for a_, b_ in ((lo - 5, lo - 1), (hi + 2, hi + 6)):
            if a_ >= 0 and b_ <= cut.shape[0]:
                off += cut[a_:b_].mean(axis=0)
        span = np.abs(np.arange(cut.shape[1]) + c0 - col) <= radius
        pc = int(np.argmax(np.where(span, off, -np.inf)))
        w = off[max(pc - 2, 0):pc + 3].clip(min=0)
        fc = c0 + max(pc - 2, 0) + (np.arange(len(w)) * w).sum() / w.sum()
        fr = r0 + (lo + hi) / 2
        sat = True
    else:
        win = cut[max(pr - 2, 0):pr + 3, max(pc - 2, 0):pc + 3].clip(min=0)
        wr, wc = np.indices(win.shape)
        tot = win.sum()
        fr = r0 + max(pr - 2, 0) + (wr * win).sum() / tot
        fc = c0 + max(pc - 2, 0) + (wc * win).sum() / tot
        sat = False
    d = np.hypot(rr + r0 - fr, cc + c0 - fc)
    flux = float(cut[d <= 4].sum())
    return float(fc), float(fr), float(snr), flux, sat


def sky(h, col, row):
    """Helioprojective (Tx, Ty) arcsec, elongation deg, PA deg."""
    rho = np.radians(h["CROTA1"])
    pc, pr = col - (h["CRPIX1"] - 1), row - (h["CRPIX2"] - 1)
    x = h["CDELT1"] * (np.cos(rho) * pc - np.sin(rho) * pr)
    y = h["CDELT2"] * (np.sin(rho) * pc + np.cos(rho) * pr)
    elong = np.hypot(x, y) / 3600
    pa = np.degrees(np.arctan2(-x, y)) % 360  # north through east (east = -x)
    return float(x), float(y), float(elong), float(pa)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start")
    ap.add_argument("end")
    ap.add_argument("--seed", nargs=3, required=True, metavar=("TIME", "COL", "ROW"))
    ap.add_argument("--radius", type=float, default=25,
                    help="search radius in px; twice this for the first step from the seed")
    ap.add_argument("--min-snr", type=float, default=20)
    ap.add_argument("--json")
    a = ap.parse_args()
    t0, t1 = datetime.fromisoformat(a.start), datetime.fromisoformat(a.end)
    tseed = datetime.fromisoformat(a.seed[0])
    paths = frame_paths(t0, t1)
    frames = []
    for p in paths:
        img, raw, h = load_raw(p)
        if img.shape != INSTRUMENT.shape:
            continue
        frames.append((frame_time(h), img, raw, h, p))
    frames.sort(key=lambda f: f[0])
    diffs = []
    for i in range(len(frames)):
        nb = [frames[j][1] for j in range(max(0, i - 6), min(len(frames), i + 7)) if abs(j - i) >= 2]
        diffs.append(frames[i][1] - np.median(nb, axis=0))
    i0 = min(range(len(frames)), key=lambda i: abs((frames[i][0] - tseed).total_seconds()))
    rows = {}

    def follow(order):
        track = []
        for i in order:
            t, img, raw, h, p = frames[i]
            if len(track) >= 2:
                (ta, ca, ra), (tb, cb, rb) = track[-2], track[-1]
                f = (t - tb).total_seconds() / (tb - ta).total_seconds()
                col, row = cb + f * (cb - ca), rb + f * (rb - ra)
            elif track:
                col, row = track[-1][1], track[-1][2]
            else:
                col, row = float(a.seed[1]), float(a.seed[2])
            m = measure(diffs[i], raw, h, col, row, a.radius * (1 if track else 2), a.min_snr)
            if m is None:
                print(f"# {t:%H:%M:%S} nothing above {a.min_snr} sigma within {a.radius} px of ({col:.0f}, {row:.0f})")
                return
            fc, fr, snr, flux, sat = m
            track.append((t, fc, fr))
            x, y, el, pa = sky(h, fc, fr)
            rows[t] = dict(time=f"{t:%Y-%m-%dT%H:%M:%S}", col=round(fc, 2), row=round(fr, 2), tx=round(x, 1),
                           ty=round(y, 1), elong=round(el, 4), pa=round(pa, 2), snr=round(snr, 1),
                           flux=round(flux, 1), sat=sat, roll=h["CROTA1"], file=Path(p).name)

    follow(range(i0, len(frames)))
    follow(range(i0, -1, -1))
    print("time                  col     row      Tx(\")    Ty(\")  elong   PA     snr    flux(DN/s) sat")
    for t in sorted(rows):
        r = rows[t]
        print(f"{r['time']}  {r['col']:6.1f}  {r['row']:6.1f}  {r['tx']:8.1f} {r['ty']:8.1f}  {r['elong']:.3f}  {r['pa']:6.2f}"
              f"  {r['snr']:6.1f}  {r['flux']:9.1f}  {'sat' if r['sat'] else ''}")
    if a.json:
        Path(a.json).write_text(json.dumps([rows[t] for t in sorted(rows)], indent=1))


if __name__ == "__main__":
    main()
