"""Pictures for manual review. No predictions are used as measurements."""

import base64
import io
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .evaluate import own_report_xy
from .frames import CADENCE as FRAME, INSTRUMENT
from .stackcheck import line_through, span as stack_span

C2_LATER = 5


def steady_path(ch):
    """Fit the intercept at the shared velocity. A slope from two rounded
    endpoints can drift several pixels by the start of their stacks."""
    a, b = ch
    x = (a["x"] + a["vx"] + b["x"]) / 2
    y = (a["y"] + a["vy"] + b["y"]) / 2
    last = datetime.fromisoformat(b["time"])

    def where(t):
        k = (t - last) / FRAME
        return x + b["vx"] * k, y + b["vy"] * k

    return where


def path_span(track, method):
    """Use the same path and exposures for selection and inspection."""
    start, end = stack_span(track, n_stacked=12 if method == "earlier" else None)
    where = steady_path(track) if method == "steady" else line_through(track)
    return start, end, where


def exposures(seq, track, method):
    start, end, where = path_span(track, method)
    if method == "later":
        end = seq.times[seq.index(end) + C2_LATER]
    return [i for i, t in enumerate(seq.times) if start <= t <= end][-16:], where


def tile(img, r, c, half=40):
    """The (2*half+1)-square crop of img centred on (r, c), NaN where it
    runs off the frame. A plain slice with a negative start wraps around
    and comes back empty, which failed the animation of every alert within
    40 px of an edge (2026-10-15 01:30, (1544,1867))."""
    out = np.full((2 * half + 1, 2 * half + 1), np.nan, np.float32)
    r0, r1 = max(r - half, 0), min(r + half + 1, img.shape[0])
    c0, c1 = max(c - half, 0), min(c + half + 1, img.shape[1])
    if r0 < r1 and c0 < c1:
        out[r0 - (r - half):r1 - (r - half), c0 - (c - half):c1 - (c - half)] = img[r0:r1, c0:c1]
    return out


TICK_SEEN, TICK_GUESS = 255, 128  # animation: the mark in a frame the search covered, and in an earlier one


def display_tile(crop, high, tick):
    """Stretch and orient an 81 px crop. Marks never enter a stack."""
    v = np.nanpercentile(crop, [1, high]) if np.isfinite(crop).any() else np.zeros(2)
    t = np.clip((np.nan_to_num(crop, nan=v[0]) - v[0]) / (v[1] - v[0] + 1e-30) * 255, 0, 255)
    t = np.flipud(t.astype(np.uint8))  # as displayed: north up
    if tick is not None:
        t[40, 34:38] = t[40, 44:48] = tick
    return t


def aligned_map(maps):
    """Visual aid only. Require coverage in at least 3/4 of the frames
    at each pixel. Remove the brightest finite value before scaling the
    sum by the square root of the remaining count."""
    valid = np.isfinite(maps)
    n = valid.sum(axis=0)
    total = np.where(valid, maps, 0).sum(axis=0, dtype=float)
    peak = np.max(maps, axis=0, where=valid, initial=-np.inf)
    ok = (n >= 2) & (n * 4 >= len(maps) * 3)
    out = np.full(n.shape, np.nan)
    out[ok] = (total[ok] - peak[ok]) / np.sqrt(n[ok] - 1)
    return out


def review_frames(seq, track, method):
    """Blink the exposures at the predictions used for the review.
    The fixed right panel sums the aligned maps, dropping each pixel's
    brightest exposure. It reuses the same data as the moving panels.
    Use timestamps: frame indices in successive windows can be identical
    as old exposures leave the watcher's rolling buffer."""
    indices, where = exposures(seq, track, method)
    crops = []
    for i in indices:
        x, y = where(seq.times[i])
        r, c = (round(v) for v in seq.report_to_rc(x, y))
        crops.append((tile(seq.raw(i), r, c), tile(seq.significance(i), r, c)))
    maps = np.stack([sig for _, sig in crops])
    aligned = display_tile(aligned_map(maps), 99.9, TICK_SEEN)
    font = ImageFont.load_default(size=16)
    frames = []
    for i, (raw, sig) in zip(indices, crops):
        panels = [display_tile(raw, 99.5, TICK_SEEN), display_tile(sig, 99.7, TICK_SEEN), aligned]
        image = Image.fromarray(np.hstack(panels)).resize((729, 243), Image.Resampling.NEAREST)
        frame = Image.new("L", (729, 296))
        frame.paste(image, (0, 26))
        draw = ImageDraw.Draw(frame)
        for col, label in enumerate(("Raw", "Significance", "Aligned, peak removed")):
            draw.text((121 + 243 * col, 13), label, anchor="mm", font=font, fill=255)
        x, y = own_report_xy(seq.times[i], *where(seq.times[i]))
        caption = f"{seq.times[i]:%Y-%m-%d %H:%M} UTC      Predicted center ({x:.0f}, {y:.0f})"
        draw.text((364, 282), caption, anchor="mm", font=font, fill=255)
        frames.append(frame)
    return frames


def field_data(seq, track, method):
    """Fixed crops for blinking and manual measurements, with no ticks.
    Frame times and upper-left pixel coordinates suffice to map a click
    back to the detector. No fitted positions are sent to the viewer."""
    indices, where = exposures(seq, track, method)
    xy = np.array([where(seq.times[i]) for i in indices])
    center = np.rint((xy.max(axis=0) + xy.min(axis=0)) / 2).astype(int)
    r, c = seq.report_to_rc(*center)
    half = min(160, max(56, int(np.ceil(np.ptp(xy, axis=0).max() / 2)) + 28))
    raw = np.stack([tile(seq.raw(i), r, c, half) for i in indices])
    sig = np.stack([tile(seq.significance(i), r, c, half) for i in indices])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # pixels outside the field
        diff = raw - np.nanmedian(raw, axis=0)

    def panel(cube):
        # One stretch per view across the whole sequence. Reserve 0 for
        # missing pixels so the viewer can reject clicks off the detector.
        valid = np.isfinite(cube)
        lo, hi = np.percentile(cube[valid], [1, 99.7]) if valid.any() else (0., 1.)
        out = np.zeros(cube.shape, dtype=np.uint8)
        out[valid] = np.clip((cube[valid] - lo) * (254 / max(hi - lo, 1e-20)) + 1, 1, 255)
        return np.flip(out, axis=1).reshape(-1, cube.shape[2])

    # A single grayscale sheet keeps the review portable, even over
    # file://. At most 16 rows of 321 px each, with three views per row.
    sheet = Image.fromarray(np.hstack([panel(a) for a in (sig, diff, raw)]))
    buf = io.BytesIO()
    sheet.save(buf, format="PNG", compress_level=2)
    origin = (center - half).tolist()
    data: dict = {"times": [seq.times[i].isoformat(timespec="seconds") for i in indices],
                  "origin": origin, "side": 2 * half + 1,
                  "png": base64.b64encode(buf.getvalue()).decode("ascii")}
    if INSTRUMENT.source == "lasco":
        # The search rotates LASCO to solar north up. Map clicks back to
        # SOHO's displayed pixels with the form's own affine transform.
        data["axes"] = [report_axes(seq.times[i], *origin) for i in indices]
    return data


def report_axes(t, x, y):
    o = np.array(own_report_xy(t, x, y))
    dx = own_report_xy(t, x + 1, y) - o
    dy = own_report_xy(t, x, y + 1) - o
    return [o.tolist(), dx.tolist(), dy.tolist()]


def write(seq, track, path, method):
    frames = review_frames(seq, track, method)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=400, loop=0)
    try:
        data = field_data(seq, track, method)
        template = Path(__file__).with_name("review.html").read_text()
        if INSTRUMENT.source == "lasco":
            template = template.replace("CCOR-2", INSTRUMENT.label).replace("Full image pixels", "SOHO image pixels")
        path.with_suffix(".html").write_text(template.replace("/*EXPOSURES*/null", json.dumps(data)))
    except Exception as e:
        print(f"review field unavailable: {e}", file=sys.stderr)
