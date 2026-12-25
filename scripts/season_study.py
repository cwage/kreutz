"""Look for motion in six actual LASCO exposures near each reported track.

This is a targeted recovery experiment. It uses no seasonal prior, orbit
template or lane mask. It never runs a watcher or writes its caches.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import warnings

from astropy.io import fits
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from kreutz.instrument import INSTRUMENTS
from kreutz.lasco import star_drift
from scripts.season_frames import N, PAD, ROOT, SOURCES, detector_xy


SIDE = 208
STEP = 12 * 60
MIN_SCORE = 5.5
MIN_CONTROLS = 24
MIN_HITS = 4
GRID = np.mgrid[-5:6, -5:6].reshape(2, -1).T * 14
OFFSETS = np.vstack(([0, 0], GRID[np.any(GRID != 0, axis=1)]))
Y, X = np.mgrid[:SIDE, :SIDE].astype(float)


def load_frame(path: Path, origin):
    """Sample the same fixed, north-up patch in each exposure, y down."""
    with np.load(path, allow_pickle=False) as f:
        h = fits.Header.fromstring(str(f["header"]))
        if (h["NAXIS1"], h["NAXIS2"]) != (1024, 1024):
            raise ValueError(f"unexpected detector size in {path}")
        raw = f["pixels"].astype(np.float32)
        if raw.shape != (2 * PAD, 2 * PAD):
            raise ValueError(f"unexpected cutout size in {path}")
        col, row = f["origin"]
    image = (raw - h["OFFSET"]) / h["EXPTIME"]
    image[(raw <= 0) | (raw >= 16380)] = np.nan
    c, r = detector_xy(h, X + origin[0], Y + origin[1])
    return map_coordinates(image, (r - row, c - col), order=1, cval=np.nan), h


def smooth(image, sigma, minimum=0.75):
    """Gaussian mean on valid pixels only, masking poorly covered edges."""
    good = np.isfinite(image)
    mass = gaussian_filter(good.astype(np.float32), sigma)
    mean = gaussian_filter(np.where(good, image, 0), sigma) / np.maximum(mass, 1e-6)
    return np.where(mass >= minimum, mean, np.nan)


def shift(img, dx, dy):
    return map_coordinates(img, (Y + dy, X + dx), order=1, cval=np.nan)


def cleaned(images, drift):
    """Remove diffuse corona and the star-aligned temporal median. Units
    are local residual scales, not independent Gaussian probabilities."""
    filtered = []
    for img in images:
        v = img.copy()
        v[v <= 0.1 * np.nanmedian(img)] = np.nan
        z = smooth(v, 1.0) - smooth(v, 3.7)
        z[~np.isfinite(v)] = np.nan
        filtered.append(z)
    aligned = np.stack([shift(z, *d) for z, d in zip(filtered, drift)])
    template = np.nanmedian(aligned, axis=0)
    template[np.isfinite(aligned).sum(axis=0) < 3] = np.nan
    output = []
    for z, d in zip(filtered, drift):
        diff = z - shift(template, *-d)
        floor = max(float(np.nanmedian(abs(diff))) / 0.67449, 1e-6)
        scale = smooth(np.minimum(abs(diff), 4 * floor), 7, minimum=0.45) * np.sqrt(np.pi / 2)
        output.append(diff / np.maximum(scale, floor * 0.65))
    return np.stack(output).astype(np.float32)


def track_hint(record):
    """Predict on the short observed arc, allowing longer two-point baselines."""
    points = record["points"]
    t0 = datetime.fromisoformat(points[0][0])
    t = np.array([(datetime.fromisoformat(p[0]) - t0).total_seconds() / STEP for p in points])
    keep = t <= max(10, min(t[t > 0]))
    xy = np.array([p[1:] for p in points])
    velocity, intercept = np.polyfit(t[keep], xy[keep], 1)
    return intercept, velocity


def sequence(record, frames):
    folder = SOURCES / record["camera"] / record["id"]
    times = [datetime.fromisoformat(f["time"]) for f in frames]
    steps = np.array([(t - times[0]).total_seconds() / STEP for t in times])
    center = np.median([p[1:] for p in record["points"][:5]], axis=0)
    origin = np.rint(center).astype(int) - SIDE // 2
    images, drifts = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for f, t in zip(frames, times):
            data, h = load_frame(folder / f["file"], origin)
            images.append(data)
            vr, vc = star_drift(t, h)
            drifts.append([vc, -vr])
        drift = np.array(drifts) * (steps[:, None] - steps.mean()) * STEP / 86400
        maps = cleaned(images, drift)
    return maps, origin, steps, drift


def trials(record, steps, drift, origin):
    """Search the same small region in position and speed at each control.
    Require displacement relative to both the Sun and the drifting stars."""
    start, speed = track_hint(record)
    cam = record["camera"]
    dv = 0.5 if cam == "c2" else 0.25
    speeds = speed + dv * np.mgrid[-3:4, -3:4].reshape(2, -1).T
    span = speeds * steps[-1]
    valid = ((np.linalg.norm(span, axis=1) >= 4)
             & (np.linalg.norm(span - (drift[-1] - drift[0]), axis=1) >= 4))
    speeds = speeds[valid]
    shifts = np.mgrid[-4:5, -4:5].reshape(2, -1).T
    shifts = shifts[np.linalg.norm(shifts, axis=1) <= 4]
    pos = start - origin + speeds[:, None, :] * steps[None, :, None]
    paths = np.rint(pos[:, None, :, :] + shifts[None, :, None, :]).astype(int)
    return paths.reshape(-1, N, 2)


def score(maps, paths):
    """Drop the brightest exposure of each trial and cap each input. Compare
    with the strongest corresponding trial at each translated position."""
    if not len(paths):
        return dict(passed=False, reason="insufficient displacement")
    shape = (len(OFFSETS), len(paths))
    total = np.zeros(shape, np.float32)
    best = np.full(shape, -np.inf, np.float32)
    hits = np.zeros(shape, np.uint8)
    count = np.zeros(shape, np.uint8)
    for j, frame in enumerate(maps):
        x = OFFSETS[:, 0, None] + paths[None, :, j, 0]
        y = OFFSETS[:, 1, None] + paths[None, :, j, 1]
        inside = (x >= 0) & (x < SIDE) & (y >= 0) & (y < SIDE)
        v = frame[y.clip(0, SIDE - 1), x.clip(0, SIDE - 1)]
        good = inside & np.isfinite(v)
        count += good
        v = np.where(good, np.clip(v, -5, 8), 0)
        hits += v >= 1.5
        total += v
        np.maximum(best, v, out=best)
    values = (total - best) / np.sqrt(N - 1)
    values[count < 5] = -np.inf
    maxima = values.max(axis=1)
    controls = maxima[1:][np.isfinite(maxima[1:])]
    if not np.isfinite(maxima[0]) or len(controls) < MIN_CONTROLS:
        return dict(passed=False, reason="insufficient valid pixels", controls=len(controls))
    # When several paths saturate the clipped statistic, use the median
    # untruncated signal to place the marker on the source, not its edge.
    tied = np.flatnonzero(values[0] == maxima[0])
    candidates = paths[tied]
    x, y = candidates.transpose(2, 0, 1)
    good = (x >= 0) & (x < SIDE) & (y >= 0) & (y < SIDE)
    samples = maps[np.arange(N), y.clip(0, SIDE - 1), x.clip(0, SIDE - 1)]
    medians = np.nanmedian(np.where(good, samples, np.nan), axis=1)
    j = int(medians.argmax())
    idx = int(tied[j])
    s, n = float(maxima[0]), int(hits[0, idx])
    beaten = int(np.count_nonzero(controls >= s))
    return dict(passed=(n >= MIN_HITS and s >= MIN_SCORE and beaten == 0),
                score=round(s, 3), hits=n, controls=len(controls), beaten=beaten,
                control_max=round(float(controls.max()), 3), median=round(float(medians[j]), 2),
                xy=paths[idx].tolist())


def measure(record):
    folder = SOURCES / record["camera"] / record["id"]
    manifest = folder / "frames.json"
    frames = json.loads(manifest.read_text()) if manifest.exists() else []
    result = {k: record[k] for k in ("id", "time", "camera", "kind")}
    result["frames"] = len(frames)
    if len(frames) != N:
        return dict(result, passed=False, reason="incomplete sequence")
    maps, origin, steps, drift = sequence(record, frames)
    paths = trials(record, steps, drift, origin)
    result.update(score(maps, paths))
    reverse = score(maps[::-1], paths)
    result.update(forward=result["passed"], reverse=reverse["passed"], reverse_score=reverse.get("score"))
    if result["passed"] and "score" not in reverse:
        result.update(passed=False, reason="insufficient valid reversed pixels")
    elif result["passed"] and result["score"] <= reverse.get("score", 0):
        result.update(passed=False, reason="no advantage over reversed exposures")
    elif not result["passed"] and "score" in result:
        if result["hits"] < MIN_HITS:
            result["reason"] = "too few supporting exposures"
        elif result["score"] < MIN_SCORE:
            result["reason"] = "low score"
        else:
            result["reason"] = "nearby control equal or stronger"
    if "xy" in result:
        sky = np.array(result["xy"]) + origin
        result["xy"] = sky.tolist()
        mid = sky.mean(axis=0) - INSTRUMENTS[record["camera"]].sun_xy
        result["angle"] = round(float(np.degrees(np.arctan2(-mid[1], mid[0]))), 1)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ready", action="store_true", help="measure just the currently available sequences")
    p.add_argument("--redo", action="store_true", help="calculate the scores again")
    args = p.parse_args()
    sample = json.loads((SOURCES / "sample.json").read_text())
    scores = ROOT / "scores"
    scores.mkdir(exist_ok=True)
    out = []
    for r in sample:
        dest = scores / (r["id"] + ".json")
        if dest.exists() and not args.redo:
            row = json.loads(dest.read_text())
            if row["frames"] == N:
                out.append(row)
                continue
        if args.ready and not (SOURCES / r["camera"] / r["id"] / "frames.json").is_file():
            continue
        row = measure(r)
        dest.write_text(json.dumps(row, indent=1, allow_nan=False) + "\n")
        out.append(row)
    for cam in ("c2", "c3"):
        subset = [r for r in out if r["camera"] == cam]
        matched = [r for r in subset if r["passed"]]
        days = {r["time"][:10] for r in matched}
        control = sum(r.get("reverse", False) for r in subset)
        print(f"{cam} {len(matched)}/{len(subset)} recovered, {control} reverse, {len(days)} days",
              [sum(d[5:7] == f"{m:02d}" for d in days) for m in range(1, 13)])


if __name__ == "__main__":
    main()
