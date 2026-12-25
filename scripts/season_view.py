"""Build the independent LASCO seasons viewer and an auditable result table."""
import argparse
import base64
from collections import defaultdict
import csv
from datetime import datetime
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
import time
import urllib.request
import warnings

import numpy as np
from astropy.io import fits
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

from kreutz.instrument import INSTRUMENTS
from kreutz.reports import report_url
from scripts.season_frames import ROOT, SOURCES, N, detector_xy, get
from scripts.season_study import SIDE, load_frame, sequence


NRL = "https://sungrazer.nrl.navy.mil/"
CONFS = ["sites/sungrazer/files/confs/conf_2024.txt", "confs-Dec2024-Jan2025",
         "confs-Feb2025-CCOR1", "confs-Mar2025", "confs-AprMay2025",
         "confs-Jun-Jul2025", "confs-Jul-Aug2025"]
HALF = 624
FIELD_SIZE = 512
FIELD_INDEX = 2


def catalog_keys(lines):
    """Report IDs use the site's clock, which also appears in the NRL lists.
    Retain only unique, unambiguous Kreutz entries with a camera and exact time.
    """
    matches = defaultdict(set)
    for line in lines:
        # 2025 bulletins also have zero-padded CCOR numbers in their own table.
        m = re.match(r"\s*([45]\d{3})\s+([A-Z][a-z]{2}\d\d,2[45]\s+\d\d:\d\d:\d\d)\s+(.*?)\s+"
                     r"(Kreutz\??|Meyer|Marsden|Kracht|NonGrp)(?=\s|$)", line)
        if not m:
            continue
        t = datetime.strptime(m[2], "%b%d,%y %H:%M:%S")
        for cam in re.findall(r"\bC[23]\b", m[3]):
            matches[f"{cam.lower()}-{t:%Y%m%d%H%M%S}"].add((int(m[1]), m[4]))
    return {k: number for k, found in matches.items() if len(found) == 1
            for number, group in found if group == "Kreutz"}


def confirmations(fetch):
    path = SOURCES / "confirmation-keys-2024-202508.json"
    if path.is_file():
        return {key: number for key, number in json.loads(path.read_text()).items()
                if 4000 <= number < 6000}
    if not fetch:
        return {}
    lines = []
    for i, page in enumerate(CONFS):
        if i:
            time.sleep(1)
        req = urllib.request.Request(NRL + page, headers={"User-Agent": "kreutz"})
        with urllib.request.urlopen(req, timeout=20) as f:
            page_lines = f.read().decode("utf-8", errors="replace").splitlines()
        if not catalog_keys(page_lines):
            raise ValueError(f"no SOHO confirmation keys on {page}")
        lines.extend(page_lines)
    ids = catalog_keys(lines)
    path.write_text(json.dumps(ids, indent=1) + "\n")
    return ids


def read_results():
    records = json.loads((SOURCES / "sample.json").read_text())
    for r in records:
        p = ROOT / "scores" / (r["id"] + ".json")
        if p.exists():
            yield r | json.loads(p.read_text())


def summarize(results, cam):
    """Count UTC days once per camera, with one representative sequence per day."""
    days = defaultdict(list)
    for r in results:
        if r["camera"] == cam:
            days[r["time"][:10]].append(r)
    counts = [dict(listed=0, six=0, tested=0, passed=0, reverse=0) for _ in range(12)]
    rows = []
    for day, group in sorted(days.items()):
        bucket = counts[int(day[5:7]) - 1]
        bucket["listed"] += 1
        bucket["six"] += any(r["frames"] == N for r in group)
        bucket["tested"] += any("score" in r for r in group)
        bucket["reverse"] += any(r.get("reverse") for r in group)
        passed = [r for r in group if r["passed"]]
        if passed:
            bucket["passed"] += 1
            rows.append(max(passed, key=lambda r: (r["score"], r["median"], r["id"])))
    return counts, rows


def raster(samples, *, field=False):
    """Encode a display plane. Source counts and quantitative scores stay separate."""
    out = BytesIO()
    img = Image.fromarray(np.clip(np.nan_to_num(samples), 0, 255).astype(np.uint8))
    if field:
        img.save(out, "JPEG", quality=91)
    else:
        img.save(out, "PNG")
    return out.getvalue()


def local_frame(cam, frame):
    inst = INSTRUMENTS[cam]
    t = datetime.fromisoformat(frame["time"])
    filename = f"{inst.telescope}_05_{t:%Y%m%dT%H%M%S}_" + frame["source"].split("/")[-1]
    return inst.frames_dir / f"{t:%Y/%m/%d}" / filename


def source_link(cam, frame):
    """Recent frames can be on disk weeks before they appear in the archive."""
    local = local_frame(cam, frame)
    return "../" + local.relative_to(ROOT.parent).as_posix() if local.is_file() else frame["source"]


def background(record, frame, fetch):
    """The third exposure, projected onto a common solar-north-up field."""
    cam, rid = record["camera"], record["id"]
    dest = ROOT / "fields" / f"{rid}.jpg"
    if dest.exists():
        with Image.open(dest) as img:
            if img.size != (FIELD_SIZE, FIELD_SIZE):
                raise ValueError(f"unexpected field dimensions for {rid}")
        return dest.read_bytes()
    inst = INSTRUMENTS[cam]
    local = local_frame(cam, frame)
    if local.exists():
        raw = local.read_bytes()
    elif fetch:
        raw = get(frame["source"])
    else:
        return None
    with warnings.catch_warnings(), fits.open(BytesIO(raw), memmap=False) as hdus:
        warnings.simplefilter("ignore")
        h = hdus[0].header
        if (h["NAXIS1"], h["NAXIS2"], h["DETECTOR"]) != (1024, 1024, inst.telescope):
            raise ValueError(f"unexpected detector for {rid}")
        a = hdus[0].data
        # Ensure the small scientific sample and its locator really share a frame.
        with np.load(SOURCES / cam / rid / frame["file"], allow_pickle=False) as z:
            c0, r0 = z["origin"]
            nr, nc = z["pixels"].shape
            if not np.array_equal(a[r0:r0 + nr, c0:c0 + nc], z["pixels"]):
                raise ValueError(f"detector samples differ for {rid}")
        image = (a.astype(np.float32) - h["OFFSET"]) / h["EXPTIME"]
        image[a <= 0] = 0
    sy, sx = np.mgrid[:FIELD_SIZE, :FIELD_SIZE]
    dx, dy = [(p + 0.5) * (2 * HALF / FIELD_SIZE) - HALF for p in (sx, sy)]
    c, r = detector_xy(h, inst.sun_xy[0] + dx, inst.sun_xy[1] + dy)
    z = map_coordinates(gaussian_filter(image, 0.95), (r, c), order=1, cval=np.nan)
    valid = z > 0.1 * np.nanmedian(z)
    # Divide by a smooth radial brightness profile for the locator only.
    radius = np.hypot(dx, dy).astype(int)
    bins = np.bincount(radius[valid])
    lim = np.nanpercentile(z[valid], 98)
    radial = np.bincount(radius[valid], weights=z[valid].clip(0, lim))
    profile = gaussian_filter(radial, 4) / np.maximum(gaussian_filter(bins.astype(float), 4), 1)
    rel = z / np.maximum(profile[radius.clip(max=len(profile) - 1)], 1e-6)
    log = np.log(np.maximum(z, 1e-5))
    lo, hi = np.percentile(log[valid], [2, 98])
    context = 46 + 80 * ((log - lo) / (hi - lo)).clip(0, 1) + 44 * np.arcsinh((rel - 1) * 5)
    rendered = raster(np.where(valid, context.clip(12, 205), 0), field=True)
    dest.parent.mkdir(exist_ok=True)
    dest.write_bytes(rendered)
    return rendered


def stamp_data(record, frames):
    """Build two strips with fixed origin, size and stretch across all six frames."""
    maps, origin, _, _ = sequence(record, frames)
    path = np.array(record["xy"]) - origin
    size = min(SIDE, max(52 if record["camera"] == "c3" else 76, int(np.ptp(path, axis=0).max()) + 30))
    left, top = np.rint((path.min(0) + path.max(0) - size) / 2).astype(int).clip(0, SIDE - size)
    cut = np.s_[:, top:top + size, left:left + size]
    vals = [float(m[y, x]) if 0 <= x < SIDE and 0 <= y < SIDE else np.nan
            for m, (x, y) in zip(maps, path)]
    residuals = maps[cut]
    # Positive and negative residuals get different display ranges. Keep
    # one stretch per event, so a dim exposure doesn't get brighter.
    high = max(6.0, float(np.nanmedian(vals)) * 1.45)
    enhanced = 48 + 198 * np.arcsinh(residuals / 3) / np.arcsinh(high / 3)
    folder = SOURCES / record["camera"] / record["id"]
    flux = np.stack([load_frame(folder / f["file"], origin)[0] for f in frames])[cut]
    flux[flux <= 0] = np.nan
    flux = np.log(flux)
    a, b = np.nanpercentile(flux, [2, 99.9])
    exposure = 15 + 228 * (flux - a) / max(b - a, 1e-6)
    strip = np.concatenate([np.hstack(enhanced), np.hstack(exposure)], axis=0)
    return dict(strip=base64.b64encode(raster(strip)).decode(), size=size,
                origin=(origin + [left, top]).tolist(),
                values=[round(v, 1) if np.isfinite(v) else None for v in vals])


def camera_data(results, cam, fetch, partial):
    counts, rows = summarize(results, cam)
    inst = INSTRUMENTS[cam]
    events = []
    for r in rows:
        rid = r["id"]
        frames = json.loads((SOURCES / cam / rid / "frames.json").read_text())
        event = {k: r[k] for k in ("id", "time", "xy", "score", "controls", "reverse_score", "median", "soho")}
        event.update(times=[f["time"] for f in frames], urls=[source_link(cam, f) for f in frames],
                     report=report_url(rid))
        field = background(r, frames[FIELD_INDEX], fetch)
        if not field and not partial:
            raise FileNotFoundError(f"missing {rid} field, use --fetch")
        event["field"] = base64.b64encode(field).decode() if field else None
        event.update(stamp_data(r, frames))
        events.append(event)
    annual = {str(y): summarize([r for r in results if r["time"].startswith(str(y))], cam)[0]
              for y in range(2024, 2027)}
    known = [r for r in results if r["camera"] == cam and r["soho"] is not None]
    check = dict(total=len(known), tested=sum("score" in r for r in known), passed=sum(r["passed"] for r in known))
    return dict(counts=counts, annual=annual, events=events, check=check, sun=inst.sun_xy, half=HALF,
                radius=round(960 / inst.arcsec_px, 2), index=FIELD_INDEX)


def table(rows):
    buf = StringIO()
    keys = ["camera", "id", "time", "kind", "posted", "frames", "score", "control_max",
            "controls", "beaten", "hits", "median", "forward", "reverse_score", "reverse",
            "passed", "displayed", "reason", "angle", "soho", "report", "xy", "times", "sources"]
    selected = {r["id"] for cam in ("c2", "c3") for r in summarize(rows, cam)[1]}
    writer = csv.DictWriter(buf, fieldnames=keys, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        manifest = SOURCES / row["camera"] / row["id"] / "frames.json"
        exposures = json.loads(manifest.read_text()) if manifest.exists() else []
        links = " ".join(source_link(row["camera"], e) for e in exposures)
        times = " ".join(e["time"] for e in exposures)
        writer.writerow(dict(row, displayed=row["id"] in selected, report=report_url(row["id"]),
                             times=times, sources=links))
    return buf.getvalue()


def build(fetch=False, partial=False):
    ids = confirmations(fetch)
    results = list(read_results())
    for r in results:
        key = r["camera"] + "-" + r["id"].split("_")[-1]
        r["soho"] = ids.get(key)
    n = len(json.loads((SOURCES / "sample.json").read_text()))
    if len(results) != n and not partial:
        raise ValueError(f"{len(results)} of {n} results, run season_study first")
    data = {cam: camera_data(results, cam, fetch, partial) for cam in ("c2", "c3")}
    data.update(n=len(results), full=sum(r["frames"] == N for r in results),
                usable=sum("score" in r for r in results), provisional=partial,
                matched=sum(r["passed"] for r in results),
                reverse=sum(bool(r.get("reverse")) for r in results),
                confirmed=sum(r["passed"] and r["soho"] is not None for r in results))
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    template = Path(__file__).with_suffix(".html").read_text()
    if template.count("/*SEASON_DATA*/") != 1:
        raise ValueError("missing data slot")
    output = ROOT / ("preview.html" if partial else "index.html")
    tmp = output.with_suffix(".part")
    tmp.write_text(template.replace("/*SEASON_DATA*/", payload))
    tmp.replace(output)
    if not partial:
        (ROOT / "measurements.csv").write_text(table(results))
    print(f"{output} ({output.stat().st_size:,} bytes), {len(results)}/{n} reports")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="download missing locator fields and confirmation keys")
    parser.add_argument("--partial", action="store_true", help="make a provisional viewer while gathering exposures")
    options = parser.parse_args()
    build(options.fetch, options.partial)
