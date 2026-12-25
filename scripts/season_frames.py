"""Collect real LASCO cutouts for the seasonal study, independently of the watchers.

Run with python -m scripts.season_frames. The default only uses the local
archive. --fetch allows reading missing exposures from NASA's Level 0.5
archive. A rerun resumes from completed cutouts. See seasons.md.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
import http.client
from io import BytesIO
import json
import re
import threading
import time
from urllib.parse import urlsplit
import warnings

import numpy as np
from astropy.io import fits

from kreutz import DATA, evaluate, lasco
from kreutz.instrument import INSTRUMENTS
from kreutz.shortlist import all_reports


ROOT = DATA / "kreutz-seasons"
SOURCES = ROOT / "sources"
START = datetime(2024, 1, 1)
END = datetime(2026, 12, 21)  # exclude the last two days still open for fresh reports
N = 6
PAD = 124
MINUTE = timedelta(minutes=1)
_client = threading.local()


def select(reports):
    """One search location per near-time, non-withdrawn LASCO report."""
    gone = evaluate.retracted(reports)
    for r in reports:
        if (r.get("group") != "Kreutz" or r.get("telescope") not in ("C2", "C3")
                or r.get("kind") not in ("Potential Comet", "Known Comet Now Entering")
                or r["id"] in gone or len(r["points"]) < 2 or r.get("status") == "unpublished"):
            continue
        times = evaluate.point_times(r)
        t0 = min(times)
        posted = datetime.fromisoformat(r["posted_utc"][:19])
        if (not START <= t0 < END or len(set(times)) < 2
                or not timedelta(0) <= posted - t0 <= timedelta(hours=48)):
            continue
        cam = r["telescope"].lower()
        inst = INSTRUMENTS[cam]
        pts = []
        for t, (_, x, y) in sorted(zip(times, r["points"])):
            if evaluate.measures_rolled(r):
                x, y = evaluate.lasco_rolled_to_report(t, x, y, inst)
            pts.append([t.isoformat(), round(x, 3), round(y, 3)])
        if not re.fullmatch(r"report_[a-z]+_[0-9]{14}", r["id"]):
            raise ValueError(r["id"])
        yield dict(id=r["id"], camera=cam, kind=r["kind"], posted=r["posted_utc"],
                   time=t0.isoformat(), points=pts)


def get(url, interval=None):
    """Read a day listing or a byte range. Keep each worker's TLS connection."""
    u = urlsplit(url)
    head = {"User-Agent": "kreutz"}
    if interval:
        a, b = interval
        head["Range"] = f"bytes={a}-{b - 1}"
    for attempt in range(4):
        if getattr(_client, "conn", None) is None:
            _client.conn = http.client.HTTPSConnection(u.netloc, timeout=24)
        conn = _client.conn
        try:
            conn.request("GET", u.path, headers=head)
            resp = conn.getresponse()
            body = resp.read()
            if resp.status == 404:
                raise FileNotFoundError(url)
            if resp.status == 206 and interval:
                if not resp.getheader("Content-Range", "").startswith(f"bytes {a}-{b - 1}/"):
                    raise OSError("wrong FITS byte range")
            elif resp.status == 200:
                if interval:
                    body = body[a:b]
            else:
                raise OSError(f"HTTP {resp.status}")
            if interval and len(body) != b - a:
                raise OSError("short FITS read")
            return body
        except FileNotFoundError:
            raise
        except (http.client.HTTPException, OSError):
            conn.close()
            _client.conn = None
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def publish(path, content):
    """Readers and other download workers must see a complete listing."""
    tmp = path.with_suffix(f".{threading.get_native_id()}.part")
    tmp.write_bytes(content)
    tmp.replace(path)


def day(cam: str, d: date, fetch: bool):
    inst = INSTRUMENTS[cam]
    base = f"{inst.archive_prefix}{d:%y%m%d}/{cam}/"
    series = {}
    folder = inst.frames_dir / f"{d:%Y/%m/%d}"
    for p in sorted(folder.glob(inst.glob())):
        m = inst.name_re.fullmatch(p.name)
        if m and p.stat().st_size and p.stat().st_size % 2880 == 0:
            t = datetime.strptime(m[1], "%Y%m%dT%H%M%S")
            series[t] = (base + p.name.split("_")[-1], p)
    index = SOURCES / "index" / f"{d:%Y%m%d}-{cam}.txt"
    if not series and not index.exists() and fetch:
        raw = get(base + "img_hdr.txt")
        if not lasco.parse_index(raw.decode(errors="replace"), inst.telescope):
            raise ValueError(f"No standard frames on {d} in {cam}")
        index.parent.mkdir(parents=True, exist_ok=True)
        publish(index, raw)
    if index.exists():
        for t, name in lasco.parse_index(index.read_text(errors="replace"), inst.telescope):
            series.setdefault(t, (base + name, None))
    return series


def pick(times, start):
    """Use the first reported exposure and its next five standard frames."""
    near = [t for t in sorted(times) if abs(t - start) < 5 * MINUTE]
    if not near:
        return []
    first = min(near, key=lambda t: abs(t - start))
    selected: list[datetime] = []
    for t in sorted(times):
        if first <= t <= first + 110 * MINUTE and (not selected or t - selected[-1] >= 6 * MINUTE):
            selected.append(t)
    return selected[:N]


def detector_xy(header, x, y):
    """Solar north up, origin top left, to native FITS column and row."""
    col, row = header["CRPIX1"] - 1, header["CRPIX2"] - 1
    a = np.radians(header["CROTA1"])
    dx, dy = x - col, 1023 - y - row
    return (col + np.cos(a) * dx + np.sin(a) * dy,
            row - np.sin(a) * dx + np.cos(a) * dy)


def read_cutout(url, local, cam, t, x, y):
    def part(a, b):
        if local is None:
            return get(url, (a, b))
        with open(local, "rb") as f:
            f.seek(a)
            return f.read(b - a)

    header = BytesIO(part(0, 2880 * 6))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        h = fits.Header.fromfile(header)
    if (h["NAXIS"], h["NAXIS1"], h["NAXIS2"], h["BITPIX"]) != (2, 1024, 1024, 16):
        raise ValueError("unexpected frame dimensions or data type")
    observed = datetime.strptime(h["DATE-OBS"] + " " + h["TIME-OBS"][:8], "%Y/%m/%d %H:%M:%S")
    if (abs((observed - t).total_seconds()) > 1 or h["DETECTOR"].lower() != cam
            or h["EXPTIME"] <= 0 or h.get("BSCALE", 1) != 1 or h.get("BZERO", 0) != 0):
        raise ValueError("inconsistent FITS metadata")
    col, row = detector_xy(h, x, y)
    c0, r0 = (int(np.clip(round(v) - PAD, 0, 1024 - 2 * PAD)) for v in (col, row))
    # The 0.5 archive is uncompressed, row-major, big-endian int16. Read
    # only the rows containing the region. Save unchanged detector samples.
    off = header.tell() + 2048 * r0
    buf = part(off, off + 2048 * 2 * PAD)
    crop = np.frombuffer(buf, ">i2").reshape(2 * PAD, 1024)[:, c0:c0 + 2 * PAD]
    cards = header.getvalue()[:header.tell()].decode("ascii")
    return dict(pixels=crop, header=cards, origin=[c0, r0], url=url, local=local is not None)


def collect(r, fetch):
    cam = r["camera"]
    start = datetime.fromisoformat(r["time"])
    folder = SOURCES / cam / r["id"]
    manifest = folder / "frames.json"
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if len(old) == N and all((folder / f["file"]).is_file() for f in old):
            return "cached"
    files = day(cam, start.date(), fetch)
    if start.hour >= 22:
        files.update(day(cam, start.date() + timedelta(days=1), fetch))
    selected = pick(files, start)
    if not selected:
        return "no match"
    folder.mkdir(parents=True, exist_ok=True)
    x, y = np.median([p[1:] for p in r["points"][:5]], axis=0)
    frames = []
    for t in selected:
        url, local = files[t]
        dest = folder / f"{t:%Y%m%dT%H%M%S}.npz"
        if not dest.exists():
            if not fetch and local is None:
                continue
            data = read_cutout(url, local, cam, t, x, y)
            scratch = dest.with_suffix(".part.npz")
            np.savez_compressed(scratch, **data)
            scratch.replace(dest)
        frames.append(dict(file=dest.name, time=t.isoformat(), source=url))
    if frames:
        publish(manifest, (json.dumps(frames, indent=1) + "\n").encode())
    return f"{len(frames)} frames"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--camera", choices=["c2", "c3"])
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=2, choices=range(1, 5))
    args = p.parse_args()
    SOURCES.mkdir(parents=True, exist_ok=True)
    index = SOURCES / "sample.json"
    if not index.exists():
        sample = sorted(select(all_reports()), key=lambda r: (r["time"], r["id"]))
        publish(index, (json.dumps(sample, indent=1) + "\n").encode())
    sample = json.loads(index.read_text())
    rows = [r for r in sample if args.camera is None or r["camera"] == args.camera]
    # Local data first, then interleave seasons so an interrupted run has a usable spread.
    rows.sort(key=lambda r: (r["time"] < "2026-10-24", r["time"][8:10], r["time"][5:7], r["id"]))

    def one(r):
        try:
            result = collect(r, args.fetch)
        except (OSError, ValueError, KeyError, http.client.HTTPException) as exc:
            result = f"{type(exc).__name__} {exc}"
        return f"{r['camera']} {r['id']} {r['time'][:10]} {result}"

    with ThreadPoolExecutor(args.workers) as pool:
        for i, line in enumerate(pool.map(one, rows[:args.limit]), 1):
            print(i, line, flush=True)


if __name__ == "__main__":
    main()
