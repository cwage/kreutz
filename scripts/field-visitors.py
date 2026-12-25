"""Which bright things crossed each instrument's field on the days we have
frames for: the planets, the Moon (CCOR-1 only: from L1 it is always
behind the camera) and the bright stars near the ecliptic, from the
ephemeris alone, no frames read. For finding the passages worth an
animation without searching the archive for them.

    docker compose run --rm -T -w /srv -e PYTHONPATH=/srv -v $PWD/scripts:/srv/scripts:ro --entrypoint python kreutz scripts/field-visitors.py

Prints, per instrument and body, each run of days on disk it spent inside
the field's corner radius, with its closest approach to the Sun and
whether that is inside the half-width (in the frame whatever the roll) or
only the corner radius (in the frame if the roll puts a corner there).
--json PATH writes the same as a list. --track BODY (a planet, the Moon
or one of the stars here) --from T --to T
instead prints where one body is in the frames of this instrument
(KREUTZ_INSTRUMENT; CCOR through each frame's WCS, LASCO through its Sun
centre and plate scale) every half hour or so,
as array row and column, and the --box that holds its path with --margin
px around it, for scripts/moon-crossing.py, and with --json the position in
every frame for its --mark, with the disk's radius in px for its --disk. The Moon is placed from GOES-19's
own position (75.2 W, geostationary), where its parallax is up to 6 deg;
everything else from Earth's centre or 1% of the way to the Sun.
"""
import argparse
import json
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

warnings.simplefilter("ignore")

import astropy.units as u  # noqa: E402
from astropy.coordinates import EarthLocation, SkyCoord, get_body_barycentric  # noqa: E402
from astropy.time import Time  # noqa: E402
from astropy.utils import iers  # noqa: E402
from astropy.wcs.utils import proj_plane_pixel_scales  # noqa: E402

iers.conf.auto_download = False
iers.conf.auto_max_age = None

DATA = Path("/data")
# key: (frames directory, where it sits, half-width deg, corner radius deg)
FIELDS = {
    "ccor1": ("ccor1/l1b", "goes", 4.6, 7.5),
    "ccor2": ("ccor2/l1a", "l1", 6.4, 9.4),
    "c2": ("c2/l05", "l1", 1.69, 2.4),
    "c3": ("c3/l05", "l1", 7.96, 11.3),
}
PLANETS = ("mercury", "venus", "mars", "jupiter", "saturn")
STARS = {  # J2000 RA, Dec in degrees
    "Regulus": (152.093, 11.967), "Spica": (201.298, -11.161), "Antares": (247.352, -26.432),
    "Aldebaran": (68.980, 16.509), "Pollux": (116.329, 28.026), "Zubenelgenubi": (222.720, -16.042),
    "Dschubba": (240.083, -22.622), "Acrab": (241.359, -19.805), "Sabik": (257.595, -15.725),
    "Kaus Borealis": (276.993, -25.421), "Nunki": (283.816, -26.297), "Pleiades": (56.871, 24.105),
}
L1_FRACTION = 0.01
RADIUS_AU = {"moon": 1737.4 / 149597870.7}  # bodies that show a disk: --track --json gives its radius in px
STEP_MIN = 30


def days_on_disk(sub):
    out = []
    for d in sorted((DATA / sub).glob("[0-9][0-9][0-9][0-9]/[0-9][0-9]/[0-9][0-9]")):
        out.append(datetime(int(d.parts[-3]), int(d.parts[-2]), int(d.parts[-1])))
    return out


def elongations(times, where):
    """{body: degrees from the Sun's centre at each time} as seen from
    `where` (goes, l1)."""
    t = Time(times)
    earth = get_body_barycentric("earth", t).xyz.to("au").value.T
    sun = get_body_barycentric("sun", t).xyz.to("au").value.T
    if where == "l1":
        obs = earth + (sun - earth) * L1_FRACTION
    else:
        goes = EarthLocation.from_geodetic(-75.2 * u.deg, 0 * u.deg, 35786 * u.km)
        obs = earth + goes.get_gcrs_posvel(t)[0].xyz.to("au").value.T
    to_sun = sun - obs
    to_sun /= np.linalg.norm(to_sun, axis=1, keepdims=True)

    def sep(v):
        v = v / np.linalg.norm(v, axis=-1, keepdims=True)
        return np.degrees(np.arccos(np.clip(np.sum(v * to_sun, axis=1), -1, 1)))

    out = {}
    for name in PLANETS + (("moon",) if where == "goes" else ()):
        out[name] = sep(get_body_barycentric(name, t).xyz.to("au").value.T - obs)
    for name, (ra, dec) in STARS.items():
        out[name] = sep(np.broadcast_to(SkyCoord(ra * u.deg, dec * u.deg).cartesian.xyz.value, obs.shape))
    return out


def track(body, start, end, margin, out=None, every=1):
    from kreutz.frames import INSTRUMENT, frame_paths, frame_time
    from kreutz.orbit import SOLAR_POLE
    from kreutz.orbitsearch import _wcs
    where = FIELDS[INSTRUMENT.key][1]
    paths = frame_paths(start, end)[::every]
    if not out:  # to read: every half hour or so; for --json every frame
        paths = [p for p in paths if frame_time(p).minute % 30 == 0] if INSTRUMENT.second is not None else paths[::3]
    if not paths:
        raise SystemExit("no frames in that span")
    t = Time([frame_time(p) for p in paths])
    earth = get_body_barycentric("earth", t).xyz.to("au").value.T
    sun = get_body_barycentric("sun", t).xyz.to("au").value.T
    if where == "l1":
        obs = earth + (sun - earth) * L1_FRACTION
    else:
        goes = EarthLocation.from_geodetic(-75.2 * u.deg, 0 * u.deg, 35786 * u.km)
        obs = earth + goes.get_gcrs_posvel(t)[0].xyz.to("au").value.T
    star = {k.lower(): k for k in STARS}.get(body.lower())
    if star:  # a fixed direction, the same from anywhere near Earth
        body = star
        v = np.tile(SkyCoord(STARS[star][0] * u.deg, STARS[star][1] * u.deg).cartesian.xyz.value, (len(paths), 1))
    else:
        v = get_body_barycentric(body, t).xyz.to("au").value.T - obs
    dist = np.linalg.norm(v, axis=1)
    v /= dist[:, None]
    disk = np.degrees(np.arcsin(RADIUS_AU[body] / dist)) if body in RADIUS_AU else np.zeros(len(dist))
    us = (sun - obs) / np.linalg.norm(sun - obs, axis=1, keepdims=True)
    n = SOLAR_POLE - (us @ SOLAR_POLE)[:, None] * us
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    w = np.cross(us, n)
    tx = np.degrees(np.arctan2(np.sum(v * w, 1), np.sum(v * us, 1)))
    ty = np.degrees(np.arcsin(np.clip(np.sum(v * n, 1), -1, 1)))
    rows, cols, marks = [], [], []
    for p, x, y, rad in zip(paths, tx, ty, disk):
        rows_n, cols_n = INSTRUMENT.shape
        if INSTRUMENT.arcsec_px:  # LASCO: held solar north up, as lane._sky_to_report
            k = 3600.0 / INSTRUMENT.arcsec_px
            col, row = INSTRUMENT.sun_xy[0] + x * k, rows_n - 1 - (INSTRUMENT.sun_xy[1] - y * k)
        else:
            wcs, H, _ = _wcs(p)
            col, row = wcs.wcs_world2pix(x, y, 0)
            k = 1.0 / float(np.mean(proj_plane_pixel_scales(wcs)))
        inside = 0 <= row < rows_n and 0 <= col < cols_n
        if not out or frame_time(p).minute % 30 == 0:
            print(f"  {frame_time(p):%Y-%m-%d %H:%M}  row {row:7.0f}  col {col:7.0f}  {np.hypot(x, y):5.2f} deg  {'' if inside else 'outside'}")
        marks.append(dict(name=body, time=frame_time(p).isoformat(), row=float(row), col=float(col), radius=float(rad * k)))
        if inside:
            rows.append(row), cols.append(col)
    if out:
        out.write_text(json.dumps(marks))
    if rows:
        rows_n, cols_n = INSTRUMENT.shape
        box = (max(0, int(min(rows)) - margin), min(rows_n, int(max(rows)) + margin),
               max(0, int(min(cols)) - margin), min(cols_n, int(max(cols)) + margin))
        print("--box " + " ".join(map(str, box)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", type=Path)
    ap.add_argument("--track", metavar="BODY")
    ap.add_argument("--from", dest="start", type=datetime.fromisoformat)
    ap.add_argument("--to", dest="end", type=datetime.fromisoformat)
    ap.add_argument("--margin", type=int, default=200)
    ap.add_argument("--every", type=int, default=1, help="--track: every Nth frame (a pass of days needn't open them all)")
    args = ap.parse_args()
    if args.track:
        return track(args.track, args.start, args.end, args.margin, args.json, args.every)
    rows = []
    for key, (sub, where, half, corner) in FIELDS.items():
        days = days_on_disk(sub)
        if not days:
            continue
        times = [d + timedelta(minutes=m) for d in days for m in range(0, 1440, STEP_MIN)]
        print(f"\n{key}: {len(days)} days on disk, {days[0]:%Y-%m-%d} .. {days[-1]:%Y-%m-%d}; half-width {half} deg, corner {corner} deg")
        for body, el in elongations(times, where).items():
            inside = el <= corner
            i = 0
            while i < len(times):
                if not inside[i]:
                    i += 1
                    continue
                j = i
                # one passage: samples inside with no more than a day's hole between them
                while j + 1 < len(times) and inside[j + 1] and times[j + 1] - times[j] <= timedelta(days=1, minutes=STEP_MIN):
                    j += 1
                k = i + int(np.argmin(el[i:j + 1]))
                row = dict(instrument=key, body=body, first=times[i].isoformat(), last=times[j].isoformat(),
                           closest=times[k].isoformat(), closest_deg=round(float(el[k]), 2),
                           within="frame" if el[k] <= half else "corner")
                rows.append(row)
                print(f"  {body:14s} {times[i]:%Y-%m-%d %H:%M} .. {times[j]:%Y-%m-%d %H:%M}  closest {el[k]:5.2f} deg at {times[k]:%m-%d %H:%M}  ({row['within']})")
                i = j + 1
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
