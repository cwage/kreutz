"""Is there anything of Jupiter itself in a kreutz.render of it? The disk
is out of reach (32 arcsec across at conjunction, under 2 px of CCOR-1),
but the Galilean moons swing out to 5, 8, 12 and 21 px. This cuts each
frame's crop along the line the moons move on (the planet's own path:
its equator lies within a few degrees of the ecliptic), takes off what
stays put about Jupiter (its glare), and stacks the cuts by time: a
moon is a slow wave about the centre, a star a straight slant.

    docker compose run --rm -T -w /srv -e PYTHONPATH=/srv -v $PWD/scripts:/srv/scripts:ro --entrypoint python kreutz scripts/jupiter-moons.py /data/render/jupiter-20260802

-> <render>/moons.png: time down (first frame at the top), offset along
the moons' line across (REACH px either side of Jupiter, ACROSS x), and
over it where the low-accuracy theory (Meeus, Astronomical Algorithms
ch. 44) puts Io, Europa, Ganymede and Callisto, as coloured dots every
DOT frames; which side of the planet is west in the cut, and where in
the crop the planet sits, are the pair the cuts agree with best, printed
with how much better than the other side. Also prints what the
planet's core holds (whether the detector is saturated there).
"""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs.utils import proj_plane_pixel_scales
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates

from kreutz.frames import frame_paths
from kreutz.orbitsearch import _wcs

REACH, BAND, ACROSS, DOWN, DOT = 40, 3, 8, 3, 6
FAR = 8  # px from the planet: nearer than this a moon is in its glare
COLORS = {"Io": (255, 120, 90), "Europa": (120, 220, 255), "Ganymede": (255, 220, 90), "Callisto": (150, 255, 140)}
JUPITER_KM = 71492.0
AU_KM = 149597870.7


def moons(t):
    """{name: X} in Jupiter's equatorial radii, west positive, at datetime t (UTC), and the planet's
    distance in AU: Meeus ch. 44, the low-accuracy method."""
    d = (t - datetime(2000, 1, 1, 12)).total_seconds() / 86400.0 + 69.184 / 86400.0
    s, c, r_ = np.sin, np.cos, np.radians
    V = r_(172.74 + 0.00111588 * d)
    M = r_(357.529 + 0.9856003 * d)
    N = r_(20.020 + 0.0830853 * d + 0.329 * s(V))
    J = r_(66.115 + 0.9025179 * d - 0.329 * s(V))
    A = r_(1.915 * s(M) + 0.020 * s(2 * M))
    B = r_(5.555 * s(N) + 0.168 * s(2 * N))
    K = J + A - B
    R = 1.00014 - 0.01671 * c(M) - 0.00014 * c(2 * M)
    r = 5.20872 - 0.25208 * c(N) - 0.00611 * c(2 * N)
    delta = np.sqrt(r * r + R * R - 2 * r * R * c(K))
    psi = np.arcsin(R / delta * s(K))
    tau = d - delta / 173.0
    u1 = r_(163.8069 + 203.4058646 * tau) + psi - B
    u2 = r_(358.4140 + 101.2916335 * tau) + psi - B
    u3 = r_(5.7176 + 50.2345180 * tau) + psi - B
    u4 = r_(224.8092 + 21.4879800 * tau) + psi - B
    G = r_(331.18 + 50.310482 * tau)
    H = r_(87.45 + 21.569231 * tau)
    c1, c2, c3, c4 = r_(0.473) * s(2 * (u1 - u2)), r_(1.065) * s(2 * (u2 - u3)), r_(0.165) * s(G), r_(0.843) * s(H)
    r1 = 5.9057 - 0.0244 * c(2 * (u1 - u2))
    r2 = 9.3966 - 0.0882 * c(2 * (u2 - u3))
    r3 = 14.9883 - 0.0216 * c(G)
    r4 = 26.3627 - 0.1939 * c(H)
    return {"Io": r1 * s(u1 + c1), "Europa": r2 * s(u2 + c2), "Ganymede": r3 * s(u3 + c3), "Callisto": r4 * s(u4 + c4)}, delta


def main():
    src = Path(sys.argv[1])
    with fits.open(src / "cutouts.fits") as h:
        sub, raw, track = h["CROP_SUB"].data, h["CROP_RAW"].data, h["TRACK"].data
    times = [datetime.fromisoformat(str(t)[:19]) for t in track["TIME"]]
    half = sub.shape[1] // 2
    core = raw[:, half - 1:half + 2, half - 1:half + 2]
    ring = raw[:, half - 12:half + 13, half - 12:half + 13]
    print(f"{len(times)} frames {times[0]:%Y-%m-%d %H:%M} to {times[-1]:%m-%d %H:%M}")
    print(f"core 3x3: NaN in {np.isnan(core).mean():.0%}; peak, median over frames {np.nanmedian(np.nanmax(core, axis=(1, 2))):.3g}, "
          f"its spread {np.nanstd(np.nanmax(core, axis=(1, 2))) / np.nanmedian(np.nanmax(core, axis=(1, 2))):.0%}; "
          f"px within 12 of the centre over half the peak, median {np.median((ring > 0.5 * np.nanmax(ring, axis=(1, 2), keepdims=True)).sum(axis=(1, 2))):.0f}")
    # the moons' line: the planet's own path over the frames, in the crop's orientation (row 0 at the bottom)
    dx, dy = track["X"][-1] - track["X"][0], -(track["Y"][-1] - track["Y"][0])
    ux, uy = dx / np.hypot(dx, dy), dy / np.hypot(dx, dy)
    s = np.arange(-REACH, REACH + 0.25, 0.5)
    cuts = []
    for plane in sub:
        filled = np.nan_to_num(plane)
        lines = [map_coordinates(filled, [half + s * uy + p * ux, half + s * ux - p * uy], order=1) for p in range(-BAND, BAND + 1)]
        cuts.append(np.max(lines, axis=0))
    cuts = np.array(cuts)
    still = np.median(cuts, axis=0)  # what stays put about Jupiter
    glare = s[still >= 0.5 * still.max()]
    print(f"Jupiter's glare in the cuts: over half its peak from {glare.min():+.1f} to {glare.max():+.1f} px of the crop's centre")
    cuts -= still
    wcs = _wcs(frame_paths(times[0], times[0].replace(hour=23, minute=59))[0])[0]
    arcsec_px = float(np.mean(proj_plane_pixel_scales(wcs))) * 3600
    pred = []
    for t in times:
        X, delta = moons(t)
        k = np.degrees(JUPITER_KM / (delta * AU_KM)) * 3600 / arcsec_px  # px per Jupiter radius
        pred.append({n: x * k for n, x in X.items()})
    print(f"{arcsec_px:.1f} arcsec/px; Jupiter {delta:.2f} AU off, {2 * k:.1f} px across; "
          + ", ".join(f"{n} to {max(abs(p[n]) for p in pred):.0f} px" for n in COLORS))

    def along(sign, off):
        """Mean of the cuts where the theory puts Ganymede and Callisto, over FAR px from the planet, with
        west on this side and the planet `off` px from the crop's centre."""
        v = [cuts[i, int(round((sign * p[n] + off + REACH) * 2))] for i, p in enumerate(pred) for n in ("Ganymede", "Callisto")
             if abs(p[n]) > FAR and abs(sign * p[n] + off) < REACH]
        return float(np.mean(v)) if v else 0.0
    # the follow-up centres the crop on the significance peak, which needn't be the planet (its own trail
    # in the background pulls it): the planet's place in the crop is fitted with the side
    score = {(sign, off): along(sign, off) for sign in (1, -1) for off in np.arange(-12, 12.5, 0.5)}
    noise = 1.4826 * np.median(np.abs(cuts - np.median(cuts)))
    sign, off = max(score, key=score.get)
    other = max(v for (sg, _), v in score.items() if sg != sign)
    print(f"cuts' noise {noise:.3g}; along the predicted Ganymede and Callisto {score[(sign, off)]:.3g} with west "
          f"{'along' if sign > 0 else 'against'} the planet's motion and the planet {off:+.1f} px from the crop's centre; "
          f"the other way round {other:.3g} at best; with no shift {score[(sign, 0.0)]:.3g}")
    lo, hi = -2 * noise, 12 * noise
    img = (np.clip((cuts - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    pair = []
    for marked in (False, True):
        im = Image.fromarray(img).resize((img.shape[1] * ACROSS // 2, img.shape[0] * DOWN), Image.LANCZOS).convert("RGB")
        if marked:
            draw = ImageDraw.Draw(im)
            for i in range(0, len(pred), DOT):
                for n, col in COLORS.items():
                    x, y = (sign * pred[i][n] + off + REACH) * ACROSS, (i + 0.5) * DOWN
                    draw.ellipse([x - 2, y - 2, x + 2, y + 2], outline=col)
            for j, (n, col) in enumerate(COLORS.items()):
                draw.text((6, 4 + 12 * j), n, fill=col)
        pair.append(im)
    both = Image.new("RGB", (pair[0].width * 2 + 8, pair[0].height), (40, 40, 40))
    both.paste(pair[0], (0, 0)), both.paste(pair[1], (pair[0].width + 8, 0))
    both.save(src / "moons.png")
    print(src / "moons.png")


if __name__ == "__main__":
    main()
