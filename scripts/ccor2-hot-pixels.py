"""Which CCOR-2 detector pixels are hot: stand above their neighbours in
frame after frame, at one array position, whatever the sky does behind.

For each day given, every L1a frame of the day is high-passed (frame minus
its 5x5 median, so the corona and anything wider than a pixel or two goes)
and the median over the day is taken pixel by pixel: a star crosses a pixel
in under an hour and the median forgets it, a pixel that is always high
stays. Writes data/scratch/hot/<day>.npz (the median map `med` and the
day's scatter `mad` of the high-passed value, over --box) and prints how
many pixels stand over --sigma times the map's own noise.

    python3 scripts/ccor2-hot-pixels.py 2026-10-15 [2026-09-18 ...]
"""
import argparse
import glob
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import ndimage as ndi

ROOT = Path("data/ccor2/l1a")
OUT = Path("data/scratch/hot")


def highpassed(path, box):
    r0, r1, c0, c1 = box
    with fits.open(path) as hdus:
        frame = np.asarray(hdus[1].data, np.float32)
    part = frame[r0 - 2:r1 + 2, c0 - 2:c1 + 2]
    return (part - ndi.median_filter(part, 5))[2:-2, 2:-2]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("days", nargs="+")
    ap.add_argument("--box", type=int, nargs=4, default=(419, 1619, 60, 620), metavar=("R0", "R1", "C0", "C1"),
                    help="array rows and columns to look at (the default is dark sky left of the occulter)")
    ap.add_argument("--sigma", type=float, default=6.0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for day in args.days:
        y, m, d = day.split("-")
        files = sorted(glob.glob(str(ROOT / y / m / d / "*.fits")))
        stack = np.stack([highpassed(f, args.box) for f in files])
        stack = stack[np.isfinite(stack).all(axis=(1, 2))] if np.isfinite(stack).all(axis=(1, 2)).sum() > 10 else stack
        med = np.nanmedian(stack, axis=0)
        mad = np.nanmedian(np.abs(stack - med), axis=0)
        noise = 1.4826 * np.nanmedian(np.abs(med - np.nanmedian(med)))
        hot = med > args.sigma * noise
        np.savez_compressed(OUT / f"{day}.npz", med=med, mad=mad, box=np.array(args.box), noise=noise, frames=len(stack))
        print(f"{day}: {len(stack)} of {len(files)} frames, map noise {noise:.3g}, "
              f"{hot.sum()} of {hot.size} pixels over {args.sigma:g} sigma ({1e6 * hot.mean():.0f} per million), "
              f"{(med < -args.sigma * noise).sum()} under minus that")


if __name__ == "__main__":
    main()
