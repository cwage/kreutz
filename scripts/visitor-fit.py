"""Fit a track from scripts/visitor-track.py with motion near the camera:
is it something coasting past SOHO, or something being pushed, and which
way?

    docker compose run --rm -T -w /srv -e PYTHONPATH=/srv -v $PWD/scripts:/srv/scripts:ro --entrypoint python kreutz scripts/visitor-fit.py TRACK.json --from 2026-12-15T20:18 --to 2026-12-15T22:06 --drift 149.5 -19.5

Angles alone fix no distance, so the fit is in units of the object's
starting distance along the Sun line, Z0 (z toward the Sun, x west, y
north, from the camera): its place is (X, Y, Z)/Z0 = p0 + v t + a t^2/2
and the camera sees (X/Z, Y/Z) (gnomonic; LASCO's distortion is left
in). Something coasting relative to the camera (a = 0) draws a straight
line on the picture whatever its distance; anything else needs a push.
Three models: coasting; pushed straight away from the Sun (a = -alpha z,
radiation pressure, which barely moves the spacecraft); pushed any way.
Positions are taken into an inertial frame first: --drift is the stars'
motion on the picture in arcsec/hour (x west, y north), measured in the
same frames, and is taken off. Positions where the point bled along its
row get --bleed-sigma px of error, the rest --sigma.

For the pushed fit it prints the time scale on which the object comes
back to the camera, and what its distance would be for a few
area-to-mass ratios, since radiation pressure on a flake is
(1 + reflectivity) * 4.56e-6 N/m^2 * A/m.
"""
import argparse
import json
from datetime import datetime

import numpy as np
from scipy.optimize import least_squares

ARCSEC = np.pi / 180 / 3600
P_SUN = 4.56e-6  # N/m^2 at 1 AU (1361 W/m^2 / c)


def model(params, t, kind):
    x0, y0, vx, vy, vz = params[:5]
    if kind == "coast":
        ax = ay = az = 0.0
    elif kind == "sunward":
        ax, ay, az = 0.0, 0.0, -params[5]
    else:
        ax, ay, az = params[5:8]
    X = x0 + vx * t + 0.5 * ax * t * t
    Y = y0 + vy * t + 0.5 * ay * t * t
    Z = 1.0 + vz * t + 0.5 * az * t * t
    return X / Z, Y / Z, Z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("track")
    ap.add_argument("--from", dest="t0")
    ap.add_argument("--to", dest="t1")
    ap.add_argument("--drift", nargs=2, type=float, default=(0.0, 0.0), metavar=("DX", "DY"))
    ap.add_argument("--px", type=float, default=56.0, help="plate scale, arcsec/px")
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--bleed-sigma", type=float, default=1.5)
    a = ap.parse_args()
    rows = json.loads(open(a.track).read())
    t0 = datetime.fromisoformat(a.t0) if a.t0 else None
    t1 = datetime.fromisoformat(a.t1) if a.t1 else None
    rows = [r for r in rows if (t0 is None or datetime.fromisoformat(r["time"]) >= t0)
            and (t1 is None or datetime.fromisoformat(r["time"]) <= t1)]
    times = [datetime.fromisoformat(r["time"]) for r in rows]
    tref = times[0]
    t = np.array([(x - tref).total_seconds() for x in times])
    hours = t / 3600
    x = (np.array([r["tx"] for r in rows]) - a.drift[0] * hours) * ARCSEC
    y = (np.array([r["ty"] for r in rows]) - a.drift[1] * hours) * ARCSEC
    sig = np.array([a.bleed_sigma if r["sat"] else a.sigma for r in rows]) * a.px * ARCSEC

    fits = {}
    for kind, n in (("coast", 5), ("sunward", 6), ("free", 8)):
        def resid(p):
            mx, my, Z = model(p, t, kind)
            bad = np.where(Z <= 0, 1e3, 0.0)
            return np.concatenate([(mx - x) / sig + bad, (my - y) / sig + bad])
        best = None
        # Starts: rates of 1e-6..1e-3 /s along z either way; pushes small.
        for vz in (-3e-4, -1e-4, -3e-5, 0.0, 3e-5, 1e-4, 3e-4):
            for acc in (1e-9, 1e-8, 1e-7):
                p = [x[0], y[0], (x[-1] - x[0]) / t[-1], (y[-1] - y[0]) / t[-1], vz]
                if kind == "sunward":
                    p += [acc]
                elif kind == "free":
                    continue
                r = least_squares(resid, p, x_scale="jac", max_nfev=20000)
                if best is None or r.cost < best.cost:
                    best = r
        if kind == "free":
            # Start the push every which way, from the sunward fit's motion,
            # so the direction found isn't just where it started.
            for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                p = list(fits["sunward"].x[:5]) + [fits["sunward"].x[5] * c for c in d]
                r = least_squares(resid, p, x_scale="jac", max_nfev=20000)
                ax_, ay_, az_ = r.x[5:8]
                ang = np.degrees(np.arccos(np.clip(-az_ / np.sqrt(ax_ ** 2 + ay_ ** 2 + az_ ** 2), -1, 1)))
                print(f"         start {d}: chi2 {2 * r.cost:8.1f}, push {ang:5.1f} deg from away-from-Sun")
                if best is None or r.cost < best.cost:
                    best = r
        chi2 = 2 * best.cost
        dof = 2 * len(t) - n
        fits[kind] = best
        print(f"{kind:8s} chi2 {chi2:9.1f} for {dof:2d} dof (reduced {chi2 / dof:7.2f})")
        mx, my, Z = model(best.x, t, kind)
        res = np.hypot(mx - x, my - y) / (a.px * ARCSEC)
        print("         residuals (px): " + " ".join(f"{v:.1f}" for v in res))
        if kind == "free":
            ax_, ay_, az_ = best.x[5:8]
            amag = np.sqrt(ax_ ** 2 + ay_ ** 2 + az_ ** 2)
            ang = np.degrees(np.arccos(-az_ / amag))
            print(f"         push direction: {ang:.1f} deg from straight away from the Sun"
                  f" (x {ax_ / amag:+.3f}, y {ay_ / amag:+.3f}, z {az_ / amag:+.3f})")
        if kind == "sunward":
            alpha = best.x[5]
            vz = best.x[4]
            print("         Z/Z0 over the track: " + " ".join(f"{v:.3f}" for v in Z))
            print(f"         alpha = a/Z0 = {alpha:.3e} /s^2, vz/Z0 = {vz:.3e} /s")
            tc = vz / alpha
            disc = np.sqrt(vz * vz + 2 * alpha)
            t_out, t_back = (vz - disc) / alpha, (vz + disc) / alpha
            x0_, y0_, vx_, vy_ = best.x[:4]
            print(f"         farthest from the camera along the Sun line at t = {tc / 3600:+.2f} h"
                  f" (Z/Z0 {1 + vz * tc - 0.5 * alpha * tc * tc:.2f})")
            print(f"         at the camera (Z = 0) at t = {t_out / 60:+.1f} min, and again at {t_back / 3600:+.2f} h")
            print(f"         sideways from the camera then, in Z0: x {x0_ + vx_ * t_out:+.4f}, y {y0_ + vy_ * t_out:+.4f}"
                  f" (at t = 0 it was x {x0_:+.4f}, y {y0_:+.4f})")
            J = best.jac
            cov = np.linalg.inv(J.T @ J) * max(chi2 / dof, 1.0)
            draws = np.random.default_rng(1).multivariate_normal(best.x, cov, 4000)
            ok = draws[:, 5] > 0
            dv = np.sqrt(draws[ok, 4] ** 2 + 2 * draws[ok, 5])
            tout = (draws[ok, 4] - dv) / draws[ok, 5]
            side = np.hypot(draws[ok, 0] + draws[ok, 2] * tout, draws[ok, 1] + draws[ok, 3] * tout)
            lo, mid, hi = np.percentile(tout / 60, [16, 50, 84])
            print(f"         1-sigma: at the camera at t = {mid:+.1f} min ({lo:+.1f} to {hi:+.1f}),"
                  f" sideways {np.percentile(side, 50):.4f} Z0 ({np.percentile(side, 16):.4f} to {np.percentile(side, 84):.4f})")
            for am in (1, 10, 50, 100):
                acc = 1.5 * P_SUN * am
                print(f"         A/m {am:4d} m^2/kg (accel {acc:.1e} m/s^2): Z0 = {acc / alpha / 1000:8.2f} km,"
                      f" closest-to-farthest along the Sun line {acc / alpha * (Z.max() - Z.min()) / 1000:.2f} km over the track")
    print(f"(t = 0 at {tref:%Y-%m-%d %H:%M:%S}, {len(t)} positions)")
    return fits


if __name__ == "__main__":
    main()
