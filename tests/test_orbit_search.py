"""CCOR-2 trial coverage and velocity over a gap in the feed."""

from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import cast

import numpy as np
from astropy.wcs import WCS

from kreutz import orbit, orbitsearch, search
from kreutz.frames import Sequence
from kreutz.instrument import INSTRUMENTS


def test_orbit_lookup_ignores_undelivered_headers(monkeypatch):
    camera = INSTRUMENTS["ccor2"]
    when = datetime(2025, 11, 7, 3)
    listing = [(when, "late"), (when + timedelta(minutes=5), "early")]
    monkeypatch.setattr(orbitsearch, "_LISTING", {(camera.key, when.date()): listing})
    assert orbitsearch._frame_near(camera, when) == "late"
    assert orbitsearch._frame_near(camera, when, available=lambda p: p == "early") == "early"
    assert orbitsearch._frame_near(camera, when, available=lambda p: False) is None


def test_fit_uses_one_ephemeris_even_for_mixed_observers(monkeypatch):
    epoch = datetime(2026, 12, 18, 18)
    times = [epoch - timedelta(hours=h) for h in (18, 15, 12, 9)]
    observers = ["earth", "l1", "earth", "l1"]
    tx, ty = orbit.helioprojective(orbit.Elements(epoch), times, observers)
    calls = []
    real_observer = orbit.observer

    def record(ts, where):
        calls.append((ts, where))
        return real_observer(ts, where)

    monkeypatch.setattr(orbit, "observer", record)
    start = orbit.Elements(epoch + timedelta(hours=2))
    _, rms = orbit.fit(times, tx, ty, start, observers, free=("T",))
    assert rms < 1e-4
    assert calls == [(times, observers)]


def test_wider_trials_are_confined_to_ccor2_stacks(monkeypatch):
    original = orbitsearch.family()
    for key in ("ccor1", "c2", "c3"):
        monkeypatch.setattr(orbitsearch, "INSTRUMENT", INSTRUMENTS[key])
        assert orbitsearch.search_family() == original
    monkeypatch.setattr(orbitsearch, "INSTRUMENT", INSTRUMENTS["ccor2"])
    expanded = orbitsearch.search_family()
    assert expanded[:len(original)] == original == orbitsearch.family()
    assert len(set(expanded)) == len(expanded) > len(original)
    assert max(e.node for e in expanded) > max(e.node for e in original)


def test_unrelated_orbits_do_not_suppress_each_other(monkeypatch):
    monkeypatch.setattr(orbitsearch, "INSTRUMENT", INSTRUMENTS["ccor2"])
    templates = orbitsearch.search_family()
    for boundary in (len(orbitsearch.family()), *(i for i in range(1, len(templates))
                                                  if templates[i].i != templates[i - 1].i)):
        scores = np.zeros((len(templates), 32))
        scores[boundary-2:boundary+1, 12] = [6.1, 6.2, 7.0]
        rows, cols = np.nonzero(orbitsearch._peaks(scores, templates, 6))
        assert list(rows) == [boundary - 1, boundary] and list(cols) == [12, 12]


def test_geometry_cache_accounts_for_non_whole_minutes():
    t = datetime(2026, 11, 12, 1, 15, 14)
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["HPLN-TAN", "HPLT-TAN"]
    wcs.wcs.cdelt = [0.01, 0.01]
    wcs.wcs.crpix = [960, 960]
    elements = (orbitsearch.family()[0],)
    observer = orbit.observer([t], "l1")[0]
    for delta in (timedelta(minutes=15), timedelta(minutes=32, seconds=17)):
        start, phase = divmod(delta, orbitsearch.T_STEP)
        args = (wcs, (1920, 1920), tuple(observer), elements, phase, 60)
        result = orbitsearch._pixels(*args)
        assert result is orbitsearch._pixels(*args)
        days = -delta / timedelta(days=1) - orbitsearch.trial_offsets()
        x, y = wcs.wcs_world2pix(*orbitsearch._sky(elements[0], days, observer), 0)
        col, row = np.rint(x).astype(int), np.rint(y).astype(int)
        ok = (row >= 0) & (row < 1920) & (col >= 0) & (col < 1920)
        assert ok.any()
        expected = np.where(ok, 1920 * row + col, -1)
        np.testing.assert_array_equal(result[0, start:start+len(days)], expected)


def test_shared_search_applies_each_threshold_before_rounding(monkeypatch):
    t = datetime(2026, 11, 12, 1, 15)
    maps = np.zeros((4, 32, 32), np.float32)
    for i, frame in enumerate(maps):
        frame[12, 10 + i] = 2.999
        frame[23, 10 + i] = 3.001
    seq = cast(Sequence, SimpleNamespace(times=[t + i * search.CADENCE for i in range(4)],
                                         significance=maps.__getitem__, sun_rc=lambda: (18, 31),
                                         star_drift=lambda last: (0, 0), rc_to_report=lambda r, c: (c, r)))
    monkeypatch.setattr(search, "_roi", lambda *a: ((slice(0, 32), slice(0, 32)), np.ones((32, 32), bool)))
    monkeypatch.setattr(search, "velocity_grid", lambda *a: np.array([[1.0, 0.0]]))
    monkeypatch.setattr(search, "_torch", lambda: None)
    main, faint = search.search_levels(seq, 3, 4, (6.0, 5.0))
    assert [c.y for c in main] == [23]
    assert [c.score for c in faint] == [6.0, 6.0]
    assert (main, faint) == (search.search(seq, 3, 4, 6.0), search.search(seq, 3, 4, 5.0))


def test_recover_november_arc_with_penultimate_frame_missing(monkeypatch):
    monkeypatch.setattr(orbitsearch, "INSTRUMENT", INSTRUMENTS["ccor2"])
    t = datetime(2026, 11, 12, 1, 15, 14)
    times = [t - timedelta(minutes=15 * k) for k in (7, 6, 5, 4, 3, 2, 0)]
    comet = orbit.Elements(t + timedelta(hours=25), q=0.007, i=139.5, node=0, peri=81.41)
    tx, ty = orbit.helioprojective(comet, times, "l1")
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["HPLN-TAN", "HPLT-TAN"]
    wcs.wcs.cdelt = [0.01, 0.01]
    wcs.wcs.crpix = [80, 80]
    wcs.wcs.crval = [tx[-1], ty[-1]]
    cols, rows = wcs.wcs_world2pix(tx, ty, 0)
    maps = np.zeros((len(times), 160, 160), np.float32)
    for plane, col, row in zip(maps, cols, rows):
        plane[round(row), round(col)] = 3.5
    seq = cast(Sequence, SimpleNamespace(times=times, paths=times, shape=(160, 160),
                                         significance=maps.__getitem__, rc_to_report=lambda r, c: (c, 159 - r)))
    monkeypatch.setattr(orbitsearch, "_wcs", lambda path: (wcs, 160, 160))
    monkeypatch.setattr(orbitsearch, "_frame_near", lambda inst, t: t)
    monkeypatch.setattr(orbitsearch, "frame_time", lambda t: t)
    pts = [(tm, x, 159 - y) for tm, x, y in zip(times, cols, rows)]
    rms = orbitsearch.trial_rms(pts, orbitsearch.search_family())
    assert min(rms) < 0.01
    assert min(rms[:len(orbitsearch.family())]) > orbitsearch.SEP_PX
    best = orbitsearch.orbit_search(seq, len(times) - 1, 8, 6.0)[0]
    assert (best.x, best.y) == (79, 80)
    assert best.per_frame == [3.5] * 7
    # Velocity is per nominal 15 minutes, not per available file.
    assert abs(best.vx - (cols[-1] - cols[-2]) / 2) <= 0.25
    assert abs(best.vy - (rows[-2] - rows[-1]) / 2) <= 0.25
    monkeypatch.setattr(orbitsearch, "search_family", orbitsearch.family)
    assert not orbitsearch.orbit_search(seq, len(times) - 1, 8, 6.0)
