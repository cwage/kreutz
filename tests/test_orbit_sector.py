"""The search sector from the Kreutz family's orbits on the day (lane.season_sector)."""
from dataclasses import replace
from datetime import datetime

import numpy as np

from kreutz import lane
from kreutz.instrument import INSTRUMENTS


def _as(monkeypatch, key, **changes):
    inst = replace(INSTRUMENTS[key], **changes)
    monkeypatch.setattr(lane, "INSTRUMENT", inst)
    monkeypatch.setattr(lane, "_ORBIT", {})
    return inst


def _angles(samples, sun_xy):
    A = np.array([s[:2] for s in samples])
    return np.degrees(np.arctan2(-(A[:, 1] - sun_xy[1]), A[:, 0] - sun_xy[0]))


def test_orbit_lane_is_where_the_comets_were_and_moves_at_the_sun(monkeypatch):
    # C2 needs no frame: Sun centre and plate scale, solar north up
    c2 = _as(monkeypatch, "c2")
    S = lane.orbit_samples(datetime(2026, 12, 5, 12))
    assert len(S) > 100
    ang = _angles(S, c2.sun_xy)
    # the lane of early December is lower left; Banach's C2 comet of 2026-12-05 came in at -126 deg
    assert ang.min() > -180 and ang.max() < -100 and ang.min() < -126 < ang.max()
    A = np.array([s[:4] for s in S])
    r = np.hypot(A[:, 0] - c2.sun_xy[0], A[:, 1] - c2.sun_xy[1])
    assert r.min() >= c2.r_min and r.max() <= c2.r_max
    # every sample is a comet coming in: its motion within 60 deg of straight at the Sun
    to_sun = np.stack([c2.sun_xy[0] - A[:, 0], c2.sun_xy[1] - A[:, 1]], 1)
    cos = (A[:, 2:] * to_sun).sum(1) / (np.hypot(A[:, 2], A[:, 3]) * np.hypot(*to_sun.T))
    assert cos.min() > 0.5
    # three months on the lane has swung round to the left of the Sun (C3's reports: -141 deg in Feb-Apr)
    monkeypatch.setattr(lane, "_ORBIT", {})
    later = _angles(lane.orbit_samples(datetime(2027, 3, 5, 12)), c2.sun_xy)
    assert np.all((later < -140) | (later > 150))


def test_sector_is_the_orbits_range_and_a_margin(monkeypatch):
    c2 = _as(monkeypatch, "c2", orbit_sector=True)
    when = datetime(2026, 12, 5, 12)
    center, half = lane.season_sector(when, c2.sun_xy)
    lo, hi = lane._span(_angles(lane.orbit_samples(when), c2.sun_xy))
    assert abs(center - (lo + hi) / 2) < 1e-6 and abs(half - ((hi - lo) / 2 + lane.SECTOR_MARGIN)) < 1e-6


def test_sector_spans_a_lane_that_straddles_the_wrap(monkeypatch):
    _as(monkeypatch, "c2", orbit_sector=True)
    monkeypatch.setattr(lane, "orbit_samples", lambda when: [[-100.0, 20.0], [-100.0, -20.0]])  # 169 and -169 deg
    center, half = lane.season_sector(datetime(2027, 3, 5), (0.0, 0.0))
    assert abs(abs(center) - 180) < 1e-6 and abs(half - (11.31 + lane.SECTOR_MARGIN)) < 0.01


def test_sector_falls_back_to_the_samples(monkeypatch):
    # without the flag, or without the frame a CCOR's WCS comes from, the season's samples make it
    monkeypatch.setattr(lane, "sample_sector", lambda when, sun_xy: (-50.0, 30.0))
    _as(monkeypatch, "c2")
    assert lane.season_sector(datetime(2026, 12, 5, 12), (510.2, 516.5)) == (-50.0, 30.0)
    ccor1 = _as(monkeypatch, "ccor1")
    assert ccor1.orbit_sector
    monkeypatch.setattr(lane, "_sky_to_report", lambda when: None)
    assert lane.orbit_samples(datetime(2026, 12, 5, 12)) == []
    assert lane.season_sector(datetime(2026, 12, 5, 12), ccor1.sun_xy) == (-50.0, 30.0)
