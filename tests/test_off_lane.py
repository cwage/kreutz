"""--off-lane: the search over the rest of the annulus, and what the watcher does with its tracks."""
import types
from datetime import datetime

import numpy as np

from kreutz import live, notify, orbit, search


def test_off_lane_region_is_the_rest_of_the_annulus(monkeypatch):
    H, W = 1920, 2048
    monkeypatch.setattr(search, "ANGLE_CENTER", -60.0)
    monkeypatch.setattr(search, "ANGLE_MAX", 30.0)
    seq = types.SimpleNamespace(shape=(H, W), sun_rc=lambda: (960.0, 1005.0), rc_to_report=lambda r, c: (c, H - 1 - r),
                                times=[datetime(2026, 12, 9)])

    def full(off_lane):
        box, m = search._roi(seq, off_lane)
        out = np.zeros((H, W), bool)
        out[box] = m
        return out
    lane, rest = full(False), full(True)
    assert lane.any() and rest.any() and not (lane & rest).any()
    assert rest.sum() > 4 * lane.sum()  # 300 of the 360 degrees
    rr, cc = np.nonzero(lane | rest)
    r = np.hypot(rr - 960.0, cc - 1005.0)
    assert r.min() >= search.R_MIN - 1 and r.max() <= search.R_MAX + 1
    # straight left of the Sun is off the lane, lower right is on it
    assert rest[960, 1005 - 600] and not lane[960, 1005 - 600]
    assert lane[960 - 520, 1005 + 300] and not rest[960 - 520, 1005 + 300]  # rows count up: below the Sun in the image
    # where the instrument says so (LASCO), the off-lane pass takes in the sector too
    monkeypatch.setattr(type(search.INSTRUMENT), "off_lane_whole", property(lambda self: True))
    whole = full(True)
    assert (whole == (lane | rest)).all() and whole[960 - 520, 1005 + 300] and whole[960, 1005 - 600]


def test_planets_are_where_the_ephemeris_puts_them():
    p = orbit.planets(datetime(2026, 8, 2, 7, 30), "earth")
    assert set(p) == set(orbit.PLANETS)
    # Jupiter, 2.8 deg from the Sun in CCOR-1's field that morning (what the whole-annulus search kept finding)
    assert abs(np.hypot(*p["jupiter"]) - 2.8) < 0.2
    assert all(np.isfinite(v).all() for v in p.values())


def test_a_track_beside_a_planet_is_the_planet(monkeypatch):
    # 100 px to the degree, the Sun at (1000, 950)
    monkeypatch.setattr(live, "_sky_to_report", lambda t: (lambda tx, ty: (1000 + 100 * tx, 950 - 100 * ty)))
    monkeypatch.setattr(orbit, "planets", lambda t, where="earth": {"jupiter": (2.0, 1.0), "venus": (30.0, 0.0)})
    t = datetime(2026, 8, 2, 7, 30)
    assert live.near_planet(1200 + 20, 850 - 15, t) == "jupiter"
    assert live.near_planet(1200 + live.PLANET_PX + 5, 850, t) is None
    monkeypatch.setattr(live, "_sky_to_report", lambda t: None)  # no frame to place it by
    assert live.near_planet(1200, 850, t) is None


def test_off_lane_track_pages_only_once_confirmed():
    track = [{"time": "2026-12-09T01:45:25", "x": 371.0, "y": 729.0, "vx": 3.5, "vy": 3.0}]
    alert = {"track": track, "other_instruments": [], "known": None, "paged": False, "found_by": "off-lane",
             "lane_px": 900, "heading_deg": 20, "page": None}
    assert notify.compose(alert, "a.json") is None
    assert notify.held_because(alert) == "off the Kreutz lane, not paged until it's confirmed"
    conf = dict(alert, kind="confirmed", frames=6, note="straight-line residual 0.4 px over 6 frames")
    title, lines, prio, _ = notify.compose(conf, "a.confirmed.json")
    assert title.endswith("CONFIRMED off the Kreutz lane") and prio == "default" and "Held 6 frames" in lines[0]
    assert notify.compose(dict(conf, known={"reporter": "X"}), "a.confirmed.json") is None  # somebody's already


def test_follow_up_holds_an_off_lane_track_to_no_lane():
    from kreutz import lane
    samples = [[1950 - 9 * k, 1250 - 2.5 * k, -9.0, -2.5] for k in range(60)]  # a lane running in from the right
    field = lane.build_field((1920, 2048), samples)
    assert live.lane_for({"found_by": "off-lane"}, field) is None
    assert live.lane_for({"found_by": None}, field) is field and live.lane_for({"found_by": "orbit"}, field) is field
    # the comet of 2026-12-09: moving down and right, across the lane's flow
    t0 = datetime(2026, 12, 9, 1, 45)
    pts = [(t0 + k * live.FRAME, 1600 + 4.0 * k, 1150 + 3.0 * k, 5.0) for k in range(6)]
    assert "off the lane flow" in live.unlikely(pts, field, 1920)
    assert live.unlikely(pts, live.lane_for({"found_by": "off-lane"}, field), 1920) is None
    # with the stars drifting (+1.9,0) it's still nothing like a star
    assert live.unlikely(pts, None, 1920, star=(1.9, 0.0)) is None


def test_confirmation_on_a_star_is_rejected():
    # CCOR-1 2026-12-24: the off-lane alert of 23:30 at (236,167), confirmed
    # at 00:15 on these five frames, a star coming out from behind the field
    # stop's edge while the stars drifted (+1.87,+0.06)
    t0 = datetime(2026, 12, 24, 23, 15, 25)
    pts = [(t0 + k * live.CADENCE, x, 168.0, s)
           for k, (x, s) in enumerate([(234, 6.3), (236, 9.5), (238, 6.3), (240, 7.5), (243, 4.5)])]
    assert live.unlikely(pts, None, 1920) is None  # what confirmed it
    why = live.unlikely(pts, None, 1920, star=(1.87, 0.06))
    assert why.startswith("moves with the stars (+2.20,") and why.endswith("vs drift (+1.87,+0.06)")


def test_star_drift_at_is_per_frame_and_none_when_unmeasured():
    H = 1920
    seen = []

    def disp(j, i):
        def field(r, c):
            seen.append((j, i, r, c))
            return np.float32(-0.2), np.float32(3.8)  # rows down, cols: over two frames' time
        return field

    t0 = datetime(2026, 12, 24, 23, 0)
    seq = types.SimpleNamespace(shape=(H, 2048), times=[t0, t0 + 2 * live.CADENCE], _displacement=disp)
    vx, vy = live.star_drift_at(seq, 1, 236.0, 167.0)
    assert (round(vx, 2), round(vy, 2)) == (1.9, 0.1)  # report y counts up
    assert seen == [(0, 1, H - 1 - 167.0, 236.0)]
    assert live.star_drift_at(seq, 0, 236.0, 167.0) is None

    def few(j, i):
        raise ValueError("too few stars to align frames")
    assert live.star_drift_at(types.SimpleNamespace(shape=(H, 2048), times=seq.times, _displacement=few),
                              1, 236.0, 167.0) is None


def test_a_sector_track_off_the_flow_goes_on_as_an_off_lane_track():
    # Yang's Meyer comet of 2026-11-07 on C2: found in the Kreutz sector moving
    # (+2.5,-14.0) where the lane runs (-9.3,-9.4), and dropped for it at three windows
    lane = [{"x": 879.0, "y": 888.0, "found_by": None}, {"x": 882.0, "y": 874.0}, {"x": 885.0, "y": 858.0}]
    assert not live.off_lane_track(lane)
    lane[-1]["off_flow"] = "55 deg off the lane flow"  # what the watcher notes at --link windows with --off-lane on
    assert live.off_lane_track(lane)
    assert live.off_lane_track(lane + [{"x": 888.0, "y": 844.0}, {"x": 890.0, "y": 830.0}])  # and stays one as it grows
    assert live.off_lane_track([{"found_by": "off-lane"}, {"found_by": "off-lane"}])
    assert not live.off_lane_track([{"found_by": "off-lane"}, {"found_by": None}])


def test_an_off_lane_track_heading_out_and_speeding_up_is_outflow():
    sun = (510.2, 516.5)
    # C2 2026-12-13 17:36-18:24: straight out from the Sun, 5.7 to 10.0 px/frame
    blob = [{"x": 659.0, "y": 364.0, "vx": 3.5, "vy": -4.5}, {"x": 682.0, "y": 332.0, "vx": 6.0, "vy": -8.0}]
    assert live.outflow(blob, sun) and "outflow" in live.outflow(blob, sun)
    # Yang's Meyer comet of 2026-11-07: across, steady
    meyer = [{"x": 880.0, "y": 887.0, "vx": 3.0, "vy": -14.0}, {"x": 900.0, "y": 761.0, "vx": 2.5, "vy": -14.0}]
    assert live.outflow(meyer, sun) is None
    # a comet heading out and slowing, as a comet does: not outflow
    leaving = [dict(blob[0], vx=6.0, vy=-8.0), dict(blob[1], vx=3.5, vy=-4.5)]
    assert live.outflow(leaving, sun) is None


def test_only_lasco_keeps_sector_tracks_off_the_flow():
    from kreutz.instrument import INSTRUMENTS
    assert INSTRUMENTS["c2"].off_lane_whole and INSTRUMENTS["c3"].off_lane_whole
    assert not INSTRUMENTS["ccor1"].off_lane_whole and not INSTRUMENTS["ccor2"].off_lane_whole
