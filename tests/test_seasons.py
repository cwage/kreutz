"""Offline checks for the LASCO seasonal replay. No report archive required."""
from datetime import datetime, timedelta

from astropy.io import fits
import numpy as np
import pytest

from scripts import season_frames as frames, season_study as study, season_view as view


def test_observation_date_and_retractions():
    r = dict(id="report_ab_20250331193000", posted_utc="2025-03-31T23:30:00Z",
             date="2025-03-31", kind="Potential Comet", reporter="A", telescope="C2",
             group="Kreutz", points=[["2300", 10, 60], ["2312", 14, 55]])
    assert [row["time"] for row in frames.select([r])] == ["2025-03-31T23:00:00"]
    assert not list(frames.select([dict(r, date="2024-03-31")]))
    assert not list(frames.select([dict(r, points=[["2300", 10, 60], ["2300", 14, 55]])]))
    assert not list(frames.select([dict(r, status="unpublished")]))
    withdrawal = dict(r, kind="Retracting Report", id="report_ab_20250331193100",
                      posted_utc="2025-03-31T23:31:00Z", points=[])
    assert not list(frames.select([r, withdrawal]))


def test_exposure_selection_across_midnight():
    start = datetime(2025, 5, 31, 23, 48)
    offsets = [-20, 0, 3, 12, 24, 48, 60, 110, 111, 125]
    times = [start + timedelta(minutes=n) for n in offsets]
    assert frames.pick(times[::-1], start) == [times[i] for i in [1, 3, 4, 5, 6, 7]]
    assert frames.pick(times, start - timedelta(minutes=5)) == []
    assert len(frames.pick(times[:2] + times[-2:], start)) == 1


@pytest.mark.parametrize("roll", [0, 90, 180, -176.2])
def test_detector_conversion(roll):
    h = {"CRPIX1": 501, "CRPIX2": 521, "CROTA1": roll}
    x, y = frames.detector_xy(h, 509, 490)
    a = np.radians(roll)
    rotation = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    assert rotation @ [x-500, y-520] == pytest.approx([9, 13])


def test_detector_sample_is_unchanged_and_checks_metadata(tmp_path):
    t = datetime(2024, 6, 15)
    a = np.arange(1024 ** 2, dtype=np.int16).reshape(1024, 1024)
    header = fits.Header(dict(DETECTOR="C2", EXPTIME=20, CRPIX1=511, CRPIX2=510, CROTA1=0))
    header["DATE-OBS"], header["TIME-OBS"] = "2024/06/15", "00:00:00"
    path = tmp_path / "test.fts"
    fits.writeto(path, a, header)
    crop = frames.read_cutout("", path, "c2", t, 1000, 121)
    x, y = crop["origin"]
    w = 2 * frames.PAD
    np.testing.assert_array_equal(crop["pixels"], a[y:y+w, x:x+w])
    with pytest.raises(ValueError, match="metadata"):
        frames.read_cutout("", path, "c3", t, 1000, 121)
    small = tmp_path / "small.fts"
    fits.writeto(small, a[:128], header)
    with pytest.raises(ValueError, match="dimensions"):
        frames.read_cutout("", small, "c2", t, 1000, 121)


def test_recovery_rejects_reverse_single_hit_and_equal_control():
    maps = np.zeros((frames.N, study.SIDE, study.SIDE), np.float32)
    path = np.array([[[91 + 3*i, 100 - 4*i] for i in range(frames.N)]])
    maps[0, 100, 91] = 1000
    assert not study.score(maps, path)["passed"]
    for i, (x, y) in enumerate(path[0]):
        maps[i, y, x] = 4.5
    result = study.score(maps, path)
    assert result["passed"] and result["controls"] == 120
    assert not study.score(maps[::-1], path)["passed"]
    maps[1] = np.nan
    assert study.score(maps, path)["passed"]
    maps[2] = np.nan
    assert not study.score(maps, path)["passed"]
    maps.fill(0)
    for i, (x, y) in enumerate(path[0]):
        maps[i, y, x] = maps[i, y, x+14] = 4.5
    result = study.score(maps, path)
    assert result["beaten"] == 1 and not result["passed"]


def test_days_count_once_per_camera_with_missing_tests():
    r = dict(time="2024-06-02T10:00:00", camera="c2", id="a", frames=6,
             passed=True, median=5, score=12)
    rows = [r, dict(r, id="b", score=17, reverse=True), dict(r, camera="c3"),
            dict(camera="c2", id="d", frames=4, passed=False, time="2024-06-03T02:00:00"),
            dict(r, id="e", passed=False, time="2025-06-02T10:00:00")]
    counts, events = view.summarize(rows, "c2")
    assert counts[5] == dict(listed=3, six=2, tested=2, passed=1, reverse=1)
    assert [r["id"] for r in events] == ["b"]
    assert view.summarize(rows, "c3")[0][5]["passed"] == 1


def test_soho_matches_need_unique_timestamp_camera_and_family():
    line = "5001  Mar26,24 06:46:19   A.B         C3,C2    Kreutz  Mar26,24"
    assert view.catalog_keys([line, line]) == {"c2-20240326064619": 5001, "c3-20240326064619": 5001}
    other = line.replace("5001", "5002").replace("C3,C2", "C2").replace("Kreutz", "Kreutz?")
    assert view.catalog_keys([line, other]) == {"c3-20240326064619": 5001}
    assert not view.catalog_keys([line.replace("Kreutz", "Meyer")])
    assert not view.catalog_keys([line.replace("5001", "0032")])
