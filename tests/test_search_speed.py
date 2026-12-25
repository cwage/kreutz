"""The search's caches and shared passes: frames, star peaks and maps reused
across a live watcher's overlapping windows, the lane's samples under a date
or a timestamp, and the report archive grouped by observed day once."""

from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np

from kreutz import frames


def test_rolling_reader_tracks_replacements_and_evicts(tmp_path):
    read = frames.WindowCache(2).maps
    paths = [tmp_path / f"{i}.npy" for i in range(4)]
    for i, path in enumerate(paths):
        np.save(path, np.eye(5, dtype=np.float16) * (i + 1))
    a = read(paths[0])
    assert not a.flags.writeable
    np.testing.assert_equal(a, frames.read_map(paths[0]))
    assert read(paths[0]) is a
    read(paths[1])
    read(paths[2])
    assert read(paths[0]) is not a
    paths[3].replace(paths[0])
    np.testing.assert_equal(read(paths[0]), a * 4)


def test_each_unchanged_frame_is_cleaned_once_across_polls(monkeypatch, tmp_path):
    paths = [tmp_path / str(i) for i in range(3)]
    for p in paths:
        p.touch()
    monkeypatch.setattr(frames, "frame_time", lambda p: datetime(2026, 12, 1, int(p.name)))
    monkeypatch.setattr(frames, "INSTRUMENT", SimpleNamespace(dark_spots=True))
    monkeypatch.setattr(frames, "load", lambda p: (np.full((2, 2), int(p.name)), {"NAXIS1": 2, "NAXIS2": 2}))
    cleaned = []

    def clean(im):
        cleaned.append(im[0, 0])
        return im + 10

    monkeypatch.setattr(frames, "fill_dark", clean)
    cache = frames.WindowCache(16)
    a = frames.Sequence(paths[:2], cache=cache)
    b = frames.Sequence(paths[1:], cache=cache)
    assert a.raw(0)[0, 0] == 10
    assert a.raw(1) is b.raw(0) and not b.raw(0).flags.writeable
    assert b.raw(1)[0, 0] == 12
    assert cleaned == [0, 1, 2]
    assert frames.Sequence(paths[1:]).raw(0) is not b.raw(0)
    assert cleaned == [0, 1, 2, 1]


def test_star_peaks_reused_but_mask_follows_reference_header(monkeypatch, tmp_path):
    path = tmp_path / "frame"
    path.touch()
    monkeypatch.setattr(frames, "frame_time", lambda p: datetime(2026, 12, 1))
    monkeypatch.setattr(frames, "read_raw", lambda p: np.zeros((1, 1)))
    monkeypatch.setattr(frames, "load", lambda p: (None, {"NAXIS1": 1000, "NAXIS2": 1000}))
    monkeypatch.setattr(frames, "STAR_MIN_R", 350)
    calls = []

    def peaks(image):
        calls.append(1)
        return np.array([[100, 450, 100.2, 449.7], [100, 900, 100.5, 900.1]])

    monkeypatch.setattr(frames, "source_peaks", peaks)
    cache = frames.WindowCache(8)
    a = frames.Sequence([path], cache=cache)
    b = frames.Sequence([path], cache=cache)
    monkeypatch.setattr(a, "sun_rc", lambda: (100, 100))
    monkeypatch.setattr(b, "sun_rc", lambda: (100, 101))
    np.testing.assert_equal(a._sources(0), [[100.2, 449.7], [100.5, 900.1]])
    np.testing.assert_equal(b._sources(0), [[100.5, 900.1]])
    assert calls == [1]


def test_window_cache_retains_every_overlapping_layer(tmp_path, monkeypatch):
    paths = [tmp_path / str(n) for n in range(40)]
    for p in paths:
        p.touch()
    reads: list[int] = []
    peaks: list[int] = []

    def raw(path):
        reads.append(int(path.name))
        return np.array([int(path.name)])

    def sources(image):
        peaks.append(int(image[0]))
        return np.zeros((0, 4))

    monkeypatch.setattr(frames, "read_raw", raw)
    monkeypatch.setattr(frames, "source_peaks", sources)
    cache = frames.WindowCache(16)
    start = frames.BG_FRAMES + frames.BG_SKIP
    for i in range(start, len(paths)):
        # star_drift, background, current exposure, then aligned star layers
        cache.peaks(paths[i - 1])
        cache.peaks(paths[i])
        for p in paths[i - start:i - frames.BG_SKIP]:
            cache.raw(p)
        cache.raw(paths[i])
        for k in range(1, frames.STAR_FRAMES + 1):
            cache.peaks(paths[i - frames.BG_SKIP - k])
    assert sorted(reads) == list(range(len(paths)))
    assert sorted(peaks) == list(range(start - frames.BG_SKIP - frames.STAR_FRAMES, len(paths)))


def test_archive_shortlist_and_live_timestamp_use_the_same_lane(monkeypatch):
    from kreutz import lane
    when = datetime(2026, 12, 14, 17, 18)
    rows = [[210, 945, 5.5, -13., 0, "2026-12-12T09:24:33"]]
    monkeypatch.setattr(lane, "_SAMPLES", {when.date(): rows})
    assert lane.lane_samples(when.date()) is lane.lane_samples(when) is rows


def test_lane_index_preserves_midnight_late_posts_and_day_order(monkeypatch):
    from kreutz import shortlist
    early = datetime(2026, 11, 14).date()
    late = datetime(2026, 12, 17).date()
    base = dict(telescope=shortlist.INSTRUMENT.telescope, reporter="Observer", kind="Potential Comet",
                date=str(late), posted_utc="2026-12-17T01:00:00Z", points=[["0015", 600, 660], ["0030", 595, 654]])
    rows = [dict(base, id="late"), dict(base, id="archive", date=str(early)),
            dict(base, id="cross", points=[["2345", 620, 670], ["0015", 615, 665]]),
            dict(base, id="other", telescope="unrelated"), dict(base, id="empty", points=[])]
    days = [early, late - timedelta(days=2), late, late + timedelta(days=1)]
    original = shortlist.report_points
    expected = {}
    for day in days:
        for r, pts, _ in original(rows, day):
            expected[r["id"]] = (r, pts)
    assert list(expected) == ["archive", "cross", "late"]
    visited = []

    def count(batch, day):
        visited.append([r["id"] for r in batch])
        return original(batch, day)

    monkeypatch.setattr(shortlist, "report_points", count)
    assert shortlist.report_tracks(days, rows) == list(expected.values())
    assert visited == [["archive"], ["cross"], ["late", "cross"], ["late", "cross"]]
    assert shortlist.report_tracks([], rows) == []
