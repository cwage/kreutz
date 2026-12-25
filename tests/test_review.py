"""Early visual review, distinct from confirmation and from a delivery receipt."""

import base64
import importlib
import io
import json
import sys
from dataclasses import replace
from datetime import datetime, timedelta
from email.message import Message
from types import SimpleNamespace
from urllib.error import HTTPError

import numpy as np
import pytest
from PIL import Image

from kreutz import audit, frames, live, notify, review, score
from kreutz.search import Candidate


def entry():
    track = [{"time": f"2026-12-17T{t}:14", "x": x, "y": y, "vx": 0, "vy": -4.5}
             for t, x, y in [("10:15", 813, 1506), ("10:30", 813, 1500), ("10:45", 813, 1497), ("11:00", 812, 1492)]]
    return dict(track[-1], kind="shortlist", name="20261217T1100_812_1492", track=track,
                decided_utc="2026-12-17T11:18:00", first=track[0]["time"], last=track[-1]["time"],
                stack={"z": 4.2, "n": 11}, lane_px=33, flow_deg=3, review=True)


@pytest.mark.parametrize("args", [["--notify", "example"], ["--render"], ["--keep-days", "3"]])
def test_replay_cannot_page_render_or_prune(tmp_path, monkeypatch, args):
    monkeypatch.setattr(live, "LIVE", tmp_path)
    monkeypatch.setattr(sys, "argv", ["kreutz.live", *args])
    with pytest.raises(SystemExit) as stop:
        live.main(replay=True)
    assert stop.value.code == 2 and not list(tmp_path.iterdir())


def test_replay_clock_counts_processing_only_when_requested(monkeypatch):
    replay = importlib.import_module("scripts.live-replay")
    start = datetime(2026, 12, 4, 23, 59)
    monkeypatch.setattr(replay, "monotonic", lambda: 0.)
    fixed = replay.Clock(start, False)
    timed = replay.Clock(start, True)
    monkeypatch.setattr(replay, "monotonic", lambda: 35.)
    fixed.base += timedelta(seconds=120)
    timed.base += timedelta(seconds=120)
    assert fixed.now() == datetime(2026, 12, 5, 0, 1)
    assert timed.now() - fixed.now() == timedelta(seconds=35)


@pytest.mark.parametrize("mirror,failed", [(True, False), (True, True), (False, False)])
def test_mirror_reacts_to_arrivals_without_extra_feed_queries(monkeypatch, mirror, failed):
    start = datetime(2026, 12, 18, 23, 59, 45)
    elapsed = 0.
    polls = []

    class Clock:
        @staticmethod
        def now(tz):
            return (start + timedelta(seconds=elapsed)).replace(tzinfo=tz)

    def advance(seconds):
        nonlocal elapsed
        elapsed += seconds

    def sync(since):
        polls.append(elapsed)
        if failed and len(polls) == 1:
            raise OSError("no connection")
        return 0

    def paths(a, b):
        # New image at midnight, then a late image. An old file ages out.
        return [s for s, arrival in [("old", -10), ("midnight", 16), ("late", 33)]
                if arrival <= elapsed and (s != "old" or elapsed < 10)]

    monkeypatch.setattr(live, "datetime", Clock)
    monkeypatch.setattr(live, "time", SimpleNamespace(sleep=advance))
    monkeypatch.setattr(live, "sync", sync)
    monkeypatch.setattr(live, "frame_paths", paths)
    stream = live.frame_polls(timedelta(hours=12), mirrored=mirror)
    assert next(stream) == (start, ["old"])
    if mirror:
        assert next(stream) == (start + timedelta(seconds=20), ["midnight"])
        assert next(stream) == (start + timedelta(seconds=35), ["midnight", "late"])
        advance(14.)  # processing a local frame doesn't reset the feed timer
    assert next(stream) == (start + timedelta(seconds=120), ["midnight", "late"])
    assert polls == [0., 120.]


def test_invalid_replay_interval_does_not_create_output(tmp_path, monkeypatch):
    replay = importlib.import_module("scripts.live-replay")
    path = tmp_path / "replay"
    args = ["live-replay", "--out", str(path), "--from", "2026-12-05T00:30:00Z"]
    for end in (["--to", "2026-12-04T18:30:00-06:00"],
                ["--to", "2026-12-05T02:00", "--restart-at", "2026-12-05T03:00"]):
        monkeypatch.setattr(sys, "argv", args + end)
        with pytest.raises(SystemExit) as stop:
            replay.main()
        assert stop.value.code == 2 and not path.exists()


def test_replay_keeps_maps_private_and_can_rebuild_only_latest(tmp_path, monkeypatch):
    replay = importlib.import_module("scripts.live-replay")
    shared, out = tmp_path / "shared", tmp_path / "replay"
    shared.mkdir()
    monkeypatch.setattr(frames, "SIG_CACHE", shared)
    monkeypatch.setattr(frames, "_cache_path", lambda raw: shared / f"{raw.hour}.npy")
    monkeypatch.setattr(frames, "frame_time", lambda raw: raw)
    start = datetime(2026, 12, 18, 5)
    before = start - timedelta(hours=1)
    missing = before - timedelta(hours=1)
    for name in ("4.npy", "5.npy"):
        (shared / name).touch()
    warm, cold = replay.map_paths(out, None), replay.map_paths(out, start)
    assert warm(start) == shared / "5.npy"
    assert cold(start) == out / "sig" / "5.npy"
    assert cold(before) == shared / "4.npy"
    assert warm(missing) == cold(missing) == out / "sig" / "3.npy"
    cold(missing).parent.mkdir(parents=True)
    cold(missing).touch()
    (shared / "3.npy").touch()  # concurrent archive job fills the hole later
    assert cold(missing) == out / "sig" / "3.npy"


def test_replay_lane_hides_present_day_and_future_samples():
    replay = importlib.import_module("scripts.live-replay")
    obs = [0, 0, 0, 0, 0]
    rows = [obs + [t] for t in ("2026-11-30T23:45", "2026-12-01T00:00", "2026-12-02T00:00")]
    assert replay.prior_samples(rows + [obs], "2026-12-01") == rows[:1]


def test_as_of_never_seeds_a_future_veto_on_an_earlier_exposure(tmp_path):
    replay = importlib.import_module("scripts.live-replay")
    memories = [dict(time="2026-12-13T23:45:14", x=x, y=17, why="auto: star") for x in range(4)]
    decisions = [dict(last=memories[i]["time"], x=i, y=17, decided_utc=t) for i, t in enumerate(
        ("2026-12-13T23:59:59", "2026-12-14T00:00:00", "2026-12-14T00:02:10"))]
    (tmp_path / "known.jsonl").write_text("".join(json.dumps(m) + "\n" for m in memories))
    (tmp_path / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in decisions) + '{"unfinished":')
    start = datetime(2026, 12, 14)
    assert list(replay.prior_memories(tmp_path, start, True)) == memories[:1]
    assert list(replay.prior_memories(tmp_path, start, False)) == memories


def test_aligned_display_drops_spikes_and_masks_sparse_pixels():
    maps = np.array([[0., 2., 1., 1.], [0., 2., 1., 1.], [90., 2., 8., np.nan], [0., 2., np.nan, np.nan]])
    a = review.aligned_map(maps)
    np.testing.assert_allclose(a, [0., 6 / np.sqrt(3), np.sqrt(2), np.nan])


def test_review_animation_uses_utc_across_rolling_windows():
    end = datetime(2026, 12, 5, 0, 0, 14)
    times = [end - i * live.FRAME for i in range(10, -1, -1)]
    exposures = []

    def raw(i):
        exposures.append(i)
        return np.zeros((100, 100), np.float32)

    seq = SimpleNamespace(times=times, raw=raw, significance=lambda i: np.zeros((100, 100), np.float32),
                          report_to_rc=lambda x, y: (99 - y, x))
    track = [dict(time=t.isoformat(), frame=74, x=50, y=y, vx=0, vy=-3, per_frame=[2.] * 8)
             for t, y in zip(times[-2:], (53, 50))]
    frames = review.review_frames(seq, track, "steady")
    assert exposures == list(range(2, 11)) and len(frames) == 9
    assert frames[0].size == (729, 296)
    assert np.any(np.asarray(frames[0])[269:] != np.asarray(frames[-1])[269:])


def test_review_blink_field_uses_detector_pixels_and_has_no_predictions(tmp_path, monkeypatch):
    end = datetime(2026, 12, 5, 0, 0, 14)
    times = [end - k * live.FRAME for k in range(6, -1, -1)]
    maps = np.zeros((7, 100, 100), dtype=np.float32)
    track = []
    for i, t in enumerate(times):
        x, y = 20 + i, 52 - 3*i
        maps[i, 99-y, x] = 1
        if i >= 5:
            track.append(dict(time=t.isoformat(), x=x, y=y, vx=1, vy=-3, per_frame=[2.] * 6))
    seq = SimpleNamespace(times=times, raw=maps.__getitem__, significance=maps.__getitem__,
                          report_to_rc=lambda x, y: (99-y, x))
    monkeypatch.setattr(live, "LIVE", tmp_path)
    folder = tmp_path / "shortlist"
    folder.mkdir()
    gif = folder / "test.gif"
    live.animation(seq, track, gif, review=True, method="orbit")
    html = gif.with_suffix(".html").read_text()
    field = json.loads(html.split("const data = ")[1].split(";")[0])
    assert set(field) == {"times", "origin", "side", "png"}
    assert field["times"] == [t.isoformat() for t in times]
    side = field["side"]
    left, top = field["origin"]
    with Image.open(io.BytesIO(base64.b64decode(field["png"]))) as sheet:
        assert sheet.size == (3 * side, 7 * side) and max(sheet.size) <= 8000
        panels = np.asarray(sheet).reshape(7, side, 3, side)
        for i, panel in enumerate(panels):
            assert panel[52 - 3*i - top, :, 20+i-left].tolist() == [255] * 3
            assert panel[:, :, : -left].max() == 0  # outside the field
    # The link is advertised only when the review file is present.
    e = dict(entry(), gif="shortlist/test.gif", decided_utc=datetime.now(live.timezone.utc).replace(tzinfo=None).isoformat())
    (tmp_path / "shortlist.jsonl").write_text(json.dumps(e) + "\n")
    live.write_status([], [], end)
    row, = json.loads((tmp_path / "status.json").read_text())["shortlist"]
    assert row["blink"] == "shortlist/test.html"


def test_review_selection_and_dedup_after_restart(monkeypatch, tmp_path):
    monkeypatch.setattr(live, "LIVE", tmp_path)
    e = entry()
    c = dict(e["track"][-1], y=1488)
    t = datetime(2026, 12, 17, 11, 15, 14)
    monkeypatch.setattr(live, "in_lane", lambda *args: True)
    stack = SimpleNamespace(z_at=lambda: 4.2)
    assert live.for_review(None, c, 33, 3, stack)
    assert not live.for_review(None, c, 131, 3, stack)
    assert not live.for_review(None, c, 33, 13, stack)
    assert not live.for_review(None, c, 33, 3, None)
    assert not live.for_review(None, c, 33, 3, SimpleNamespace(z_at=lambda: 2.9))
    monkeypatch.setattr(live, "in_lane", lambda *args: False)
    assert not live.for_review(None, c, 33, 3, stack)
    assert not live.reviewed(c, t)
    (tmp_path / "shortlist.jsonl").write_text(json.dumps(e) + "\n")
    assert live.reviewed(c, t)
    assert not live.reviewed(dict(c, x=925), t)
    (tmp_path / "shortlist.jsonl").write_text(json.dumps(dict(e, review=False)) + "\n")
    assert not live.reviewed(c, t)


def test_pair_precedes_main_decision_but_does_not_repeat_it_across_a_miss():
    t = datetime(2026, 11, 9, 20, 30, 14)
    c = dict(time=t.isoformat(), x=1085., y=1373., vx=-4., vy=-6., score=10.1)
    chain = [dict(c, time=(t - k * live.FRAME).isoformat(), x=1085 + 4*k, y=1372 + 6*k)
             for k in (3, 2, 1)]
    assert not live.already_tracked(c, t, [chain[-2:]], 3)
    assert live.already_tracked(c, t, [chain], 3)
    assert live.already_tracked(c, t, [chain + [c]], 3)
    assert not live.already_tracked(c, t + live.FRAME, [chain], 3)
    assert not live.already_tracked(dict(c, x=1100), t, [chain], 3)
    assert not live.already_tracked(dict(c, vx=2), t, [chain], 3)


def test_new_report_retires_the_review_on_screen_only(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "LIVE", tmp_path)
    e = dict(entry(), reports_checked=True)
    log = tmp_path / "shortlist.jsonl"
    log.write_text(json.dumps(e) + "\n")
    now = datetime.fromisoformat(e["decided_utc"])
    old = dict(posted_utc="2026-12-17T10:55:10Z")
    post = dict(id="report_test_20261217062500", posted_utc="2026-12-17T11:25:00Z", how="position")
    calls = []

    def lookup(track, t, reps):
        calls.append(reps)
        assert track == e["track"] and t.isoformat() == e["last"]
        return post

    monkeypatch.setattr(live, "reported_by", lookup)
    assert not live.shortlist_status(now, [old])[0].get("known") and not calls
    row, = live.shortlist_status(now + timedelta(minutes=15), [old, post])
    assert calls == [[post]] and row["known"] == dict(post, url=live.report_url(post["id"]))
    assert "track" not in row and row["decided_utc"] == e["decided_utc"]
    assert json.loads(log.read_text()) == e
    assert not live.shortlist_status(now + timedelta(days=2), [post])


def test_dashboard_retires_only_the_shortlist_object_that_was_promoted(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "LIVE", tmp_path)
    e = dict(entry(), reports_checked=True, reports_checked_utc="2026-12-17T11:17:50")
    log = tmp_path / "shortlist.jsonl"
    log.write_text(json.dumps(e) + "\n")
    now = datetime.fromisoformat(e["decided_utc"])
    following = dict(stage="candidate", x=812, y=1488, last_seen="2026-12-17T11:15:14")

    def upgraded(**kw):
        return live.shortlist_status(now, [], [dict(following, **kw)])[0].get("upgraded")

    assert not upgraded()
    assert upgraded(report_paged=True)
    assert upgraded(stage="confirmed")
    assert not upgraded(report_paged=True, x=950)
    assert not upgraded(report={"how": "time"})
    assert upgraded(report={"how": "orbit"})
    # Posted while the watcher prepared the GIF, before decided_utc.
    post = dict(posted_utc="2026-12-17T11:17:54Z", id="report_cw_20261217061754", how="position")
    monkeypatch.setattr(live, "reported_by", lambda track, t, reps: reps[0])
    assert live.shortlist_status(now, [post])[0]["known"]["id"] == post["id"]
    assert json.loads(log.read_text()) == e


def test_shortlist_restarts_from_compatible_recent_state_only(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "LIVE", tmp_path)
    settings = [8, 6.0, 1, 5.0, 4]
    track = entry()["track"][:-1]
    newest = datetime.fromisoformat(track[-1]["time"])
    span = timedelta(hours=13)
    state = {"settings": settings, "chains": [track], "orbit": [track[-1]]}

    def restored(config=settings, age=timedelta(minutes=15)):
        sl = {"settings": config, "chains": []}
        live.load_state(newest + age, span, shortlist=sl)
        return sl["chains"]

    live.save_state({newest}, [], [], span)
    assert not restored()  # old file
    live.save_state({newest}, [], [], span, shortlist=state)
    assert restored() == [track]
    sl = {"settings": settings}
    live.load_state(newest, span, shortlist=sl)
    assert sl == state
    assert not restored([8, 6.0, 1, 5.5, 4])
    assert not restored(age=span + timedelta(hours=1))
    assert live.load_state(newest, span) == ({newest}, [], [])


def test_short_orbits_need_seven_consecutive_contributing_frames():
    t = datetime(2026, 12, 5, 0, 0, 14)
    a = Candidate(6, 845, 1407, -0.5, -6.0, 5.70, [1.2, 1.9, 1.5, 2.4, 3.9, 3.0])
    b = Candidate(7, 845, 1401, -0.5, -6.0, 6.08, [1.9, 1.5, 2.4, 3.9, 3.0, 2.1])
    prev, empty = live.orbit_review_pairs([], [a], t - live.FRAME, 0)
    assert not empty
    current, pairs = live.orbit_review_pairs(prev, [b], t, 0)
    assert pairs == [prev + current]
    assert not live.orbit_review_pairs(prev, [b], t + live.FRAME, 0)[1]
    assert not live.orbit_review_pairs(prev, [b], t, 6.5)[1]  # disturbed window
    for bad in (replace(b, per_frame=b.per_frame[1:]), replace(b, per_frame=[0, 0, 0, 0, 0, 5]),
                replace(b, score=5.99), replace(b, x=848), replace(b, vx=1.0)):
        assert not live.orbit_review_pairs(prev, [bad], t, 0)[1]


def test_c2_review_waits_for_five_more_frames_across_restart(monkeypatch, tmp_path):
    step = timedelta(minutes=12)
    monkeypatch.setattr(live, "FRAME", step)
    monkeypatch.setattr(live, "LIVE", tmp_path)
    times = [datetime(2026, 12, 12, 8, 36) + k * step for k in range(11)]
    # As in C2 on Dec 12, the first linked peak was below the moving
    # threshold. The following two were retained by the main search.
    hits = [[dict(x=205 + 6*i, y=958 - 13*i, vx=6, vy=-13, score=s, per_frame=[2.] * 4)]
            for i, s in enumerate([5.82, 6.25, 6.19])] + [[]] * 5
    history: list[tuple | list] = []
    for i, cs in enumerate(hits[:-1]):
        # The full batch can already be on disk. Wait for processing too.
        assert not live.c2_later_tracks(history, cs, 6., times, i+3)
        if i == 3:
            span = timedelta(hours=8)
            state: dict[str, list] = {"settings": [4, 5.5, 0], "chains": [], "c2": history}
            live.save_state({times[i+3]}, [], [], span, shortlist=state)
            resumed = dict(state, c2=[])
            live.load_state(times[i+3], span, shortlist=resumed)
            history = resumed["c2"]
            assert len(history) == 4
    ch, = live.c2_later_tracks(history, [], 6., times, 10)
    assert [c["time"] for c in ch] == [t.isoformat() for t in times[3:6]]
    assert "time" not in hits[0][0]
    assert len(history) == 8
    monkeypatch.setattr("kreutz.stackcheck.CADENCE", step)
    seq = SimpleNamespace(times=times, index=times.index)
    assert review.exposures(seq, ch, "later")[0] == list(range(11))
    # An inserted exposure, a stale batch and a long gap all invalidate it.
    assert not live.c2_later_tracks(history[:-1], [], 6., times[:-2] + [times[-1]], 9)
    assert not live.c2_later_tracks(history[:-1], [], 6., times + [times[-1] + 6*step], 10)
    assert not live.c2_later_tracks(history[:-1], [], 6., times[:-1] + [times[-1] + 6*step], 10)
    for i, cut in enumerate([5.5, 6.5, 6.5]):
        modified = list(history[:-1])
        modified[i] = (modified[i][0], cut, modified[i][2])
        assert not live.c2_later_tracks(modified, [], 6., times, 10)


def test_c2_later_requires_two_independent_stacks(monkeypatch):
    t = datetime(2026, 12, 12, 9, 36)
    times = [t + timedelta(minutes=12*k) for k in range(6)]
    seq = SimpleNamespace(times=times)
    ch = [dict(time=(t - timedelta(minutes=12*k)).isoformat(), x=217-6*k, y=932+13*k, vx=6, vy=-13)
          for k in (2, 1, 0)]
    row = dict(track=ch, lane_px=8, flow_deg=28, method="later")
    def good():
        return SimpleNamespace(n=5, z_at=lambda: 4.4, values=[2.] * 5,
                               summary=lambda: {"n": 5, "z": 4.4, "beaten": 0})
    first, later = good(), good()
    monkeypatch.setattr(live, "track_stack", lambda *a: first)

    def check_later(s, where, start, end):
        assert start == times[1] and end == times[-1]
        np.testing.assert_allclose(where(end), (247, 867))
        return later

    monkeypatch.setattr(live, "stack_along", check_later)
    monkeypatch.setattr(live, "escape_ratio", lambda points: 0.7)
    monkeypatch.setattr(live, "INSTRUMENT", live.INSTRUMENTS["c2"])
    monkeypatch.setattr(live, "follow", lambda *a: SimpleNamespace(is_star=False, is_stationary=False))
    monkeypatch.setattr(live, "latest_reports", lambda: [])
    assert live.check_shortlist(row, seq, 0, None, [], [])
    assert row["through"] == times[-1].isoformat() and row["later"] == later.summary()
    for name, val in [("n", 4), ("z_at", lambda: 2.9), ("values", [2., 2., 0., 2., 2.]),
                      ("summary", lambda: {"beaten": 1})]:
        for target in (first, later):
            with monkeypatch.context() as mp:
                mp.setattr(target, name, val)
                assert not live.check_shortlist(row.copy(), seq, 0, None, [], [])


def test_c2_click_axes_use_soho_report_pixels(monkeypatch):
    from kreutz import evaluate
    monkeypatch.setattr(evaluate, "INSTRUMENT", live.INSTRUMENTS["c2"])
    t = datetime(2026, 12, 12, 9, 36)
    for flip in (False, True):
        monkeypatch.setattr(evaluate, "soho_flipped", lambda *a: flip)
        origin, dx, dy = np.array(review.report_axes(t, 150, 830))
        xy = origin + 67 * dx + 102 * dy
        np.testing.assert_allclose(xy, evaluate.own_report_xy(t, 217, 932), atol=1e-9)


def test_orbit_pair_must_beat_every_offset(monkeypatch):
    monkeypatch.setattr(live, "in_lane", lambda *a: True)
    st = SimpleNamespace(z_at=lambda: 3.6, summary=lambda: {"beaten": 0})
    c = entry()["track"][-1]
    assert not live.for_review(None, c, 49, 14, st)
    assert live.for_review(None, c, 49, 14, st, method="orbit")
    assert not live.for_review(None, c, 49, 14, st, method="steady")
    assert not live.for_review(None, c, 49, 21, st, method="orbit")
    st.summary = lambda: {"beaten": 1}
    assert not live.for_review(None, c, 49, 14, st, method="orbit")
    assert not live.for_review(None, c, 49, 8, st, method="steady")


def test_steady_pair_uses_the_common_velocity_over_nine_frames():
    a = dict(time="2026-12-14T15:00:14", x=893, y=1685, vx=-0.5, vy=-4.5, score=5.2, per_frame=[1.0] * 8)
    b = dict(a, time="2026-12-14T15:15:14", x=892, y=1680, score=5.01)
    assert live.steady_pair([a, b])
    start, end = live.stack_span([a, b])
    where = review.steady_path([a, b])
    assert where(start) == (896.25, 1716.25) and where(end) == (892.25, 1680.25)
    for bad in (dict(b, vx=0), dict(b, x=890), dict(b, score=4.9), dict(b, per_frame=[1.5] * 7),
                dict(b, per_frame=[1.5] * 7 + [0.9]), dict(b, time="2026-12-14T15:30:14")):
        assert not live.steady_pair([a, bad])


def test_single_window_needs_seven_contributors_and_a_positive_eighth():
    c = dict(score=5.3, per_frame=[1.0] * 7 + [0.3])
    assert live.earlier_candidate(c, 6)
    assert not live.earlier_candidate(c, 5.3)
    for bad in (dict(c, score=4.99), dict(c, score=6.0), dict(c, per_frame=[2.] * 7),
                dict(c, per_frame=[2.] * 7 + [0.]), dict(c, per_frame=[2.] * 6 + [0.9, 0.8])):
        assert not live.earlier_candidate(bad, 6)


def supporting_frames():
    t = datetime(2026, 12, 18, 5, 45, 14)
    c = dict(time=t.isoformat(), x=746., y=1301., vx=1., vy=-5.5, per_frame=[1.] * 8)
    st = live.Stack()
    st.times = [t - live.FRAME * k for k in range(11, -1, -1)]
    st.values = [2.5] * 12
    st.null = [np.linspace(1.0, 1.4, len(st.offs)).tolist() for _ in st.times]
    return c, st


def test_earlier_exposures_and_search_window_each_drop_their_own_peak(monkeypatch):
    c, st = supporting_frames()
    monkeypatch.setattr(live, "stack_along", lambda *args: st)
    seq = SimpleNamespace(times=st.times)
    indices, path = review.exposures(seq, [c], "earlier")
    assert indices == list(range(12)) and path(st.times[0]) == (735., 1361.5)
    assert live.earlier_stack(seq, [c]) is st
    for a, b in ((0, 4), (4, 12)):
        st.values = [3.] * 12
        st.values[a:b] = [50.] + [1.1] * (b - a - 1)
        assert st.z_at() > 3.5  # together they'd pass
        assert live.earlier_stack(seq, [c]) is None
    st.values = [3.] * 12
    st.times[2] = st.times[3]  # duplicate or missing exposure
    assert live.earlier_stack(seq, [c]) is None


def test_earlier_exposures_only_request_one_visual_review(tmp_path, monkeypatch):
    c, st = supporting_frames()
    seq = SimpleNamespace(times=st.times, shape=(1920, 2048))
    candidate = Candidate(11, c["x"], c["y"], c["vx"], c["vy"], 5.3, c["per_frame"])
    monkeypatch.setattr(live, "LIVE", tmp_path)
    monkeypatch.setattr(live, "stack_along", lambda *a: st)
    monkeypatch.setattr(live, "lane_px", lambda *a: 126)
    monkeypatch.setattr(live, "flow_off", lambda *a: 17)
    monkeypatch.setattr(live, "in_lane", lambda *a: True)
    monkeypatch.setattr(live, "pageworthy", lambda *a: True)
    for name in ("same_as_yesterday", "line_stack", "line_like"):
        monkeypatch.setattr(live, name, lambda *a: None)
    monkeypatch.setattr(live, "line_score", lambda *a: 0.)
    monkeypatch.setattr(live, "follow", lambda *a: SimpleNamespace(is_star=False, is_stationary=False))
    monkeypatch.setattr(live, "latest_reports", lambda: [])
    monkeypatch.setattr(live, "animation", lambda *a, **kw: None)
    monkeypatch.setattr(live, "escape_ratio", lambda fit: 0.8 if len(fit) == 3 else 2.0)
    calls = []
    monkeypatch.setattr(live, "dispatch", lambda notify, path: calls.append(path))

    def run(enabled=True, disturbed=0.):
        return live.shortlist_window(seq, 11, st.times[-1], [candidate], 5., 4, 1, [], [], [], None,
                                     (1024, 960), disturbed, review_pages=enabled)

    monkeypatch.setattr(live, "review_rms", lambda fit: 4.1)
    run()
    monkeypatch.setattr(live, "review_rms", lambda fit: 3.9)
    run(False)
    run(disturbed=5.1)
    seq.times = st.times + [st.times[-1] + 5 * live.FRAME]
    assert run()  # the chain still grows when an interruption would be stale
    assert not calls
    seq.times = st.times + [st.times[-1] + 4 * live.FRAME]
    chains = run()
    run()  # same peak after a restart
    path, = calls
    d = json.loads(path.read_text())
    assert d["review"] and d["method"] == "earlier" and d["report"] == []
    assert d["track"] == chains[0] and len(d["track"]) == 1
    assert d["stack_start"] == "2026-12-18T03:00:14"
    assert (d["earlier"]["n"], d["trigger"]["n"], d["stack"]["n"]) == (4, 8, 12)
    title, lines, priority, _ = notify.compose(d, path.name)
    assert "REVIEW" in title and "4 earlier" in lines[1] and priority == "default"


def test_review_orbit_uses_the_span_of_the_stack_even_with_missing_frames():
    c, st = supporting_frames()
    before = dict(c, time=st.times[-2].isoformat(), x=c["x"] - 1, y=c["y"] + 5.5)
    st.times.pop(4)
    points = live.review_path([before, c], st)
    assert [p["time"] for p in points] == [st.times[i].isoformat() for i in [0, 5, 10]]
    assert points[0]["time"] < before["time"]
    assert points[0]["y"] == pytest.approx(c["y"] + 11 * 5.5)
    assert not live.review_path([before, c], None)


def test_review_checks_reports_and_vetoes(monkeypatch):
    e = entry()
    seq = SimpleNamespace(times=[datetime.fromisoformat(e["last"])])
    times = [datetime.fromisoformat(c["time"]) for c in e["track"]]
    monkeypatch.setattr(live, "track_stack", lambda *a: SimpleNamespace(times=times, summary=lambda: e["stack"]))
    monkeypatch.setattr(live, "for_review", lambda *a, **kwargs: True)
    monkeypatch.setattr(live, "review_rms", lambda ch: 1.1)
    monkeypatch.setattr(live, "line_like", lambda *a: None)
    monkeypatch.setattr(live, "escape_ratio", lambda ch: 0.6)
    monkeypatch.setattr(live, "follow", lambda *a: SimpleNamespace(is_star=False, is_stationary=False))
    monkeypatch.setattr(live, "latest_reports", lambda: [{"id": "old"}])
    monkeypatch.setattr(live, "other_instruments", lambda ch, reps: [])
    monkeypatch.setattr(live, "reported_by", lambda ch, t, reps: reps[0])
    assert not live.check_shortlist(e, seq, 0, None, [], None)
    assert e["known"]["id"] == "old"
    monkeypatch.setattr(live, "latest_reports", lambda: None)
    assert not live.check_shortlist(e, seq, 0, None, [], [{"id": "cached"}])
    assert e["known"]["id"] == "cached" and not e["reports_checked"]
    monkeypatch.setattr(live, "reported_by", lambda *a: None)
    assert live.check_shortlist(e, seq, 0, None, [], None)
    assert e["review_rms_px"] == 1.1
    for rms in (None, 6.1, 35.09, float("nan")):
        monkeypatch.setattr(live, "review_rms", lambda ch: rms)
        assert not live.check_shortlist(e, seq, 0, None, [], None)
    monkeypatch.setattr(live, "review_rms", lambda ch: 1.1)
    monkeypatch.setattr(live, "other_instruments", lambda *a: [{"id": "elsewhere"}])
    assert not live.check_shortlist(e, seq, 0, None, [], None)
    monkeypatch.setattr(live, "escape_ratio", lambda ch: 3)
    assert not live.check_shortlist(e, seq, 0, None, [], None)


def test_review_never_suppresses_report_or_revives_a_held_page():
    e = entry()
    title, lines, priority, _ = notify.compose(e, "test.json")
    assert "REVIEW" in title and priority == "default"
    assert "Unconfirmed" in " ".join(lines) and "Form" not in " ".join(lines)
    assert "2026-12-17 11:00 UTC" in lines[0]
    offline = notify.compose(dict(e, reports_checked=False), "test.json")
    assert "Live report lookup failed." in offline[1]
    assert notify.compose(dict(e, review=False), "test.json") is None
    assert notify.compose(dict(e, known={"id": "r"}), "test.json") is None
    watch = dict(e, kind=None, paged=True, page="watching")
    assert notify.compose(dict(watch, paged=False), "test.json") is None
    assert "REVIEW" in notify.compose(watch, "test.json")[0]
    assert notify.compose(dict(watch, review=False), "test.json") is None
    report = dict(watch, kind="report", stack=None, report=["1015 813 1506"])
    title, lines, priority, _ = notify.compose(report, "test.report.json")
    assert "REPORT" in title and priority == "urgent" and "1015 813 1506" in lines


def test_prior_report_outside_position_match_is_only_a_hint(monkeypatch):
    monkeypatch.setattr(live, "INSTRUMENT", live.INSTRUMENTS["ccor2"])
    ch = entry()["track"]
    a = datetime(2026, 12, 16, 18)
    pts = [(a, 822, 1840), (a + timedelta(minutes=15), 822, 1835)]
    earlier = dict(id="prior", telescope="CCOR2", reporter="Somebody", group="Kreutz",
                   posted_utc="2026-12-16T18:45:00Z", kind="Potential Comet")
    monkeypatch.setattr(live, "report_points", lambda reps, day: [(earlier, pts, a + timedelta(minutes=45))])
    monkeypatch.setattr(live, "trial_rms", lambda points, family: [6.37] if points[:2] == pts and len(points) == 5 else [])
    hint = live.possible_return(ch, [earlier])
    assert hint["how"] == "trial" and hint["rms_px"] == 6.37
    assert hint["how"] not in score.comets.MATCHED
    assert not live.possible_return(ch[:2], [earlier])
    assert not live.possible_return(ch, [])
    monkeypatch.setattr(live, "trial_rms", lambda *a: [8.1])
    assert not live.possible_return(ch, [earlier])
    monkeypatch.setattr(live, "trial_rms", lambda *a: [0.3])
    monkeypatch.setattr(live, "retracted", lambda reps: {"prior"})
    assert not live.possible_return(ch, [earlier])
    monkeypatch.setattr(live, "retracted", lambda reps: set())
    pts[-1] = (a + timedelta(hours=8), 820, 1650)
    assert not live.possible_return(ch, [earlier])
    d = dict(track=ch, kind="report", possible_return=hint, report=["1030 813 1500"])
    title, lines, priority, _ = notify.compose(d, "abc.report.json")
    assert "check earlier report" in title and priority == "default"
    assert "prior" in lines[0] and "1030 813 1500" in lines
    conf = dict(d, kind="confirmed", paged=False, found_by="orbit", frames=5)
    assert notify.compose(conf, "abc.confirmed.json")[2] == "default"
    assert notify.compose(dict(conf, report_paged=True), "abc.confirmed.json")[2] == "low"
    assert notify.compose(dict(conf, known={"id": "prior"}), "abc.confirmed.json") is None


def test_distant_sky_coincidence_cannot_overwrite_a_ccor2_hint(monkeypatch):
    monkeypatch.setattr(live, "INSTRUMENT", live.INSTRUMENTS["ccor2"])
    monkeypatch.setattr(live, "reported_by", lambda *a, **k: None)
    monkeypatch.setattr(live, "sky_agrees", lambda *a, **k: True)
    prior = dict(id="earlier", reporter="A", telescope="CCOR2", posted_utc="2026-12-16T01:30:00Z",
                 last_utc="2026-12-16T01:00:00", group="Kreutz", kind="Potential Comet")
    later = dict(prior, id="later", reporter="B", posted_utc="2026-12-16T19:30:00Z", last_utc="2026-12-16T19:00:00")
    monkeypatch.setattr(live, "own_reports", lambda *a: [prior, later])
    monkeypatch.setattr(live, "other_kreutz", lambda *a: [])
    e = entry()
    reps = [prior, later]
    assert live.matched_report(e["track"], reps, held=True) is None
    alert = dict(e, kind="confirmed", alert="alerts/a.json")
    files = dict(alert=dict(e, possible_return=dict(later, how="trial", rms_px=6.37)), confirmed={})
    t = datetime.fromisoformat(e["time"])
    s = live.status([], [], t, [alert], t, files_of=lambda name: files, reps=reps)
    report = s["recent"][0]["report"]
    assert report["id"] == "later" and report["how"] == "trial" and report["url"]
    # Discarding a stale coincidence should still leave an independent
    # sighting from another camera eligible for the usual sky match.
    other = dict(later, id="elsewhere", telescope="C2", last_utc=e["time"])
    monkeypatch.setattr(live, "other_kreutz", lambda *a: [other])
    assert live.matched_report(e["track"], reps, held=True) == dict(other, how="sky")
    # On Nov 3 a different C2 comet 16 hours later used to replace
    # the hint and earn 15 hours of spurious lead time.
    other["last_utc"] = (t + timedelta(hours=16)).isoformat()
    assert live.matched_report(e["track"], reps, held=True) is None
    s = live.status([], [], t, [alert], t, files_of=lambda name: files, reps=reps)
    assert s["recent"][0]["report"]["how"] == "trial"
    first = datetime.fromisoformat(e["first"])
    for at in (first - timedelta(hours=12), t + timedelta(hours=12)):
        other["last_utc"] = at.isoformat()
        assert live.matched_report(e["track"], reps, held=True) == dict(other, how="sky")
    other["last_utc"] = (first - timedelta(hours=12, seconds=1)).isoformat()
    assert live.matched_report(e["track"], reps, held=True) is None
    monkeypatch.setattr(live, "reported_by", lambda *a: dict(prior, how="orbit"))
    assert live.matched_report(e["track"], reps, held=True)["id"] == "earlier"


def test_lasco_checks_measured_point_before_a_page_and_in_old_logs(monkeypatch):
    from kreutz import evaluate
    inst = live.INSTRUMENTS["c2"]
    for module in (live, score, evaluate):
        monkeypatch.setattr(module, "INSTRUMENT", inst)
    for module in (live, evaluate):
        monkeypatch.setattr(module, "FRAME", inst.cadence)
    monkeypatch.setattr(evaluate, "soho_flipped", lambda *a: False)
    t = datetime(2026, 12, 10, 13, 26, 6)
    # Use a synthetic north-up point so this also tests roll conversion
    # independently of the roll state of any local archive.
    xy = evaluate.own_report_xy(t.replace(minute=36, second=0), 120, 898)
    r = dict(id="known", kind="Known Comet Now Entering", group="Kreutz", reporter="Observer",
             telescope="C2", posted_utc="2026-12-10T14:15:22Z", points=[["1336", *xy]])
    pt = (t, 118.45, 906.66, 1.74, -10.02)
    assert live.entering_at(*pt, [r])["id"] == "known"
    assert live.entering_at(*pt, [dict(r, kind="Potential Comet")]) is None
    assert live.entering_at(*pt, [dict(r, telescope="C3")]) is None
    assert live.entering_at(t, 138, *pt[2:], [r]) is None
    assert live.entering_at(t - inst.cadence, 116.71, 916.68, *pt[3:], [r]) is None
    seq = SimpleNamespace(times=[t], shape=(1024, 1024), sun_rc=lambda: (510, 510), significance=lambda i: None)
    monkeypatch.setattr(live, "occulted_r", lambda *a: None)
    monkeypatch.setattr(live, "measure", lambda *a, **k: [(t, pt[1], pt[2], 5.)])
    checked = []
    monkeypatch.setattr(live, "extend_stack", lambda f, *a: checked.append(f.get("known")))
    start = datetime(2026, 12, 10, 12, 48, 34)
    c = dict(time=start.isoformat(), x=113, y=938, vx=1, vy=-9.5)
    pending = dict(c, t=start, alert="a.json", track=[c], points=[], stack={"n": 5})
    live.follow_up(seq, 0, [pending], None, reps=[r])
    assert checked[0]["id"] == "known"
    confirm = dict(kind="confirmed", last=t.isoformat(), x=pt[1], y=pt[2], vx=pt[3], vy=pt[4])
    assert score.matching_posts([c], [confirm], [r]) == [r]
    assert not score.matching_posts([c], [], [r])
    monkeypatch.setattr(live, "retracted", lambda reps: {"known"})
    assert live.entering_at(*pt, [r]) is None


@pytest.mark.parametrize("rejected", [False, True])
def test_review_attachment_and_one_receipt(tmp_path, monkeypatch, rejected):
    e = entry()
    p = tmp_path / "shortlist" / (e["name"] + ".json")
    p.parent.mkdir()
    p.write_text(json.dumps(e))
    p.with_suffix(".gif").write_bytes(b"review animation")
    monkeypatch.setenv("NTFY_TOPIC", "example")
    monkeypatch.setenv("NTFY_SERVER", "https://example.invalid")
    requests = []

    def send(req, timeout):
        requests.append(req)
        assert not (tmp_path / "pages.jsonl").exists()
        if rejected and len(requests) == 1:
            raise HTTPError(req.full_url, 413, "too large", Message(), None)
        from contextlib import nullcontext
        return nullcontext(SimpleNamespace(status=200))

    monkeypatch.setattr(notify.urllib.request, "urlopen", send)
    notify.post(p)
    assert requests[0].get_method() == "PUT" and requests[0].data == b"review animation"
    assert requests[0].get_header("Filename") == p.with_suffix(".gif").name
    assert len(requests) == 1 + rejected
    if rejected:
        assert requests[-1].data == b"" and not requests[-1].get_header("Filename")
    receipt, = audit.records(tmp_path / "pages.jsonl")
    assert receipt["file"] == "shortlist/" + p.name and receipt["review"]
    assert "example" not in str(receipt)
    (tmp_path / "shortlist.jsonl").write_text(json.dumps(e) + "\n")
    row, = audit.decisions(tmp_path)
    assert row["accepted_utc"] == receipt["accepted_utc"]


def test_no_receipt_when_silent_or_failed(monkeypatch, tmp_path):
    e = entry()
    p = tmp_path / "alerts" / "test.json"
    p.parent.mkdir()
    p.write_text(json.dumps(dict(e, review=False)))
    monkeypatch.setenv("NTFY_TOPIC", "example")
    monkeypatch.setattr(notify, "_send", lambda *a, **kw: pytest.fail("silent decision sent"))
    notify.post(p)
    p.write_text(json.dumps(e))

    def fail(*args, **kw):
        raise OSError("network unavailable")

    monkeypatch.setattr(notify, "_send", fail)
    with pytest.raises(OSError):
        notify.post(p)
    assert not (tmp_path / "pages.jsonl").exists()


def test_audit_does_not_credit_a_silent_fade(tmp_path):
    e = entry()
    r = {"id": "yang", "posted_utc": "2026-12-17T14:19:25Z"}
    pts = [(datetime(2026, 12, 17, 10, 30), 813, 1500), (datetime(2026, 12, 17, 12, 30), 812, 1463)]
    alert = dict(e, kind="alert", paged=True, alert="/data/live/alerts/test.json", review=False)
    (tmp_path / "alerts").mkdir()
    (tmp_path / "alerts/test.json").write_text(json.dumps({"page": "watching"}))
    (tmp_path / "log.jsonl").write_text(json.dumps(alert) + "\n")

    def verdict():
        return audit.judge(r, pts, audit.candidates(audit.decisions(tmp_path), {}),
                           {"test": "faded"}, datetime(2026, 12, 18))[0]

    assert verdict() == "LOST"
    (tmp_path / "shortlist.jsonl").write_text(json.dumps(e) + "\n")
    assert verdict() == "REVIEW"
    (tmp_path / "log.jsonl").write_text(json.dumps(dict(alert, page="report")) + "\n")
    assert verdict() == "OK"


def test_lead_is_against_first_matched_post_not_a_later_duplicate(tmp_path, monkeypatch):
    e = entry()
    posts = [dict(id=rid, posted_utc="2026-12-17T" + posted + "Z", kind="Potential Comet",
                  telescope="CCOR2", reporter=rid) for rid, posted in
             [("earliest", "14:19:25"), ("duplicate", "14:52:14"), ("unrelated", "09:30:00")]]
    points = [(datetime(2026, 12, 17, 10, 30), 813, 1500), (datetime(2026, 12, 17, 12, 30), 812, 1463)]
    monkeypatch.setattr(score, "report_points", lambda reports, day: [(r, points, None) for r in reports[:2]])
    monkeypatch.setattr(live, "matched_report", lambda *a, **kw: dict(posts[2], how="time"))
    alert = dict(e, kind="alert", review=False, page="report", alert="alerts/other.json",
                 decided_utc="2026-12-17T12:04:00")
    (tmp_path / "log.jsonl").write_text(json.dumps(alert) + "\n")
    (tmp_path / "shortlist.jsonl").write_text(json.dumps(e) + "\n")
    (tmp_path / "pages.jsonl").write_text(json.dumps(
        {"file": "alerts/other.json", "accepted_utc": "2026-12-17T14:22:00"}) + "\n")
    window = (datetime(2026, 12, 17), datetime(2026, 12, 18))
    row, totals = score.leads(tmp_path, *window, posts)
    assert "earliest" in row and "review ready 11:18 (+181 min)" in row
    assert "review ready 11:18 (+181 min), no ntfy receipt" in row
    assert "report ready 12:04 (+135 min), ntfy accepted 14:22 (-3 min)" in row
    assert "reviews 1 (1.00/day), unmatched reviews 0" in totals and "decisions before first post 1/1" in totals
    assert "0 from review alone" in totals
    assert "ntfy receipts before first post 0/1" in totals
    (tmp_path / "pages.jsonl").write_text("")
    _, totals = score.leads(tmp_path, *window, posts)
    assert "no ntfy receipts for matched objects" in totals
    monkeypatch.setattr(live, "matched_report", lambda *a, **kw: dict(posts[2], how="orbit"))
    row, totals = score.leads(tmp_path, *window, posts)
    assert "09:30:00" in row and "decisions before first post 0/1" in totals


def test_review_only_credit_and_receipt_with_a_late_upgrade(tmp_path, monkeypatch):
    e = entry()
    post = dict(id="p", kind="Potential Comet", posted_utc="2026-12-17T11:30:00Z",
                telescope="CCOR2", reporter="Observer")
    monkeypatch.setattr(score, "matching_posts", lambda *a: [post])
    report = dict(e, review=False, kind="report", alert="alerts/r.json", decided_utc="2026-12-17T12:00:00")
    (tmp_path / "log.jsonl").write_text(json.dumps(report) + "\n")
    (tmp_path / "shortlist.jsonl").write_text(json.dumps(e) + "\n")
    receipt = {"file": "shortlist/" + e["name"] + ".json", "accepted_utc": "2026-12-17T11:19:00Z"}
    (tmp_path / "pages.jsonl").write_text(json.dumps(receipt) + "\n")
    row, totals = score.leads(tmp_path, datetime(2026, 12, 17), datetime(2026, 12, 18), [post])
    assert "review ready 11:18 (+12 min), ntfy accepted 11:19 (+11 min)" in row
    assert "report ready 12:00 (-30 min), no ntfy receipt" in row
    assert "decisions before first post 1/1 (1 from review alone)" in totals


def test_unmatched_review_rate_and_utc_boundaries(tmp_path):
    e = entry()
    (tmp_path / "shortlist.jsonl").write_text(json.dumps(e) + "\n")
    since = score.utc("2026-12-17T05:18:00-06:00")
    until = score.utc("2026-12-17T23:18:00Z")
    row, totals = score.leads(tmp_path, since, until, [])
    assert "unmatched" in row and "unmatched reviews 1" in totals and "/day" not in totals
    empty, = score.leads(tmp_path, datetime(2026, 12, 17), since, [])
    assert "reviews 0" in empty


def test_audit_timing_separates_first_candidate_review_and_acceptance():
    e = entry()
    alert = dict(e, kind="alert", page="watching", review=False, decided_utc="2026-12-17T10:58:00")
    review = dict(e, accepted_utc="2026-12-17T11:20:00")
    pts = [(datetime(2026, 12, 17, 10, 30), 813, 1500)]
    line = audit.timing([("alert", alert), ("shortlist", review)], {"posted_utc": "2026-12-17T14:19:25Z"}, pts)
    assert "decided 10:58" in line
    assert "review ready 11:18 (+181 min), ntfy accepted 11:20 (+179 min)" in line


def test_late_post_is_separate_from_current_observations(tmp_path):
    post = dict(id="old", posted_utc="2026-12-08T03:43:02Z", date="2026-12-01", kind="Potential Comet",
                group="Kreutz", telescope=score.INSTRUMENT.telescope, reporter="old",
                points=[["1400", 950, 1573], ["2000", 912, 1429]])
    row, totals = score.leads(tmp_path, datetime(2026, 12, 7), datetime(2026, 12, 9), [post])
    assert "late post, last exposure 2026-12-01 20:00" in row
    assert "unmatched Kreutz reports 1 including 1 late" in totals


def test_silent_late_detection_and_duplicate_reports(tmp_path, monkeypatch):
    e = entry()
    posts = [dict(id=rid, posted_utc="2026-12-17T" + time + "Z", kind="Potential Comet",
                  group="Kreutz", telescope=score.INSTRUMENT.telescope, reporter=rid,
                  points=[["0700", 840, 1548], ["0715", 841, 1542]])
             for rid, time in [("first", "08:00:00"), ("duplicate", "08:30:00"), ("distinct", "09:00:00")]]
    a, b = datetime(2026, 12, 17, 7), datetime(2026, 12, 17, 7, 15)
    points = [[(a, 840, 1548), (b, 841, 1542)], [(a, 839, 1547), (b, 841, 1542)],
              [(a, 839, 1547), (b, 834, 1542)]]
    monkeypatch.setattr(score, "report_points", lambda reps, day: list(zip(posts, points, [None] * 3)))
    rec = dict(e, kind="reported", review=False, alert="alerts/later.json", known=dict(posts[1], how="position"))
    (tmp_path / "log.jsonl").write_text(json.dumps(rec) + "\n")
    row, missed, totals = score.leads(tmp_path, datetime(2026, 12, 17), datetime(2026, 12, 18), posts)
    assert "first detection 11:18 (-198 min), no review" in row
    assert "distinct" in missed and "no matching alert" in missed
    assert "decisions before first post 0/1" in totals and "unmatched Kreutz reports 1" in totals
