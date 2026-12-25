"""kreutz.verdict: a person takes a false comet off the archive, or puts it back."""
import json

import pytest

from kreutz import comets, verdict


def rec(kind, **extra):
    return {"kind": kind, "decided_utc": "2026-12-25T00:34:25", "first": "2026-12-24T22:30:25",
            "last": "2026-12-24T23:30:25", "x": 236.0, "y": 167.0, "vx": 2.0, "vy": -2.0,
            "alert": "/data/live/alerts/20261224T2330_236_167.json", **extra}


def test_a_persons_verdict_has_the_last_word():
    confirmed = [rec("alert"), rec("confirmed"), rec("ended")]
    assert comets.is_comet(confirmed)
    off = confirmed + [rec("rejected", by="person", note="a star")]
    assert not comets.is_comet(off)
    assert comets.is_comet(off + [rec("restored", by="person")])
    # a report matched by position puts an alert on whatever the follow-up
    # did; a person's not-comet still takes it off, and restore puts it back
    matched = [rec("alert", known={"id": "report_x_20261224233000", "how": "position"}), rec("faded")]
    assert comets.is_comet(matched)
    assert not comets.is_comet(matched + [rec("rejected", by="person", note="the report was a star too")])
    assert comets.is_comet(matched + [rec("rejected", by="person", note="x"), rec("restored", by="person")])
    # the watcher's own rejection after a confirmation still counts as before
    assert not comets.is_comet(confirmed + [rec("rejected")])
    # restore hands it back to the watcher's records, and those never had a comet
    assert not comets.is_comet([rec("alert"), rec("faded"), rec("restored", by="person")])


@pytest.fixture
def live(tmp_path, monkeypatch):
    monkeypatch.setattr(verdict, "LIVE", tmp_path)
    monkeypatch.setattr(comets, "write", lambda now=None: 7)
    (tmp_path / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in
                                                [rec("alert"), rec("confirmed"), rec("ended")]))
    return tmp_path


def test_not_comet_appends_the_persons_record_and_restore_undoes_it(live, capsys):
    verdict.main(["20261224T2330_236_167", "not-comet", "a star coming out from behind the field stop"])
    log = [json.loads(line) for line in open(live / "log.jsonl")]
    assert len(log) == 4
    last = log[-1]
    assert last["kind"] == "rejected" and last["by"] == "person"
    assert last["note"] == "a star coming out from behind the field stop"
    assert last["alert"] == "/data/live/alerts/20261224T2330_236_167.json" and last["x"] == 236.0
    assert "a comet -> not a comet" in capsys.readouterr().out
    verdict.main(["20261224T2330_236_167", "restore"])
    log = [json.loads(line) for line in open(live / "log.jsonl")]
    assert log[-1]["kind"] == "restored" and "note" not in log[-1]
    assert "not a comet -> a comet" in capsys.readouterr().out


def test_not_comet_needs_a_reason_and_a_known_alert(live):
    with pytest.raises(SystemExit):
        verdict.main(["20261224T2330_236_167", "not-comet"])
    with pytest.raises(SystemExit, match="no alert 20261225T0000_1_2"):
        verdict.main(["20261225T0000_1_2", "not-comet", "why"])
    assert len((live / "log.jsonl").read_text().splitlines()) == 3  # nothing written


def test_the_archive_lists_what_a_person_ruled_out_for_the_page(tmp_path, monkeypatch):
    from datetime import datetime
    from kreutz import live
    star = [rec("alert"), rec("confirmed"), rec("rejected", by="person", note="a star")]
    comet = [dict(r, alert="/data/live/alerts/20261208T0100_900_900.json") for r in (rec("alert"), rec("confirmed"))]
    back = [dict(r, alert="/data/live/alerts/20261209T0100_800_800.json")
            for r in (rec("alert"), rec("confirmed"), rec("rejected", by="person", note="x"), rec("restored", by="person"))]
    (tmp_path / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in star + comet + back))
    monkeypatch.setattr(comets, "LIVE", tmp_path)
    monkeypatch.setattr(comets, "cached_reports", lambda: {})
    monkeypatch.setattr(comets, "record", lambda name, hist, *a: {"name": name, "first": hist[0]["first"]})
    monkeypatch.setattr(live, "alert_files", lambda name: {})
    monkeypatch.setattr(live, "pictures", lambda name: None)
    monkeypatch.setattr(live, "first_finds", lambda log: {})
    d = comets.build(datetime(2026, 12, 25, 20, 0))
    assert sorted(c["name"] for c in d["comets"]) == ["20261208T0100_900_900", "20261209T0100_800_800"]
    # the page takes a recent confirmation from status.json unless it's listed here
    assert d["not_comets"] == ["20261224T2330_236_167"]
