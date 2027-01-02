import sqlite3
import time

import pytest
from conftest import track

from ramp_replay.store import Store, StoreError
from ramp_replay.store.schema import MIGRATIONS


def session(store, **more):
    return store.insert("sessions", **{"camera": "a", "title": "A", "started": 100.0, "ended": 200.0, "created": time.time(), "timebase": "clock", "provenance": "recorded", "detector": "x", "calibrated": 1, "config": '{"zones": []}', **more})


def incident(store, s, **more):
    return store.insert("incidents", **{"session": s, "kind": "zone", "title": "Person 1 in a zone", "severity": "warning", "start": 110.0, "key_time": 110.0, "measured": 1, "tracks": "[]", "boxes": "[]", **more})


def test_everything_survives_a_restart(tmp_path):
    a = Store(tmp_path / "x.db")
    i = incident(a, session(a))
    a.act(i, "sam", "assign", "Lee")
    a.verdict(i, "sam", "false", "a shadow")
    a.close()
    b = Store(tmp_path / "x.db")
    one = b.incident(i)
    assert (one["status"], one["assignee"], one["verdict"]) == ("assigned", "Lee", "false") and len(one["log"]) == 2


def test_an_old_database_is_brought_up_to_date_without_losing_rows(tmp_path):
    c = sqlite3.connect(tmp_path / "old.db")
    c.executescript(MIGRATIONS[0] + "PRAGMA user_version=1; INSERT INTO settings VALUES ('k', '5');")
    c.close()
    s = Store(tmp_path / "old.db")
    assert s.setting("k") == 5 and s.value("PRAGMA user_version") == len(MIGRATIONS) and s.rows("SELECT * FROM checks") == []


def test_a_newer_database_is_refused(tmp_path):
    c = sqlite3.connect(tmp_path / "new.db")
    c.execute("PRAGMA user_version=99")
    c.close()
    with pytest.raises(StoreError, match="newer"):
        Store(tmp_path / "new.db")


def test_audit_log_shows_edits_and_removals(store):
    for k in range(5):
        store.audit("sam", "thing", k)
    assert store.verify_audit()[:2] == (True, 5)
    store.db.execute("UPDATE audit SET who='lee' WHERE id=3")
    assert not store.verify_audit()[0]
    store.db.execute("UPDATE audit SET who='sam' WHERE id=3")
    store.db.execute("DELETE FROM audit WHERE id=2")
    assert not store.verify_audit()[0]


def test_bad_actions_are_refused(store):
    i = incident(store, session(store))
    for args in ((i, "sam", "explode"), (i, "sam", "assign", " "), (i, "sam", "note", ""), (999, "sam", "resolve")):
        with pytest.raises(StoreError):
            store.act(*args)
    with pytest.raises(StoreError):
        store.verdict(i, "sam", "maybe")
    assert store.verify_audit()[1] == 0


def test_a_failed_change_leaves_nothing_behind(store):
    with pytest.raises(RuntimeError):
        with store.write():
            store.insert("settings", key="a", value="1")
            raise RuntimeError
    assert store.setting("a") is None


def test_purge_deletes_old_recordings_and_their_pictures_only(store, tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    for n in ("old.jpg", "new.jpg"):
        (media / n).write_text("x")
    outside = tmp_path / "keep.txt"
    outside.write_text("x")
    old, new = session(store, created=time.time() - 40 * 86400), session(store)
    incident(store, old, shot="old.jpg", crop="../keep.txt")
    incident(store, new, shot="new.jpg")
    assert store.purge(30, media, dry_run=True) == [old] and (media / "old.jpg").exists()
    assert store.purge(30, media) == [old]
    assert not (media / "old.jpg").exists() and (media / "new.jpg").exists() and outside.exists()
    assert store.value("SELECT COUNT(*) FROM incidents") == 1


def test_a_guess_about_a_moving_thing_is_not_saved_as_a_sighting(tmp_path):
    """After the camera loses someone, the tracker guesses on for a moment. The replay must not show that guess."""
    from ramp_replay.core.timebase import Timebase
    from ramp_replay.store.recorder import Recorder

    store = Store(tmp_path / "r.db")
    rec = Recorder(store, "c", "C", Timebase("clock", 1000.0, "UTC"), "simulated", "d", True, {})
    for i in range(20):
        t = i * .2
        rec.step([track(1, "person", t, 20, speed=1.0, seen=min(t, 2.0)), track(2, "aircraft", 9, 20, seen=min(t, 2.0))], t, {})
    rec.flush()
    last = {r["number"]: r["t"] - 1000 for r in store.rows("SELECT k.number, MAX(p.t) t FROM points p JOIN tracks k ON k.id=p.track GROUP BY k.number")}
    assert last[1] <= 2.5 and last[2] > 2.5
