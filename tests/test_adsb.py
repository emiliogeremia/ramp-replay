import json
from types import SimpleNamespace

import numpy as np
import pytest

from ramp_replay.adsb.feeds import FeedError, LiveFeed, Report, SbsReader, from_json, read_recording
from ramp_replay.adsb.fusion import Anchor, Fusion, label_of

ANCHOR = Anchor(28.0, -80.6, 90.0)


def report(t, x, y, hex="A12345", flight="N123AB", **more):
    """A position given in pavement metres, turned into the latitude and longitude a receiver would give."""
    east, north = y, -x                            # with the y axis pointing east
    lat = ANCHOR.lat + np.degrees(north / 6356752.0)
    lon = ANCHOR.lon + np.degrees(east / (6378137.0 * np.cos(np.radians(ANCHOR.lat))))
    return Report(t, hex, lat, lon, flight, type="C172", **{"ground": True, "speed": 3.0, "nac_p": 10, **more})


def plane(id, x, y, moving=True, sigma=1.0):
    return SimpleNamespace(id=id, pos=np.array([x, y], float), sigma=sigma, moving=moving)


def drive(f, seconds, tracks, heard, start=0):
    for t in range(start, start + seconds):
        f.hear(t, heard(t))
        names = f.update(tracks(t), float(t))
    return names


def test_anchor_turns_positions_into_pavement_metres():
    r = report(0, 12, 34)
    assert ANCHOR.to_ground(r.lat, r.lon) == pytest.approx([12, 34], abs=.01)


def test_match_builds_up_and_names_the_aircraft():
    f = Fusion(ANCHOR)
    path = lambda t: (2 * t, 30)
    f.hear(0, [report(0, *path(0))])
    assert f.update([plane(1, *path(0))], 0.0) == {}            # one look is not enough
    names = drive(f, 20, lambda t: [plane(1, *path(t))], lambda t: [report(t, *path(t))], 1)
    assert names[1].label() == "N123AB" and names[1].confidence > .9
    assert label_of(1, names, 20)[0] == "N123AB · C172"


def test_aircraft_without_adsb_stays_unnamed():
    f = Fusion(ANCHOR)
    names = drive(f, 30, lambda t: [plane(1, 2 * t, 30), plane(2, 5, 10)], lambda t: [report(t, 2 * t, 30)])
    assert set(names) == {1} and label_of(2, names, 30) == ("no ADS-B match", None)


def test_heard_but_not_seen_is_listed_and_never_attached():
    f = Fusion(ANCHOR)
    assert drive(f, 20, lambda t: [plane(1, 2 * t, 30)], lambda t: [report(t, -60, 90)]) == {}
    assert [h.hex for h in f.unseen()] == ["A12345"]


def test_two_aircraft_side_by_side_are_not_guessed():
    f = Fusion(ANCHOR)
    assert drive(f, 25, lambda t: [plane(1, 2 * t, 30), plane(2, 2 * t, 32.5)], lambda t: [report(t, 2 * t, 31.2, nac_p=8)]) == {}


def test_one_address_in_two_places_is_split_and_marked():
    f = Fusion(ANCHOR)
    both = lambda t: [report(t, 2 * t, 30, flight="AAA1"), report(t, 2000 + t, 900, flight="BBB2")]
    names = drive(f, 20, lambda t: [plane(1, 2 * t, 30)], both)
    assert len(f.heard) == 2 and all(h.duplicate for h in f.heard.values())
    assert names[1].flight == "AAA1" and names[1].confidence <= .5 and "shared address" in label_of(1, names, 20)[0]
    assert any(kind == "duplicate" for _, kind, *_ in f.log)


def test_old_positions_are_ignored_and_a_silent_aircraft_says_how_long():
    f = Fusion(ANCHOR)
    f.hear(100, [report(70, 0, 30)])
    assert f.heard == {}
    f = Fusion(ANCHOR)
    drive(f, 20, lambda t: [plane(1, 2 * t, 30)], lambda t: [report(t, 2 * t, 30)])
    names = drive(f, 45, lambda t: [plane(1, 38, 30, False)], lambda t: [], 20)
    assert "last heard 45 s ago" in label_of(1, names, 64)[0]


def test_a_name_is_dropped_when_the_aircraft_turns_out_to_be_elsewhere():
    f = Fusion(ANCHOR)
    drive(f, 15, lambda t: [plane(1, 2 * t, 30)], lambda t: [report(t, 2 * t, 30)])
    names = drive(f, 20, lambda t: [plane(1, 28, 30)], lambda t: [report(t, 2 * t, 30)], 15)
    assert 1 not in names and any(kind == "dropped" for _, kind, *_ in f.log)


def test_receiver_clock_offset_is_taken_off():
    f = Fusion(ANCHOR, offset=5.0)
    names = drive(f, 20, lambda t: [plane(1, 6 * t, 30)], lambda t: [report(t + 5, 6 * t, 30, speed=6.0)] if f.offset else [])
    assert names == {} or names[1].label() == "N123AB"
    f.hear(30, [report(29, 0, 0)])
    assert max(h.history[-1][0] for h in f.heard.values()) == 24


def test_made_up_addresses_never_name_an_aircraft():
    _, rows = from_json(dict(now=10, aircraft=[dict(hex="~2b1234", lat=28, lon=-80.6, type="tisb_trackfile"), dict(hex="a1", flight="X ")]))
    assert len(rows) == 1 and rows[0].anonymous


def test_recordings_in_both_formats(tmp_path):
    a = tmp_path / "a.jsonl"
    a.write_text("\n".join(json.dumps(dict(now=100 + k, aircraft=[dict(hex="a12345", flight="N123AB  ", lat=28.0, lon=-80.6, alt_baro="ground", gs=10, seen_pos=.5)])) for k in range(3)))
    shots = read_recording(a)
    assert len(shots) == 3 and shots[0][1][0].t == 99.5 and shots[0][1][0].ground and shots[0][1][0].speed == pytest.approx(5.144, abs=.01)
    b = tmp_path / "b.sbs"
    head = "MSG,{},1,1,A12345,1,2026/12/15,14:00:0{}.000,2026/12/15,14:00:0{}.000,"
    b.write_text(head.format(1, 1, 1) + "N123AB,,,,,,,,,,,0\n" + head.format(3, 2, 2) + ",1200,,,28.0,-80.6,,,0,0,0,-1\n")
    (t, rows), = read_recording(b)
    assert rows[0].flight == "N123AB" and rows[0].altitude == 1200 and rows[0].ground
    assert SbsReader().line("garbage") is None


@pytest.mark.parametrize("text", ["<html>", '{"now": 1, "aircraft": [{"hex": "a", "lat": "x", "lon": 1}]}'])
def test_bad_recordings_are_refused(tmp_path, text):
    p = tmp_path / "x"
    p.write_text(text)
    with pytest.raises(FeedError):
        read_recording(p)


@pytest.mark.parametrize("url", ["https://8.8.8.8/data/aircraft.json", "ftp://192.168.1.2/x", "nonsense"])
def test_public_addresses_are_refused(url):
    with pytest.raises(FeedError):
        LiveFeed(url)


def test_a_receiver_on_the_local_network_is_allowed():
    assert LiveFeed("http://127.0.0.1:8080/data/aircraft.json").url


def test_an_aircraft_that_was_matched_and_left_is_not_listed_as_unseen(tmp_path):
    from ramp_replay.core.timebase import Timebase
    from ramp_replay.store import Store
    from ramp_replay.store.recorder import Recorder
    f, began = Fusion(ANCHOR), 1_797_361_200.0
    store = Store(tmp_path / "r.db")
    rec = Recorder(store, "c", "C", Timebase("clock", began, "UTC"), "simulated", "d", True, {})
    f.hear(began, [report(began, -60, 90)])
    rec.adsb_only(f.unseen(), 0.0)
    row = store.row("SELECT * FROM adsb_only")
    assert row["first"] == began and row["last"] == began              # clock time, not added twice
    drive(f, 20, lambda t: [plane(1, 2 * t, 30)], lambda t: [report(t, 2 * t, 30)])
    f.update([], 21)
    assert "A12345" not in [h.hex for h in f.unseen() if h.key in f.ever]
