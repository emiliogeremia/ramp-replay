"""The smaller parts: blurring, weather, video input, the site file, time, and the pilot score."""
import shutil
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from ramp_replay import weather
from ramp_replay.core.config import ConfigError, load_site
from ramp_replay.core.timebase import Timebase, TimebaseError, label, require_clock, span
from ramp_replay.ingest.sources import FileSource, LiveSource, SourceError
from ramp_replay.reports import pilot
from ramp_replay.store import StoreError
from ramp_replay.vision.detect import PERSON, VEHICLE, merge_duplicates
from ramp_replay.vision.privacy import redact, regions

ROOT = Path(__file__).resolve().parent.parent


# ---- blurring
def noisy():
    return np.random.default_rng(0).integers(0, 255, (400, 600, 3), np.uint8)


def detail(a):
    return float(cv2.Laplacian(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def test_heads_are_blurred_and_the_original_is_left_alone():
    frame, rows = noisy(), np.array([[100, 100, 160, 300, .12, PERSON]])      # a weak detection still counts
    out = redact(frame, regions(rows))
    assert detail(out[100:140, 100:160]) < .02 * detail(frame[100:140, 100:160])
    assert np.array_equal(out[160:, :], frame[160:, :]) and np.array_equal(frame, noisy())


def test_plates_are_blurred_only_when_near_enough_to_read():
    frame, near, far = noisy(), np.array([[100, 100, 400, 300, .9, VEHICLE]]), np.array([[100, 100, 160, 140, .9, VEHICLE]])
    assert detail(redact(frame, regions(near))[215:275, 120:380]) < .05 * detail(frame[215:275, 120:380])
    assert np.array_equal(redact(frame, regions(far)), frame)


def test_a_person_half_out_of_the_picture_does_not_crash_the_blur():
    redact(noisy(), regions(np.array([[-50, -30, 10, 80, .9, PERSON], [590, 390, 700, 600, .9, PERSON]])))


def test_one_thing_seen_as_two_kinds_becomes_one_box():
    rows = merge_duplicates(np.array([[100, 100, 200, 200, .9, VEHICLE], [102, 101, 199, 201, .4, 0], [300, 100, 330, 200, .8, PERSON]], float))
    assert len(rows) == 2 and {int(r[5]) for r in rows} == {VEHICLE, PERSON}


# ---- weather
NEAR = datetime(2026, 12, 15, tzinfo=timezone.utc)


@pytest.mark.parametrize("text,want", [
    ("METAR XXXX 151453Z 09012G25KT 3SM -RA BKN008 21/19 A2992 RMK AO2", {"rain", "strong wind", "low visibility"}),
    ("XXXX 151453Z 00000KT 10SM SCT040 25/19 A3001", set()),
    ("SPECI XXXX 151453Z VRB03KT 1 1/2SM BR OVC004 18/18 A3000", {"low visibility"}),
    ("XXXX 151453Z 20010KT 10SM VCTS FEW030CB 30/24 A2990", {"thunderstorm"}),
    ("XXXX 151453Z 20010KT M1/4SM FG VV001 M02/M03 Q1013", {"low visibility"}),
    ("XXXX 151453Z 20015MPS 9999 TSRA 10/09 Q1001", {"rain", "strong wind", "thunderstorm"}),
])
def test_metar_conditions(text, want):
    assert weather.parse(text, NEAR).conditions() == want


def test_metar_fields_and_remarks():
    m = weather.parse("METAR XXXX 311453Z 09012G25KT 1 1/2SM RA OVC012 M01/M05 A2992 RMK TSRA E", datetime(2027, 1, 1, tzinfo=timezone.utc))
    assert (m.wind_dir, m.wind_kt, m.gust_kt, m.visibility_sm, m.ceiling_ft, m.temp_c, m.altimeter) == (90, 12, 25, 1.5, 1200, -1, 29.92)
    assert not m.thunder                                       # remarks are not the weather
    assert datetime.fromtimestamp(m.time, timezone.utc).date().isoformat() == "2026-12-31"


def test_rain_holds_until_the_next_report():
    rows = [weather.parse(f"XXXX 15{h:02d}53Z 09005KT 10SM {w} 21/19 A2992", NEAR) for h, w in ((13, "-RA"), (14, "RA"), (15, "SCT040"))]
    (name, a, b, _), = weather.spans(rows)
    assert name == "rain" and b - a == 7200


def test_not_a_metar():
    with pytest.raises(ValueError, match="not a METAR"):
        weather.parse("hello", NEAR)


# ---- video in
def test_a_folder_of_pictures_reads_like_a_video(tmp_path):
    for i in range(6):
        cv2.imwrite(str(tmp_path / f"{i:03d}.png"), np.full((20, 30, 3), i * 10, np.uint8))
    got = list(FileSource(tmp_path, fps=2, start=1).frames())
    assert [(i, t) for i, t, _ in got] == [(2, 1.0), (3, 1.5), (4, 2.0), (5, 2.5)] and got[0][2][0, 0, 0] == 20


def test_missing_and_broken_video(tmp_path):
    with pytest.raises(SourceError, match="no video"):
        FileSource(tmp_path / "x.mp4")
    (tmp_path / "x.mp4").write_text("no")
    with pytest.raises(SourceError, match="cannot read"):
        FileSource(tmp_path / "x.mp4")


def test_a_camera_address_with_a_password_is_never_repeated(monkeypatch):
    class Dead:
        def __init__(self, *_): pass
        def read(self): return False, None
        def release(self): pass
    monkeypatch.setattr(cv2, "VideoCapture", Dead)
    with pytest.raises(SourceError) as e:
        LiveSource("rtsp://user:hunter2@10.0.0.9/1")
    assert "hunter2" not in str(e.value)


def test_live_camera_hands_over_new_pictures_and_says_when_it_is_gone(monkeypatch):
    class Camera:
        left = 12
        def __init__(self, *_): pass
        def release(self): pass
        def read(self):
            import time
            time.sleep(.01)
            Camera.left -= 1
            return (True, np.zeros((4, 4, 3), np.uint8)) if Camera.left > 0 else (False, None)
    monkeypatch.setattr(cv2, "VideoCapture", Camera)
    source, got = LiveSource("0", fps=100, patience=.05), 0
    with pytest.raises(SourceError, match="no picture"):
        for _ in source.frames():
            got += 1
    assert got >= 2


# ---- the site file
@pytest.fixture
def site_file(tmp_path):
    shutil.copytree(ROOT / "config", tmp_path / "config")
    return tmp_path / "config/site.yaml"


def broken(path, change):
    raw = yaml.safe_load(path.read_text())
    change(raw, raw["cameras"]["sample-ramp"])
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError) as e:
        load_site(path)
    return str(e.value)


@pytest.mark.parametrize("change,says", [
    (lambda r, c: r.update(zone="Mars/Base"), "time zone"),
    (lambda r, c: r.update(retention_days=0), "at least 1 day"),
    (lambda r, c: r.update(cameras={}), "at least one camera"),
    (lambda r, c: c.pop("source"), "needs a source"),
    (lambda r, c: c.update(calibration="config/none.json"), "./ramp calibrate sample-ramp"),
    (lambda r, c: c["zones"][0].update(kind="lake"), "kind must be"),
    (lambda r, c: c["zones"][0].update(polygon=[[0, 0]]), "three"),
    (lambda r, c: c["zones"].append(c["zones"][0]), "same name"),
    (lambda r, c: c.update(rules=dict(ghosts={})), "unknown rule"),
    (lambda r, c: c.update(rules=dict(prop=dict(colour=1))), "no option"),
    (lambda r, c: c.update(targets=[dict(name="x", start="stopped", end="lunch", target=5)]), "milestone"),
    (lambda r, c: c.update(provenance="true"), "provenance"),
])
def test_a_mistake_in_the_site_file_gets_a_sentence(site_file, change, says):
    assert says in broken(site_file, change)


def test_both_shipped_site_files_load():
    assert load_site(ROOT / "config/site.yaml")["cameras"]["sample-ramp"]["calibration"]
    if (ROOT.parent / "ramp-replay/input/camera-a-open-stand.mp4").exists():
        assert len(load_site(ROOT / "config/real-clips.yaml")["cameras"]) == 2


# ---- real time and video time
def test_video_seconds_never_look_like_a_clock():
    assert ":" in label(1797271200, "clock", "America/New_York") and label(75, "video").count(":") < 2 and "video" in label(75, "video")
    assert span(90, "video") != span(90, "clock")
    with pytest.raises(TimebaseError):
        require_clock("video")
    with pytest.raises(TimebaseError):
        Timebase.from_config(dict(kind="clock"))


# ---- the pilot score
def sheet(tmp_path, rows):
    p = tmp_path / "sheet.csv"
    p.write_text("date,start,end,kind,where,note\n" + "\n".join(rows) + "\n")
    return p


def test_score_against_an_observers_sheet(filled, tmp_path):
    from zoneinfo import ZoneInfo
    site, store, _ = filled
    zone = site["zone"]
    flags = store.rows("SELECT i.* FROM incidents i WHERE i.session=1 AND kind!='camera' ORDER BY start")
    store.db.execute("DELETE FROM verdicts")
    at = lambda t, f: datetime.fromtimestamp(t, ZoneInfo(zone)).strftime(f)
    line = lambda t, kind: f"{at(t, '%Y-%m-%d')},{at(t, '%H:%M:%S')},{at(t + 5, '%H:%M:%S')},{kind},,"
    s = store.row("SELECT * FROM sessions WHERE id=1")
    rows = [line(flags[0]["start"] + 3, flags[0]["kind"]), line(s["started"] + 1, "fod"), line(s["ended"] + 9000, "prop")]
    got = pilot.score(store, sheet(tmp_path, rows), zone)
    every = got["kinds"]["all"]
    assert every["found"] == 1 and every["missed"] == 1 and every["recall"] == .5 and len(got["unrecorded"]) == 1
    assert every["false"] == len([f for f in store.rows("SELECT id FROM incidents WHERE kind!='camera' AND session IN (%s)" % ",".join(map(str, got["sessions"])))]) - 1
    assert got["provenance"] == ["simulated"] and len(got["sheet_sha256"]) == 64
    store.verdict(next(f["id"] for f in flags[1:]), "me", "real")          # judged on its picture, the observer missed it
    after = pilot.score(store, sheet(tmp_path, rows), zone)["kinds"]["all"]
    assert after["observer_missed"] == 1 and after["false"] == every["false"] - 1


@pytest.mark.parametrize("row,says", [("2026-12-15,14:05,14:06,lunch,,", "line 2: kind"), ("15/12/2026,14:05,14:06,prop,,", "line 2: write the date"), ("2026-12-15,14:06,14:05,prop,,", "ends before")])
def test_mistakes_in_the_sheet_name_the_line(tmp_path, row, says):
    with pytest.raises(StoreError, match=says):
        pilot.read_sheet(sheet(tmp_path, [row]), "America/New_York")


def test_score_milestones_against_an_observers_sheet(filled, tmp_path):
    from zoneinfo import ZoneInfo
    site, store, _ = filled
    m = store.row("SELECT m.name, m.t, t.stand, t.session FROM milestones m JOIN turns t ON t.id=m.turn WHERE m.source!='manual' AND m.name='stopped' ORDER BY m.t")
    line = lambda t, stand: f"{datetime.fromtimestamp(t, ZoneInfo(site['zone'])):%Y-%m-%d,%H:%M:%S},,{m['name']},{stand},"
    got = pilot.score(store, sheet(tmp_path, [line(m["t"] + 7, m["stand"]), line(m["t"] + 7, "Stand nowhere")]), site["zone"])["milestones"][m["name"]]
    assert got["observed"] == 2 and got["captured"] == 1 and 6 <= got["median_s"] <= 8


def test_tape_test_leaves_out_spots_used_for_the_fit():
    from ramp_replay.calibration.homography import Calibration
    cal = Calibration.load(ROOT / "config/calibration/sample-ramp.json")
    ground = [(-10, 14), (10, 14), (0, 30), (12, 38), (-14, 50)]
    rows = [[*p, *g] for p, g in zip(cal.to_image(ground), ground)]
    rows[1][0] += 40                                                   # one badly clicked spot
    got = pilot.tape_errors(cal, rows + [[*cal.image[0], *cal.ground[0]]])
    assert got["reused"] == [6] and got["spots"] == 5 and got["pairs"] == 10
    assert max(b["p90"] for b in got["bands"].values()) > .2 and min(b["median"] for b in got["bands"].values()) < .3


def test_a_report_says_what_it_may_be_missing(tmp_path):
    import json
    from ramp_replay.reports.shift import _gaps
    from ramp_replay.store import Store
    store = Store(tmp_path / "r.db")
    for media in ("session-1", None):
        store.insert("sessions", camera="c", title="C", started=0, ended=60, created=0, timebase="clock", zone="UTC", provenance="simulated", detector="d", calibrated=1, config="{}", media=media)
    cells = [dict(covered=False, found={"grey metal": .1}), dict(covered=False, found={"grey metal": None}), dict(covered=True, found={})]
    store.insert("blind_maps", session=1, t=30, result=json.dumps(dict(cells=cells, sizes=[.05, .1, .2], looks=["grey metal"], step=3)))
    seen, unseen = " ".join(_gaps(store, [1], 0)), " ".join(_gaps(store, [2], 30))
    assert "10 cm wide would be noticed on 50%" in seen and "1 of 3 squares" in seen and "passed its own checks" in seen
    assert "no blind-spot map" in unseen and "could not be trusted for 30 s" in unseen
