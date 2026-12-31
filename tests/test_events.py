"""Rule tests on made-up tracks, including cases the sample clips do not contain."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from ramp_replay.detect import AIRCRAFT, PERSON, VEHICLE
from ramp_replay.events import debounce, find_proximity, find_tows, find_turnarounds, find_zone_alerts
from ramp_replay.geometry import ground_gap
from ramp_replay.track import Perspective, Track, _keep_parked, _really_moving, _split, clean_detections, speeds
from ramp_replay.zone_tool import to_yaml

CFG = yaml.safe_load((Path(__file__).parent.parent / "config" / "config.yaml").read_text())
FPS, TOTAL = 30, 600
P = Perspective([[700, 80], [900, 80.01]])
GEO, MOVE = CFG["geometry"], CFG["tracking"]["moving_speed"]
STAND = {"name": "Aircraft stand", "kind": "stand", "polygon": [[400, 700], [1200, 700], [1200, 1000], [400, 1000]], "rules": [
    {"who": "vehicle", "when": "stand_empty", "message": "{who} crossing the empty stand"},
    {"who": "person", "when": "aircraft_moving_on_stand", "message": "{who} on the stand while the aircraft moves"},
    {"who": "vehicle", "when": "after_departure", "still": True, "hold_s": 1.0, "message": "{who} left on the stand after departure"}]}


def make(cls, number, keys, w, h, start=0, end=TOTAL - 1):
    """A track from (frame, centre x, ground y) key points."""
    f = np.arange(start, end + 1)
    x = np.interp(f, [k[0] for k in keys], [k[1] for k in keys])
    y = np.interp(f, [k[0] for k in keys], [k[2] for k in keys])
    boxes = np.stack([x - w / 2, y - h, x + w / 2, y], 1).astype(float)
    return Track(cls, start, boxes, np.full(len(f), 0.9), speeds(boxes, P, FPS), number)


def aircraft(arrive=60, stop=120, leave=400, gone=460):
    return make(AIRCRAFT, 1, [(0, -900, 850), (arrive, -300, 850), (stop, 800, 850), (leave, 800, 850), (gone, 2200, 850)], 500, 250)


def turns(tracks, people=None):
    return find_turnarounds(tracks, people or [[] for _ in range(TOTAL)], [STAND], CFG["turnaround"], GEO, P, FPS, MOVE, TOTAL)


def near(tracks, t=None):
    tows = find_tows(tracks, t or [], CFG["turnaround"], GEO, P, FPS)
    return find_proximity(tracks, tows, CFG["proximity"], GEO, P, FPS, MOVE)


def zones(tracks, t):
    return find_zone_alerts(tracks, find_tows(tracks, t, CFG["turnaround"], GEO, P, FPS), [STAND], t, CFG["zones"], FPS, MOVE, TOTAL)


def test_debounce_logs_one_event_through_flicker():
    signal = [0] * 5 + [1] * 10 + [0] * 4 + [1] * 10 + [0] * 40
    assert debounce(signal, 3, 10) == [(5, 28)]


def test_debounce_ignores_a_blip():
    assert debounce([0, 1, 0, 0, 1, 1, 0, 0], 3, 3) == []


def test_full_turnaround_from_arrival_to_departure():
    a = aircraft()
    van = make(VEHICLE, 1, [(0, 1700, 880), (180, 1700, 880), (210, 1080, 880), (300, 1080, 880), (330, 1700, 880)], 120, 80)
    (t,) = turns([a, van])
    assert t.arrived is not None and t.departed is not None
    assert t.arrived < t.stopped <= 125 and 395 <= t.moved_off <= 405 < t.departed
    assert t.first_vehicle[1] is van and 185 < t.first_vehicle[0] < 212
    assert any(205 <= s <= 220 and 290 <= e <= 305 for s, e in t.idle)   # van parked, 210 to 300


def test_aircraft_already_parked_has_no_arrival():
    a = make(AIRCRAFT, 1, [(0, 800, 850)], 500, 250)
    (t,) = turns([a])
    assert t.arrived is None and t.departed is None


def test_aircraft_passing_through_is_not_a_turnaround():
    a = make(AIRCRAFT, 1, [(0, -300, 850), (90, 2200, 850)], 500, 250)
    assert turns([a]) == []


def test_first_person_needs_several_sightings():
    a = aircraft()
    people = [[] for _ in range(TOTAL)]
    beside = np.array([900, 780, 930, 860])
    people[150] = [beside]
    for f in range(200, 210):
        people[f] = [beside]
    (t,) = turns([a], people)
    assert t.first_person[0] == 200


def test_vehicle_driving_up_to_aircraft_is_one_alert():
    a = make(AIRCRAFT, 1, [(0, 800, 850)], 500, 250)
    van = make(VEHICLE, 1, [(0, 1900, 860), (100, 1900, 860), (160, 1000, 860)], 120, 80)
    (i,) = near([a, van])
    assert i.kind == "proximity" and i.closest == 0 and 120 < i.start < 165


def test_parked_vehicle_beside_aircraft_is_quiet():
    a = make(AIRCRAFT, 1, [(0, 800, 850)], 500, 250)
    assert near([a, make(VEHICLE, 1, [(0, 1000, 860)], 120, 80)]) == []


def test_distant_vehicle_is_quiet():
    a = make(AIRCRAFT, 1, [(0, 800, 850)], 500, 250)
    assert near([a, make(VEHICLE, 1, [(0, 1500, 860), (300, 1900, 860)], 120, 80)]) == []


def test_tug_towing_the_aircraft_is_not_an_alert():
    a = make(AIRCRAFT, 1, [(0, 800, 850), (300, 800, 850), (380, 2000, 850)], 500, 250)
    tug = make(VEHICLE, 1, [(0, 1050, 880), (300, 1050, 880), (380, 2250, 880)], 120, 80)
    t = turns([a, tug])
    assert near([a, tug], t) == []


def test_person_near_moving_aircraft_alerts_but_not_near_parked():
    walker = make(PERSON, 1, [(0, 760, 870)], 30, 80)
    assert [i.tracks[0] for i in near([aircraft(), walker])] == [walker, walker]   # arrival and departure
    assert near([make(AIRCRAFT, 1, [(0, 800, 850)], 500, 250), walker]) == []


def test_vehicle_crossing_empty_stand():
    a = aircraft(leave=200, gone=260)
    van = make(VEHICLE, 1, [(0, 1900, 900), (400, 1900, 900), (460, 100, 900)], 120, 80)
    found = [i.title for i in zones([a, van], turns([a, van]))]
    assert found == ["Vehicle 1 crossing the empty stand"]


def test_equipment_left_on_stand_after_departure():
    a = aircraft(leave=200, gone=260)
    cart = make(VEHICLE, 1, [(0, 1100, 960)], 120, 80)
    titles = [i.title for i in zones([a, cart], turns([a, cart]))]
    assert "Vehicle 1 left on the stand after departure" in titles


def test_vehicle_leaving_the_service_road_is_one_alert():
    road = {"name": "Service road", "kind": "road", "polygon": [[0, 800], [300, 800], [300, 1000], [0, 1000]], "rules": [
        {"who": "vehicle", "when": "always", "leaving": True, "message": "{who} left the service road"}]}
    leaves = make(VEHICLE, 1, [(0, 150, 850), (100, 150, 850), (130, 700, 900)], 120, 80)
    stays = make(VEHICLE, 2, [(0, 150, 850), (300, 150, 990)], 120, 80)
    never_on_it = make(VEHICLE, 3, [(0, 900, 850)], 120, 80)
    found = find_zone_alerts([leaves, stays, never_on_it], [], [road], [], CFG["zones"], FPS, MOVE, TOTAL)
    assert [i.title for i in found] == ["Vehicle 1 left the service road"]
    assert found[0].end - found[0].start <= 1.1 * FPS


def test_gap_counts_depth_more_than_width():
    base = [500, 700, 600, 800]
    side, _, _ = ground_gap(base, VEHICLE, [640, 700, 740, 800], VEHICLE, GEO, P)
    deep, _, _ = ground_gap(base, VEHICLE, [500, 770, 600, 870], VEHICLE, GEO, P)
    assert deep > side


def test_partial_aircraft_boxes_join_but_two_aircraft_do_not():
    halves = [[442, 535, 1063, 845, 0.4, 0], [668, 540, 1364, 860, 0.8, 0]]
    assert len(clean_detections([np.array(r, float) for r in halves], CFG["tracking"], [])) == 1
    passing = [[1402, 596, 1907, 742, 0.9, 0], [1340, 556, 1851, 674, 0.8, 0]]
    assert len(clean_detections([np.array(r, float) for r in passing], CFG["tracking"], [])) == 2


def test_track_is_cut_at_a_long_gap_not_filled():
    piece = {f: np.array([f * 20.0, 0, f * 20 + 30, 80, 0.9]) for f in [*range(10), *range(40, 50)]}
    assert len(_split(piece, 0.2, 0.5, 0.4, 2.0, FPS)) == 2


def test_parked_vehicle_keeps_its_track_when_another_drives_past():
    parked = np.array([890, 871, 1103, 1000, 0.5, 1.0])
    van = lambda f: np.array([890 + (f - 40) * 55, 830, 1110 + (f - 40) * 55, 1000, 0.9, 1.0])
    stolen = {f: (parked if f < 40 else van(f))[:5] for f in range(50)}
    frames = [np.array([parked] if f < 40 else [parked, van(f)]) for f in range(50)]
    pieces = _keep_parked([stolen], frames, CFG["tracking"], FPS)
    assert len(pieces) == 2
    home = max(pieces, key=len)
    assert np.allclose(home[49][:4], parked[:4])


def test_box_flicker_is_not_motion():
    boxes = np.tile([440.0, 535, 1380, 860], (90, 1))
    boxes[40:44] = [668, 540, 1364, 880]
    assert not _really_moving(boxes, AIRCRAFT, CFG["tracking"], P, FPS).any()


def test_zone_tool_output_is_valid_config():
    text = to_yaml([("Aircraft stand", "stand", [(1, 2), (3, 4), (5, 6)]), ("Walkway", "walkway", [(1, 2), (3, 4), (5, 6)])])
    zones_ = yaml.safe_load(text)["zones"]
    assert zones_[0]["polygon"] == [[1, 2], [3, 4], [5, 6]] and len(zones_[0]["rules"]) == 3
