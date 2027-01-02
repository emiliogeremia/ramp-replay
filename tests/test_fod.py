"""Possible FOD: what must be flagged, and every common look-alike that must not be."""
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import ground_px, track

from ramp_replay.vision.canary import blind_spot_map, summary
from ramp_replay.vision.fod import FodWatch

AREA = [(-10, 12), (10, 12), (10, 36), (-10, 36)]
GEAR = [("Gear spot", [(-9, 13), (-6, 13), (-6, 15), (-9, 15)])]
RED, GREY = (50, 50, 190), (95, 96, 98)


def watch(cal, pose):
    return FodWatch([ground_px(AREA)], cal, GEAR, pose=pose)


def play(w, pavement, seconds, tracks=lambda t: [], start=0, light=lambda t: 1.0):
    new, gone = [], []
    for t in range(start, start + seconds):
        a, b = w.update(pavement.frame(light(t)), tracks(t), float(t))
        new, gone = new + a, gone + b
    return new, gone


@pytest.fixture
def ready(cal, pose, pavement):
    w = watch(cal, pose)
    assert play(w, pavement, 8)[0] == []
    return w


def test_finds_a_dropped_object_and_says_where_and_how_big(ready, pavement):
    pavement.box(-2, 18, .3, RED)
    new, _ = play(ready, pavement, 12, start=8)
    assert len(new) == 1
    assert np.hypot(new[0].at[0] + 2, new[0].at[1] - 18) < .5
    assert .15 < new[0].size_m < .6
    assert new[0].owner is None and not new[0].expected


def test_waits_until_the_person_has_left_then_names_who_was_there(ready, pavement):
    pavement.box(-2, 18, .3, RED)
    away = lambda t: [track(7, "person", -1.4, 18) if t < 16 else track(7, "person", 8, 30)]
    assert play(ready, pavement, 8, away, 8)[0] == []
    new, _ = play(ready, pavement, 12, away, 16)
    assert [f.owner for f in new] == [7] and new[0].owner_class == "person"


def test_reports_when_it_is_picked_up(ready, pavement):
    pavement.box(-2, 18, .3, RED)
    assert len(play(ready, pavement, 12, start=8)[0]) == 1
    pavement.things.clear()
    _, gone = play(ready, pavement, 8, start=20)
    assert len(gone) == 1


def test_one_object_is_one_flag(ready, pavement):
    pavement.box(-2, 18, .3, RED)
    assert len(play(ready, pavement, 40, start=8)[0]) == 1


def test_gear_where_gear_belongs_is_expected(ready, pavement):
    pavement.box(-7.5, 14, .5, (20, 110, 240))
    new, _ = play(ready, pavement, 12, start=8)
    assert [f.expected for f in new] == ["Gear spot"]


# ---- look-alikes
def test_markings_cracks_tie_downs_and_drains_are_part_of_the_pavement(ready, pavement):
    assert play(ready, pavement, 40, start=8)[0] == []


@pytest.mark.parametrize("name,x,y,w,d,shade", [("wing shadow", 2, 22, 6, 1.2, .62), ("soft shadow", -3, 18, 3, 1.0, .75), ("lamp post shadow", 5, 16, 1.2, 5, .7)])
def test_a_shadow_is_not_an_object(ready, pavement, name, x, y, w, d, shade):
    pavement.patch(x, y, w, d, shade=shade)
    assert play(ready, pavement, 14, start=8)[0] == []


def test_a_puddle_is_not_an_object(ready, pavement):
    pavement.patch(4, 24, 2.4, 1.5, colour=(96, 92, 90))
    assert play(ready, pavement, 14, start=8)[0] == []


def test_a_cloud_over_the_ramp_is_not_an_object(ready, pavement):
    assert play(ready, pavement, 30, start=8, light=lambda t: 1 - .4 * min(max(t - 10, 0), 8) / 8)[0] == []


def test_a_light_coming_on_over_the_whole_ramp_starts_learning_again(ready, pavement):
    assert play(ready, pavement, 20, start=8, light=lambda t: .45 if t > 12 else 1.0)[0] == []


def test_a_standing_person_nobody_recognised_is_not_debris_and_gets_blurred(ready, pavement):
    from conftest import CAMERA
    c = CAMERA.project(np.array([(x, 18, z) for x in (-.25, .25) for z in (0, 1.75)]))[0]
    pavement.things.append((c[[0, 1, 3, 2]], (190, 120, 60), None))
    assert play(ready, pavement, 14, start=8)[0] == []
    assert len(ready.standing) == 1


def test_something_taken_away_is_not_something_left_behind(cal, pose, pavement):
    pavement.box(-2, 18, .4, RED)
    w = watch(cal, pose)
    play(w, pavement, 8)
    pavement.things.clear()
    assert play(w, pavement, 14, start=8)[0] == []


# ---- the blind-spot map
def test_blind_spot_map_agrees_with_what_is_really_found(ready, pavement, pose):
    m = blind_spot_map(ready, pose)
    assert m and not any(c["covered"] for c in m["cells"])
    near, far = (min(m["cells"], key=lambda c: abs(c["x"]) + abs(c["y"] - y)) for y in (13, 34))
    assert near["found"]["grey metal"] <= far["found"].get("grey metal", 9)
    shares = list(summary(m).values())
    assert shares == sorted(shares)                     # a bigger thing is never harder to see
    size = near["found"]["grey metal"]
    pavement.box(near["x"], near["y"], size * 1.15, GREY)
    assert len(play(ready, pavement, 12, start=8)[0]) == 1


def test_painted_test_objects_never_become_flags(ready, pavement, pose):
    blind_spot_map(ready, pose)
    assert ready.finds == [] and play(ready, pavement, 12, start=8)[0] == []


def test_covered_pavement_is_reported_as_covered(ready, pavement, pose):
    truck = track(1, "vehicle", 0, 20, box=np.array([300, 200, 620, 420]))
    play(ready, pavement, 4, lambda t: [truck], 8)
    assert sum(c["covered"] for c in blind_spot_map(ready, pose)["cells"]) > 5


def test_works_without_calibration_but_gives_no_size(pavement):
    w = FodWatch([ground_px(AREA)], None, person_height=lambda row: 60)
    play(w, pavement, 8)
    pavement.box(-2, 18, .4, RED)
    new, _ = play(w, pavement, 12, start=8)
    assert len(new) == 1 and new[0].size_m is None


def test_pavement_first_seen_under_a_cloud_is_not_an_object_when_the_sun_returns():
    rng = np.random.default_rng(3)
    ground = np.clip(rng.normal(170, 4, (540, 960, 1)) + np.zeros(3), 0, 255)
    watch = FodWatch([[(0, 0), (960, 0), (960, 540), (0, 540)]])
    truck = SimpleNamespace(id=1, cls="vehicle", box=np.array([320.0, 140.0, 640.0, 400.0]), pos=None)
    found, remembered = [], None
    for t in range(0, 60):
        light = .6 if 15 <= t < 35 else 1.0
        here = [truck] if t < 25 else []                      # it stood there from the start and leaves under the cloud
        picture = (ground * light).astype(np.uint8)
        found += watch.update(picture, here, float(t))[0]
        remembered = watch.ref[..., 0].copy() if t == 30 else remembered
    assert abs(remembered[240:320, 440:520].mean() - remembered[460:, :250].mean()) < 6        # in the same light as the rest
    assert not found


def test_an_empty_ramp_stays_quiet_for_ten_minutes(ready, pavement):
    assert play(ready, pavement, 600, start=8, light=lambda t: 1 - .2 * np.sin(t / 40) ** 2)[0] == []


def test_a_scrap_of_wing_shadow_beside_an_aircraft_is_not_debris_but_the_same_mark_elsewhere_is(cal, pose, pavement):
    for near, flags in ((True, 0), (False, 1)):
        w, ramp = watch(cal, pose), type(pavement)()
        plane = lambda t: [track(1, "aircraft", 2, 24)] if near else []
        assert play(w, ramp, 8, plane)[0] == []
        ramp.patch(-3, 18, .3, .25, colour=(140, 140, 140))
        assert len(play(w, ramp, 12, plane, 8)[0]) == flags


def test_a_solid_thing_beside_an_aircraft_is_still_found(cal, pose, pavement):
    w, plane = watch(cal, pose), lambda t: [track(1, "aircraft", 2, 24)]
    assert play(w, pavement, 8, plane)[0] == []
    pavement.box(-3, 18, .3, GREY)
    assert len(play(w, pavement, 12, plane, 8)[0]) == 1
