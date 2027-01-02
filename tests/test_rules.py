"""Rules on hand-placed tracks, where the right answer is known."""
import numpy as np
import pytest
from conftest import track

from ramp_replay.rules.engine import RuleEngine
from ramp_replay.rules.space import PictureSpace
from ramp_replay.tracking.tracker import Track

STAND = dict(name="Stand 1", kind="stand", polygon=[(-6, 20), (6, 20), (6, 34), (-6, 34)], rules=[dict(who="vehicle", when="stand_empty", message="{who} crossing empty stand")])
LANE = dict(name="Taxilane", kind="taxilane", polygon=[(-40, 40), (40, 40), (40, 52), (-40, 52)], rules=[dict(who="person", when="always", message="{who} on foot in the taxilane")])


def play(engine, scene, seconds=3.0, engines=None, start=0.0, step=.2):
    opened, closed = [], []
    for t in np.arange(start, start + seconds, step):
        a, b = engine.update(scene(t) if callable(scene) else scene, float(t), engines)
        opened, closed = opened + a, closed + b
    return opened, closed


@pytest.fixture
def engine(space):
    return RuleEngine(space, [STAND, LANE])


PLANE = dict(x=0, y=27, heading=-np.pi / 2)


def test_person_near_a_live_propeller_is_critical_with_distance_and_error(engine):
    plane = track(1, "aircraft", **PLANE)
    opened, _ = play(engine, [plane, track(2, "person", .5, 27 - 3.4 - 2)], engines={1: "beacon"})
    assert [i.kind for i in opened] == ["prop"]
    i = opened[0]
    assert i.severity == "critical" and i.measured and 1.3 < i.closest < 2.2 and i.sigma > .2 and .5 < i.chance <= 1


def test_a_person_who_comes_after_the_last_proof_is_not_near_a_live_propeller(engine):
    plane, person = track(1, "aircraft", **PLANE), track(2, "person", .5, 21.6)
    opened = []
    for t in np.arange(0, 4, .2):           # the engine is still listed, but it was last seen live as the person arrived
        opened += engine.update([plane, person], float(t), {1: "beacon"}, {1: .1})[0]
    assert opened == []
    assert engine.update([plane, person], 4.0, {1: "beacon"}, {1: 3.9})[0][0].kind == "prop"


def test_two_people_passing_one_propeller_are_two_flags(engine):
    plane = track(1, "aircraft", **PLANE)
    first = lambda t: track(2, "person", .5 + 2 * t, 21.6)
    def scene(t):
        out = [plane, first(t)]
        return out + [track(3, "person", -1.5, 24.5)] if t >= 2 else out
    assert len([i for i in play(engine, scene, 4, engines={1: "beacon"})[0] if i.kind == "prop"]) == 2


def test_a_person_who_gets_a_new_number_is_still_one_flag(engine):
    plane = track(1, "aircraft", **PLANE)
    scene = lambda t: [plane, track(2 if t < 1 else 3, "person", .5, 21.6)]
    assert len(play(engine, scene, 3, engines={1: "beacon"})[0]) == 1


def test_same_person_is_fine_once_the_engine_is_off(engine):
    assert play(engine, [track(1, "aircraft", **PLANE), track(2, "person", .5, 21.6)])[0] == []


def test_person_at_the_tail_of_a_running_aircraft_is_not_a_propeller_alert(engine):
    assert play(engine, [track(1, "aircraft", **PLANE), track(2, "person", 1, 32)], engines={1: "beacon"})[0] == []


def test_vehicle_driving_close_to_an_aircraft(engine):
    opened, closed = play(engine, lambda t: [track(1, "aircraft", **PLANE), track(3, "vehicle", 7.2, 18 + 3 * t, speed=3.0)], 8)
    assert [i.kind for i in opened] == ["proximity"] and len(closed) == 1
    assert opened[0].closest < 1.5


def test_parked_fuel_truck_is_not_a_proximity_alert(engine):
    assert play(engine, [track(1, "aircraft", **PLANE), track(3, "vehicle", 7.2, 27)])[0] == []


def test_tug_towing_an_aircraft_is_not_a_proximity_alert(engine):
    both = lambda t: [track(1, "aircraft", 0, 27 + t, np.pi / 2, 1.0), track(3, "vehicle", 0, 20 + t, np.pi / 2, 1.0)]
    assert [i for i in play(engine, both)[0] if i.kind == "proximity"] == []


def test_no_alert_when_the_error_bar_is_too_big(engine):
    """This is the range cap: far away the system admits it cannot tell."""
    far = [track(1, "aircraft", sigma=.9, **PLANE), track(2, "person", .5, 21.6, sigma=1.4)]
    assert play(engine, far, engines={1: "beacon"})[0] == []
    assert engine.capped


def test_speed_needs_to_last(engine):
    assert play(engine, [track(4, "vehicle", -20, 46, 0, 10.0)], .5)[0] == []
    opened, _ = play(engine, lambda t: [track(4, "vehicle", -20 + 10 * t, 46, 0, 10.0)], 3, start=10)
    assert [i.kind for i in opened] == ["speed"] and opened[0].value == pytest.approx(10)


def test_vehicle_on_an_empty_stand_but_not_on_an_occupied_one(engine):
    car = lambda t: [track(5, "vehicle", -5 + 2 * t, 30, 0, 2.0)]
    assert [i.zone for i in play(engine, car)[0]] == ["Stand 1"]
    busy = RuleEngine(engine.space, [STAND, LANE], dict(proximity=dict(on=False)))
    assert play(busy, lambda t: car(t) + [track(1, "aircraft", **PLANE)])[0] == []


def test_one_person_who_disappears_for_a_moment_is_one_event(engine):
    walk = lambda t: [] if 2 < t < 5 else [track(8 if t < 3 else 9, "person", -2 + t, 45, 0, 1.0)]
    opened, closed = play(engine, walk, 20)
    assert len(opened) == 1 and set(opened[0].tracks) == {8, 9}
    assert len(closed) == 0 or closed[0] is opened[0]


def test_two_people_are_two_events(engine):
    assert len(play(engine, [track(8, "person", -20, 45), track(9, "person", 20, 45)])[0]) == 2


def test_something_standing_in_the_taxilane(engine):
    cart = [track(6, "object", 3, 46)]
    assert play(engine, cart, 80, step=1)[0] == []
    assert [i.kind for i in play(engine, cart, 20, start=80, step=1)[0]] == ["left_behind"]


def test_a_rule_can_be_switched_off_and_changed(space):
    near = [track(1, "aircraft", **PLANE), track(2, "person", .5, 21.6)]
    assert play(RuleEngine(space, [], dict(prop=dict(on=False))), near, engines={1: "x"})[0] == []
    assert play(RuleEngine(space, [], dict(prop=dict(limit=1.0))), near, engines={1: "x"})[0] == []


def test_uncalibrated_camera_never_reports_metres_speed_or_propellers():
    s = PictureSpace([[400, 40], [500, 80]])
    e = RuleEngine(s, [])
    plane = Track(1, np.array([300., 300, 620, 450]), .9, 0, 9, np.eye(4)[0], hits=50)
    car = Track(2, np.array([640., 400, 760, 460]), .9, 0, 9, np.eye(4)[1], hits=50, moving=True)
    opened, _ = play(e, [plane, car], engines={1: "beacon"})
    assert [i.kind for i in opened] == ["proximity"]
    assert not opened[0].measured and opened[0].sigma is None and opened[0].chance is None


def test_a_remembered_position_never_raises_a_flag(engine):
    """A vehicle that left without being seen leaves a stale track behind. That must not flag an empty stand."""
    ghost = track(5, "vehicle", 0, 30)
    assert play(engine, lambda t: [setattr(ghost, "seen", -5.0) or ghost])[0] == []


def test_uncalibrated_gaps_are_not_judged_far_away():
    e = RuleEngine(PictureSpace([[400, 20], [500, 80]]), [])
    plane = Track(1, np.array([300., 330, 620, 410]), .9, 0, 0, np.eye(4)[0], hits=50)
    car = lambda t: [plane, Track(2, np.array([640., 390, 700, 410]), .9, 0, t, np.eye(4)[1], hits=50, moving=True)]
    assert play(e, car)[0] == []


def test_a_far_error_bar_does_not_hide_somebody_who_is_almost_certainly_too_close(engine):
    plane = lambda: track(1, "aircraft", 0, 45, heading=0.0, speed=6, sigma=1.5)
    near, far = track(2, "person", 0, 40.5, sigma=.6), track(2, "person", 0, 36.5, sigma=.6)
    assert [i.kind for i in play(engine, lambda t: [plane(), near], 2)[0]].count("person_moving_aircraft") == 1
    assert [i.kind for i in play(RuleEngine(engine.space, []), lambda t: [plane(), far], 2)[0]] == []


def test_without_metres_a_lost_box_that_shrank_to_nothing_raises_no_flag():
    from types import SimpleNamespace as NS

    from ramp_replay.rules.space import PictureSpace

    plane = NS(id=1, cls="aircraft", box=np.array([400., 300, 900, 600]), last=None, seen=0, moving=False, hits=50, speed=0, pos=None, votes=np.array([1., 0, 0, 0]))
    def flags(shrunk):
        rules, out = RuleEngine(PictureSpace([[300, 80], [900, 80]]), []), []
        for k in range(20):
            t = k * .2
            box = np.array([600., 560, 606, 566]) if shrunk else np.array([600., 500, 760, 620])
            truck = NS(id=2, cls="vehicle", box=box, last=np.array([600., 500, 760, 620]), seen=t - .05, moving=True, hits=9, speed=3, pos=None, votes=np.array([0, 1., 0, 0]))
            plane.seen = t
            out += rules.update([plane, truck], t)[0]
        return [i.kind for i in out]
    assert flags(False) == ["proximity"] and flags(True) == []
