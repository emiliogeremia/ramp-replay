"""Following things: keeping a number, and not handing it to somebody else."""
import numpy as np
import pytest

from ramp_replay.tracking.tracker import Tracker
from ramp_replay.vision.detect import AIRCRAFT, PERSON, VEHICLE

PLANE, TRUCK, WALKER = np.array([700, 400, 1150, 560.]), np.array([300, 500, 420, 580.]), np.array([900, 600, 930, 690.])


def row(box, cls, conf=.8):
    return [*box, conf, cls]


def steady(tracker, rows, seconds, t=0.0, dt=.2):
    for _ in range(int(round(seconds / dt))):
        out = tracker.update(rows, t)
        t += dt
    return out, t


@pytest.fixture
def tracker():
    return Tracker(person_height=lambda y: 80.0)


def test_one_look_is_not_enough(tracker):
    assert tracker.update([row(TRUCK, VEHICLE)], 0) == []
    steady(tracker, [row(TRUCK, VEHICLE)], 1, .2)
    assert len(tracker.tracks) == 1 and tracker.tracks[0].confirmed


def test_a_faint_box_keeps_a_track_but_never_starts_one(tracker):
    assert steady(tracker, [row(TRUCK, VEHICLE, .2)], 2)[0] == [] and not tracker.tracks
    _, t = steady(tracker, [row(TRUCK, VEHICLE)], 1, 2)
    out, _ = steady(tracker, [row(TRUCK, VEHICLE, .2)], 5, t)
    assert [o.id for o in out] == [1] and out[0].seen > 7


def test_parked_things_are_remembered_longer_than_people(tracker):
    _, t = steady(tracker, [row(PLANE, AIRCRAFT), row(WALKER, PERSON)], 5)
    out, _ = steady(tracker, [], 5, t)
    assert [o.cls for o in out] == ["aircraft"]


def test_a_passing_truck_does_not_take_a_parked_things_number(tracker):
    _, t = steady(tracker, [row(TRUCK, VEHICLE)], 10)
    for k in range(20):                                      # the parked one is hidden while another drives over the spot
        tracker.update([row(TRUCK + [40 * k - 400, 0, 40 * k - 400, 0], VEHICLE)], t + .2 * k)
    parked = next(tr for tr in tracker.tracks if tr.id == 1)
    assert np.allclose(parked.box, TRUCK, atol=30)


@pytest.mark.parametrize("looks", [5, 2.5])
@pytest.mark.parametrize("way", [(1, 0), (-1, 0), (.7, .25)])
def test_a_parked_aircraft_keeps_its_number_when_it_sets_off(tracker, looks, way):
    _, t = steady(tracker, [row(PLANE, AIRCRAFT)], 20, dt=1 / looks)
    for k in range(int(6 * looks)):
        s = k / looks
        shift = np.tile(np.array(way) * (30 * s * s if s < 2 else 120 * s - 120), 2)
        out = tracker.update([row(PLANE + shift, AIRCRAFT)], t + s)
    assert [o.id for o in out] == [1] and out[0].moving and abs(out[0].box - PLANE - shift).max() < 90


def test_something_passing_in_front_does_not_make_it_leave(tracker):
    """A truck that hides the left half moves one edge of the box, not both."""
    _, t = steady(tracker, [row(PLANE, AIRCRAFT)], 20)
    for k in range(15):
        out = tracker.update([row(PLANE + [min(15 * k, 200), 0, 0, 0], AIRCRAFT)], t + .2 * k)
        assert not tracker.tracks[0].leaving and not out[0].moving


def test_people_and_vehicles_never_swap(tracker):
    _, t = steady(tracker, [row(WALKER, PERSON)], 2)
    out, _ = steady(tracker, [row(WALKER, VEHICLE)], 1, t)
    assert {(o.id, o.cls) for o in out} <= {(1, "person"), (2, "vehicle")}


def test_measured_position_speed_and_error(cal, pose):
    """A walker at 1.4 m/s, seen through a real calibration."""
    tr = Tracker(cal, pose)
    rng = np.random.default_rng(3)
    for k in range(40):
        at = np.array([-4 + .28 * k, 25.0])
        body = np.array([[at[0] + dx, at[1], z] for dx in (-.25, .25) for z in (0, 1.75)])
        px = pose.project(body)
        box = np.concatenate([px.min(0), px.max(0)]) + rng.normal(0, 1, 4)
        out = tr.update([row(box, PERSON)], .2 * k)
    o = out[0]
    assert np.hypot(*(o.pos - at)) < 3 * o.sigma and .05 < o.sigma < 1 and o.speed == pytest.approx(1.4, abs=.3) and o.moving


def test_far_things_carry_a_bigger_error(cal, pose):
    def sigma(y):
        tr = Tracker(cal, pose)
        px = pose.project(np.array([[0, y, 0], [.5, y, 1.75]]))
        return steady(tr, [row(np.concatenate([px.min(0), px.max(0)]), PERSON)], 4)[0][0].sigma
    assert sigma(60) > 2 * sigma(20)


def test_a_truck_in_front_does_not_take_over_a_parked_aircraft():
    """The detector draws one box around both for a few seconds. The aircraft keeps its number, and its place."""
    tracker, seen = Tracker(size=(1920, 1080), person_height=lambda row: 80), []
    alone, both, after = [700, 400, 1180, 610, .85, 0], [690, 398, 1190, 960, .85, 0], [640, 400, 1180, 618, .8, 0]
    for n in range(120):
        row = alone if n < 40 else both if n < 50 else after
        rows = np.array([r for r in [row] if not tracker.merged(np.array(r, float))], float).reshape(-1, 6)
        seen.append([q.id for q in tracker.update(rows, n * .2)])
    assert all(s == [1] for s in seen[5:])


def test_a_parked_aircraft_takes_its_number_back_from_a_box_that_slid_onto_it():
    tracker = Tracker(size=(1920, 1080), person_height=lambda row: 80)
    for n in range(120):
        box = [700, 400, 1180, 610, .85, 0] if n < 40 else [940, 380, 1420, 900, .85, 0] if n < 60 else [940 - 24 * (n - 60), 390, 1420 - 24 * (n - 60), 900 - 28 * (n - 60), .8, 0] if n < 70 else [690, 402, 1175, 612, .8, 0]
        out = tracker.update(np.array([box], float), n * .2)
    assert [q.id for q in out] == [1] and len(tracker.tracks) == 1


def truck_box(pose, x, y, heading):
    """What a 7 m tanker looks like from the camera: a chassis half a metre up, a tank above it, and wheels under it."""
    along, side = np.array([np.cos(heading), np.sin(heading)]), np.array([-np.sin(heading), np.cos(heading)])
    points = [(a, b, z) for a in (-3.5, 3.5) for b in (-1.05, 1.05) for z in (.5, .85)] + [(a, b, z) for a in (-3.3, 3.3) for b in (-.9, .9) for z in (1.2, 2.55)]
    points += [(a, b, 0.0) for a in (-2.1, 2.35) for b in (-.9, .9)]
    uv = pose.project(np.array([[*(np.array([x, y]) + a * along + b * side), z] for a, b, z in points]))
    return np.array([*uv.min(0), *uv.max(0)])


def test_a_truck_that_pulls_up_is_put_where_it_stopped(cal, pose):
    from ramp_replay.vision.movers import OBJECT

    tracker, errors = Tracker(calibration=cal, pose=pose), []
    for k in range(60):                                      # 4 m/s, brakes at 2.5 m/s2 and stands from t = 5.6 s
        t = k * .2
        b = max(t - 4, 0)
        y = 8 + 4 * min(t, 4) + (4 * b - 1.25 * b * b if b < 1.6 else 3.2)
        tracker.update([row(truck_box(pose, -5, y, np.pi / 2), OBJECT, .48)], t)
        if t > 2:
            errors.append(np.hypot(*(tracker.tracks[0].pos - (-5, y))))
    tr = tracker.tracks[0]
    assert tr.dims == (7.0, 2.1, 2.6) and max(errors) < 1.2 and errors[-1] < .5
    assert not tr.moving and tr.speed < .2


def test_a_parked_truck_has_its_speed_soon_after_it_sets_off(cal, pose):
    from ramp_replay.vision.movers import OBJECT

    tracker = Tracker(calibration=cal, pose=pose)
    for k in range(75):
        t = k * .2
        a = max(t - 13, 0)
        tracker.update([row(truck_box(pose, -5, 22 + a * a, np.pi / 2), OBJECT, .48)], t)
    assert tracker.tracks[0].moving and abs(tracker.tracks[0].speed - 2 * a) < 1.2
