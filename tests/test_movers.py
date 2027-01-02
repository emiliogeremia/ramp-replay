"""Things the detector has no name for: seen when they move, and not forgotten when they stop."""
import numpy as np
import pytest

from conftest import ground_px
from ramp_replay.calibration.pose import CameraPose
from ramp_replay.vision.detect import OBJECT
from ramp_replay.vision.movers import MoverWatch


@pytest.fixture
def scene(cal):
    """A 2 m wide, 1.8 m tall box of bright paint that drives in, stops, and later leaves."""
    pose, rng = CameraPose(cal), np.random.default_rng(1)
    ground = np.clip(rng.normal(140, 3, (540, 960, 3)), 0, 255).astype(np.uint8)

    def picture(x):
        f = ground.copy()
        if x is not None:
            (x0, y1), (x1, _) = ground_px([(x - 1.5, 20), (x + 1.5, 20)])
            f[int(y1 - 50):int(y1), int(x0):int(x1)] = (40, 60, 220)
        return f
    return MoverWatch(cal, pose, (960, 540)), picture


def test_a_parked_cart_stays_known_and_a_departed_one_does_not(scene):
    watch, picture = scene
    where = lambda n: None if n < 15 else min(-10 + .5 * (n - 15), 0) if n < 700 else (n - 700) * .6 if n < 715 else None
    out = [watch(picture(where(n)), [], n * .2) for n in range(900)]
    assert any(len(r) and r[0][5] == OBJECT for r in out[20:35])
    assert sum(len(r) > 0 for r in out[60:690]) > 600              # two minutes after it stopped it is still there
    assert not any(len(r) for r in out[760:])


def test_something_in_front_of_an_aircraft_is_not_part_of_it():
    plane = (np.array([300., 200., 700., 330.]), True)
    assert not MoverWatch._explained(np.array([450., 260., 560., 420.]), [plane])      # its foot is well below the aircraft's
    assert MoverWatch._explained(np.array([450., 230., 520., 328.]), [plane])
    assert MoverWatch._explained(np.array([450., 260., 560., 420.]), [(plane[0], False)])


@pytest.fixture
def parked(cal):
    """A grey aircraft-sized shape that stands on the ramp, and a person who walks past in front of it."""
    from conftest import track

    pose, rng = CameraPose(cal), np.random.default_rng(1)
    ground = np.clip(rng.normal(140, 3, (540, 960, 3)), 0, 255).astype(np.uint8)
    plane = track(1, "aircraft", 0, 27, leaving=False)
    plane.box = np.array([330., 170., 630., 290.])

    def picture(x=None, there=True):
        f = ground.copy()
        if there:
            f[190:280, 340:620] = np.random.default_rng(2).integers(70, 80, (90, 280, 1))
        if x is not None:
            (u, v), = ground_px([(x, 24)])
            f[int(v - 50):int(v), int(u - 9):int(u + 9)] = (40, 200, 230)
        return f
    return MoverWatch(cal, pose, (960, 540)), picture, plane


def test_a_person_in_front_of_a_parked_aircraft_is_found(parked):
    from ramp_replay.vision.detect import PERSON

    watch, picture, plane = parked
    known = [(plane.box, True)]
    for n in range(40):
        assert not len(watch(picture(), known, n * .2, [plane]))
    out = [watch(picture(-2 + .25 * k), known, 8 + k * .2, [plane]) for k in range(16)]
    assert sum(len(r) == 1 and r[0][5] == PERSON for r in out) >= 13


def test_a_parked_aircraft_is_known_to_be_there_until_it_leaves(parked):
    watch, picture, plane = parked
    for n in range(40):
        watch(picture(), [(plane.box, True)], n * .2, [plane])
    assert watch.there == {1}
    watch(picture(there=False), [], 8.2, [plane])
    assert watch.there == set()


def test_a_person_standing_at_a_propeller_is_not_learned_as_its_flicker(parked):
    watch, picture, plane = parked
    u, v = ground_px([(0, 24)])[0]
    disc = (u, v - 30, 15)
    for n in range(40):
        watch(picture(), [(plane.box, True)], n * .2, [plane], [disc])
    for k in range(9):                        # walks up to it, then stands there
        watch(picture(-2 + .25 * k), [(plane.box, True)], 8 + k * .2, [plane], [disc])
    stood = [watch(picture(0), [(plane.box, True)], 9.8 + k * .2, [plane], [disc]) for k in range(60)]
    assert sum(len(r) == 1 for r in stood) >= 55


def test_a_parked_cart_is_not_forgotten_when_somebody_walks_past_in_front(scene):
    watch, picture = scene

    def look(n):
        f = picture(None if n < 15 else min(-10 + .5 * (n - 15), 0))
        if 100 <= n < 130:
            (u, v), = ground_px([(-5 + (n - 100) * .33, 17)])
            f[int(v - 62):int(v), int(u - 9):int(u + 9)] = (40, 200, 230)
        return f
    out = [watch(look(n), [], n * .2) for n in range(200)]
    (x0, y1), (x1, _) = ground_px([(-1.5, 20), (1.5, 20)])
    cart = np.array([x0, y1 - 50, x1, y1])
    near = lambda r: any(np.abs(b[:4] - cart).max() < 14 for b in r)
    assert sum(near(r) for r in out[60:]) >= 136


def test_the_shade_of_a_parked_thing_leaves_nothing_behind(scene):
    watch, picture = scene

    def look(n):
        there = 15 <= n < 400
        f = picture(0 if there else None)
        if there:                             # its shade, to the left of it
            (x0, y1), (x1, _) = ground_px([(-5, 20), (-1.6, 20)])
            f[int(y1 - 30):int(y1), int(x0):int(x1)] = f[int(y1 - 30):int(y1), int(x0):int(x1)] * .8
        return f
    out = [watch(look(n), [], n * .2) for n in range(430)]
    assert not any(len(r) for r in out[402:])
