"""Is the propeller live? Painted aircraft with a disc that shimmers and a beacon that flashes."""
import numpy as np
import pytest
from conftest import track

from ramp_replay.vision.engines import EngineWatch

PLANE = dict(x=0, y=22, heading=-np.pi / 2)


class Nose:
    """A plain picture with sensor noise, a propeller disc and a beacon."""

    def __init__(self, pose):
        self.rng, self.watch = np.random.default_rng(3), EngineWatch(pose, 10.0)
        self.plane = track(1, "aircraft", **PLANE)
        self.x, self.y, self.r = self.watch.disc(self.plane)
        self.plane.box = np.array([self.x - 130, self.y - 50, self.x + 130, self.y + 20])
        yy, xx = np.mgrid[:540, :960]
        self.disc = np.hypot(xx - self.x, yy - self.y) < self.r
        self.now = 0.0

    def play(self, seconds, turning=False, beacon=False, people=(), walker=False):
        """Returns [(t, live now, proof)] for every look."""
        out = []
        for _ in range(round(seconds * 10)):
            t = self.now = round(self.now + .1, 1)
            f = np.full((540, 960, 3), 140.0) + self.rng.normal(0, 1, (540, 960, 1))
            f[self.disc] = 90 + (self.rng.normal(0, 4, (self.disc.sum(), 1)) if turning else 0)
            if beacon and t % 1.2 < .2:
                f[int(self.y - 52):int(self.y - 46), int(self.x + 60):int(self.x + 66)] = (20, 20, 250)
            if walker:
                f[int(self.y - 20):int(self.y + 30), int(self.x - 20 + 40 * (t % 1)):int(self.x - 10 + 40 * (t % 1))] = (30, 200, 220)
            tracks = [self.plane, *people]
            self.watch.look(np.clip(f, 0, 255).astype(np.uint8), tracks, t)
            live = self.watch.state(tracks, t)
            out.append((t, 1 in live, self.watch.proof.get(1, -1e9)))
        return out


@pytest.fixture
def nose(pose):
    return Nose(pose)


def test_a_still_propeller_is_not_live(nose):
    assert not any(live for _, live, _ in nose.play(10))


def test_a_turning_propeller_is_live_and_stops_counting_within_a_second(nose):
    on = nose.play(6, turning=True)
    assert on[-1][1] and on[-1][2] == on[-1][0]
    stopped = nose.now
    assert nose.play(5)[-1][2] < stopped + 1.0


def test_a_beacon_counts_until_the_flash_that_does_not_come(nose):
    nose.play(9, beacon=True)
    assert nose.watch.source[1] == "beacon"
    off = nose.now
    assert nose.play(4)[-1][2] <= off + .6                # half way to the flash that did not come
    assert nose.play(4, beacon=True)[-1][2] > nose.now - 1.4     # two flashes are enough to count again


def test_somebody_moving_at_the_nose_does_not_make_it_live(nose):
    nose.play(3)
    person = track(2, "person", 0, 18)
    person.box = np.array([nose.x - 22, nose.y - 22, nose.x + 32, nose.y + 32])
    assert not any(live for _, live, _ in nose.play(5, people=[person], walker=True))


def test_a_person_in_front_does_not_hide_that_it_is_still_turning(nose):
    nose.play(5, turning=True)
    person = track(2, "person", 0, 18)
    person.box = np.array([nose.x - 60, nose.y - 50, nose.x + 60, nose.y + 50])
    assert all(live for _, live, _ in nose.play(6, turning=True, people=[person]))


def test_nothing_is_claimed_on_a_time_lapse(pose):
    w = EngineWatch(pose, 1.0)
    w.look(np.zeros((540, 960, 3), np.uint8), [track(1, "aircraft", **PLANE)], 0.0)
    assert not w.pictures and w.state([track(1, "aircraft", **PLANE)], 0.0) == {}


def test_a_beacon_is_found_where_it_is_although_something_red_moves_behind_it(nose):
    look = nose.watch.look
    def behind(frame, tracks, t):             # red paint that taxies by above the nose, a little further each look
        x = int(nose.x - 120 + 20 * t)
        frame[int(nose.y - 54):int(nose.y - 44), x:x + 12] = (20, 20, 220)
        look(frame, tracks, t)
    nose.watch.look = behind
    nose.play(9, beacon=True)
    b = nose.watch.beacons[1]
    assert abs(b.x - nose.x - 63) < 5 and abs(b.y - nose.y + 49) < 5
