import numpy as np
import pytest
from conftest import track

from ramp_replay.rules.turnaround import TurnaroundWatch, judge

STAND = [dict(name="Stand 1", kind="stand", polygon=[(-6, 20), (6, 20), (6, 34), (-6, 34)])]
DOWN = -np.pi / 2


@pytest.fixture
def visit(space):
    """An aircraft arrives at 5, stops at 10, shuts down at 20, is fuelled 60 to 100, starts at 200 and leaves at 220."""
    w, turns, first = TurnaroundWatch(space, STAND, idle_s=50), {}, None
    for t in range(0, 245):
        out = []
        if 5 <= t < 232:
            out.append(track(1, "aircraft", 0, 27 if 10 <= t < 220 else 30 if t < 10 else 27 + (t - 220) * .9, DOWN, 1.0 if t < 10 or t >= 220 else 0.0))
        if 30 <= t < 34:
            out.append(track(2, "person", 3, 24))
        if 60 <= t < 100:
            out.append(track(3, "vehicle", 8, 27))
        engines = {1: "beacon"} if t < 20 or t >= 200 else {}
        for turn in sum(w.update(out, float(t), engines, {1: .9}), []):
            turns[id(turn)] = turn
            first = first or turn
    return first, turns


def test_every_milestone_has_a_time_a_source_and_a_confidence(visit):
    turn, turns = visit
    assert len(turns) == 1 and turn.state == "leaving"
    m = {k: v[0] for k, v in turn.milestones.items()}
    want = dict(arrived=5, stopped=10, engine_off=20, first_person=30, first_vehicle=60, last_vehicle_clear=99, engine_on=200, moved_off=220, stand_clear=227)
    assert m.keys() == want.keys()
    assert all(abs(m[k] - want[k]) <= 2 for k in want)
    assert turn.milestones["stopped"][1] == "vision+ADS-B" and turn.milestones["engine_on"][1] == "vision, beacon"
    assert all(0 < v[2] <= 1 for v in turn.milestones.values())


def test_idle_gaps_are_when_nobody_is_near(visit):
    turn, _ = visit
    assert len(turn.idle) == 1 and turn.idle[0] == [99, 220]


def test_aircraft_already_there_gets_no_made_up_arrival(space):
    w = TurnaroundWatch(space, STAND)
    turn = [w.update([track(1, "aircraft", 0, 27, DOWN)], float(t), {})[0] for t in range(10)][0][0]
    assert turn.partial and "arrived" not in turn.milestones and "stopped" not in turn.milestones and "engine_off" not in turn.milestones


def test_a_truck_hiding_the_aircraft_does_not_end_the_turnaround(space):
    w = TurnaroundWatch(space, STAND)
    here, ended = [track(1, "aircraft", 0, 27, DOWN)], []
    for t in range(60):
        ended += w.update([] if 20 < t < 40 else here, float(t), {})[1]
    assert ended == [] and len(w.open) == 1


TARGET = [dict(name="Whole", start="stopped", end="moved_off", target=100)]


@pytest.mark.parametrize("marks,now,state", [({"stopped": (0,), "moved_off": (90,)}, 200, "met"), ({"stopped": (0,), "moved_off": (130,)}, 200, "late"), ({"stopped": (0,)}, 50, "running"),
                                             ({"stopped": (0,)}, 90, "at_risk"), ({"stopped": (0,)}, 101, "late"), ({}, 50, "unknown")])
def test_targets(marks, now, state):
    row = judge(marks, now, TARGET)[0]
    assert row["state"] == state and row["reason"]


def test_video_seconds_are_never_judged_against_a_target():
    row = judge({"stopped": (0,), "moved_off": (900,)}, 900, TARGET, "video")[0]
    assert row["state"] == "unknown" and "seconds of video" in row["reason"]


def test_rolling_out_over_the_line_is_not_a_new_arrival(space):
    w, turns = TurnaroundWatch(space, STAND), set()
    for t in range(60):
        y, v = (27, 0.0) if t < 30 else (27 - (t - 30) * .9, 1.0)
        if 45 < t < 48:
            y = 24                                     # one bad position puts it back over the line
        for turn in sum(w.update([track(1, "aircraft", 0, y, DOWN, v)], float(t), {}), []):
            turns.add(id(turn))
    assert len(turns) == 1 and not w.open
