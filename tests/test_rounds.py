"""The clips of the last round: drawn by chance, never shared between tuning and marking."""
import numpy as np

from ramp_replay.sim import datasets as D
from ramp_replay.sim.truth import true_events


def test_marked_clips_are_never_tuning_clips():
    held = {*D.ROUND3, *D.PROPS_HELD, *D.TARGETS_HELD, *D.SHARP_HELD}
    assert not held & {*D.EVAL, *D.LONG, *D.HELD, *D.PROPS_DEV, "targets-1", "targets-2", "targets-3", "targets-4", "targets-5", "targets-1-4k"}
    seeds = [s["seed"] for group in (D.EVAL, D.LONG, D.HELD, D.ROUND3, D.PROPS, D.TARGETS) for s in group.values()]
    assert len(seeds) == len(set(seeds))


def test_a_drawn_clip_is_the_same_every_time_and_unlike_the_next():
    assert D._drawn(1) == D._drawn(1) and D._drawn(1)["camera"] != D._drawn(2)["camera"]


def test_the_propeller_clip_has_real_events_and_harmless_look_alikes():
    world = D.eval_world("props-1")
    people = [a for a in world.actors if a.kind == "person"]
    events = [e for e in true_events(world) if e["kind"] == "prop"]
    assert 8 <= len(events) < len(people)                 # some walk up when it has stopped, or stay clear
    assert all(np.isfinite(e["best"]) and e["best"] <= 3 for e in events)


def test_the_sharp_camera_sees_the_same_ground_with_more_pixels():
    w = D.eval_world("targets-2-4k")
    assert (w.camera.width, w.camera.height) == (3840, 2160) and w.length == D.TARGET_SECONDS


def test_a_close_truck_is_marked_at_its_nearest_corner_and_not_its_middle():
    world = D.eval_world("held-1")
    for e in (e for e in true_events(world, t1=420) if e["kind"] == "proximity"):
        truck = next(a for a in world.actors if a.name == e["who"][0])
        away = min(np.hypot(*(np.array(truck.at(t)[:2]) - (e["x"], e["y"]))) for t in np.arange(e["t0"], e["t1"] + .01, .2))
        assert 1 < away < 3.8
