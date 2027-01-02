"""Pixels in, a flag on the dashboard out. Renders a short clip and runs the whole pipeline over it."""
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from ramp_replay.api.app import create_app
from ramp_replay.core.config import load_site
from ramp_replay.ingest.sources import FileSource
from ramp_replay.pipeline import CameraRun, run_camera
from ramp_replay.sim.datasets import eval_world, write_sample_site
from ramp_replay.store import Store
from ramp_replay.vision.detect import SimulatedDetector

ROOT = Path(__file__).resolve().parent.parent
PASSWORD = "correct horse battery"


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    """Forty seconds of empty ramp on which the FAA test items appear after twelve."""
    from ramp_replay.sim.scene import render
    out = tmp_path_factory.mktemp("clip") / "targets"
    world = eval_world("targets-1")
    world.length = 24.0
    render(world, out)
    return out.with_suffix(".mp4"), world


@pytest.mark.slow
def test_objects_on_the_pavement_become_flags_a_signed_in_person_can_judge(clip, tmp_path):
    path, world = clip
    write_sample_site(tmp_path)
    site, store = load_site(tmp_path / "config/site.yaml"), Store(tmp_path / "ramp.db")
    cam = {**site["cameras"]["sample-ramp"], "adsb": None}
    source = FileSource(path)
    run = CameraRun(site, cam, store, tmp_path / "media", SimulatedDetector(world), source.size, source.fps)
    for index, t, frame in source.frames():
        run.step(index, t, frame, index % 2 == 0)
    session = run.finish()
    store.close()

    store = Store(tmp_path / "ramp.db")                            # as after a restart
    app = create_app(site, store, tmp_path / "media", tmp_path / "labels")
    app.state.auth.add("sam", PASSWORD, "operator")
    c = TestClient(app, headers={"X-Ramp-Replay": "1"})
    c.post("/api/login", json=dict(name="sam", password=PASSWORD))
    q = c.get("/api/incidents", params=dict(kind="fod", status="new", limit=500)).json()
    assert q["total"] >= 20
    i = q["rows"][0]
    assert i["provenance"] == "simulated" and i["measured"] and i["sigma"] > 0
    nearest = min(np.hypot(a.at(20)[0] - i["x"], a.at(20)[1] - i["y"]) for a in world.active(20) if a.kind == "debris")
    assert nearest < 1.5
    picture = c.get(f"/media/{i['shot']}")
    assert picture.status_code == 200 and cv2.imdecode(np.frombuffer(picture.content, np.uint8), 1).shape[1] >= 1280
    assert c.get(f"/media/{c.get(f'/api/sessions/{session}').json()['video']}").status_code == 200
    assert c.post(f"/api/incidents/{i['id']}/verdict", json=dict(verdict="real")).json()["labelled"] == 1
    assert c.get("/api/ask", params=dict(q="How many possible FOD alerts?")).json()["count"] == q["total"]


@pytest.mark.slow
@pytest.mark.skipif(not (ROOT / "samples/dev-1.mp4").exists() or not (ROOT / "models/yolo11m.pt").exists(), reason="run ./ramp evaluate quick first, to make the clip and fetch the weights")
def test_the_real_detector_finds_the_known_events_on_a_development_clip():
    from ramp_replay.evaluation.harness import add_up, run_clip
    card = add_up([run_clip("dev-1", ROOT)])
    assert card["events"]["all"]["recall"]["share"] >= .75


def test_run_camera_says_what_is_wrong_with_a_bad_file(tmp_path):
    write_sample_site(tmp_path)
    (tmp_path / "samples").mkdir()
    (tmp_path / "samples/sample.mp4").write_text("not a video")
    site = load_site(tmp_path / "config/site.yaml")
    with pytest.raises(RuntimeError, match="cannot read|no pictures"):
        run_camera(site, "sample-ramp", Store(":memory:"), tmp_path / "media")
