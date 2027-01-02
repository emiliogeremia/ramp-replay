"""A live camera on a real network stream: it starts, drops out, comes back, and stops when told to."""
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from ramp_replay import pipeline
from ramp_replay.api.app import create_app
from ramp_replay.core.config import load_site
from ramp_replay.ingest.sources import LiveSource, SourceError
from ramp_replay.sim.datasets import write_sample_site
from ramp_replay.store import Store

PASSWORD = "correct horse battery"


class Camera:
    """A small network camera that serves moving JPEG, and can be switched off."""

    def __init__(self):
        self.on, self.served = True, 0
        camera = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if not camera.on:
                    return self.send_error(503)
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while camera.on:
                        frame = np.full((360, 640, 3), 150, np.uint8)
                        cv2.circle(frame, (40 + camera.served * 3 % 560, 300), 12, (40, 40, 200), -1)
                        jpeg = cv2.imencode(".jpg", frame)[1].tobytes()
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                        camera.served += 1
                        time.sleep(.05)
                except OSError:
                    pass

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.address = f"http://127.0.0.1:{self.server.server_port}/stream.mjpg"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def camera():
    c = Camera()
    yield c
    c.on = False
    c.server.shutdown()


def until(check, seconds=25):
    end = time.time() + seconds
    while time.time() < end:
        if got := check():
            return got
        time.sleep(.1)
    raise AssertionError("it never happened")


def test_an_outage_hands_back_control_and_the_picture_returns(camera):
    source, seen = LiveSource(camera.address), []
    for _, _, frame in source.frames():
        seen.append(frame is not None)
        if len(seen) == 5:
            camera.on = False
        if seen[-1] is False:
            camera.on = True
        if seen.count(False) and seen[-1]:
            break
    source.stop()
    assert seen[:5] == [True] * 5 and seen[-1]


def test_a_camera_that_stays_away_is_an_error(camera):
    source = LiveSource(camera.address, patience=.5)
    camera.on = False
    with pytest.raises(SourceError, match="no picture"):
        for _ in source.frames():
            pass


def test_a_wrong_address_does_not_show_the_password():
    with pytest.raises(SourceError) as e:
        LiveSource("http://user:hunter2@127.0.0.1:9/none")
    assert "hunter2" not in str(e.value)


@pytest.mark.slow
def test_live_camera_from_the_dashboard(camera, tmp_path, monkeypatch):
    class Boxes:                                   # the detector itself is tested elsewhere
        provenance = "test boxes"

        def __call__(self, frame, t=None, index=None):
            return np.array([[300, 250, 322, 310, .9, 0]], float)

    monkeypatch.setattr(pipeline, "make_detector", lambda site, clip=None: Boxes())
    write_sample_site(tmp_path)
    site, store = load_site(tmp_path / "config/site.yaml"), Store(tmp_path / "ramp.db")
    cam = site["cameras"]["sample-ramp"]
    cam.update(source=camera.address, provenance="live", timebase={"kind": "clock"}, calibration=None, perspective=[[250, 42], [330, 98]], zones=[], watch=None, adsb=None, weather=None)
    app = create_app(site, store, tmp_path / "media", tmp_path / "labels")
    app.state.runner.again_s = .5
    app.state.auth.add("sam", PASSWORD, "operator")
    with TestClient(app, headers={"X-Ramp-Replay": "1"}) as c:
        c.post("/api/login", json=dict(name="sam", password=PASSWORD))
        state = lambda: c.get("/api/overview").json()["cameras"][0]
        assert c.post("/api/cameras/sample-ramp/run").json() == dict(started=True)
        assert c.post("/api/cameras/sample-ramp/run").json() == dict(started=False)
        live = until(lambda: state()["live"])
        assert live["timebase"] == "clock" and until(lambda: state()["live"]["tracks"])
        picture = c.get("/api/cameras/sample-ramp/picture.jpg").content
        assert cv2.imdecode(np.frombuffer(picture, np.uint8), 1) is not None

        monkeypatch.setattr(pipeline, "time_to_split", lambda run, t: t > 1)           # long recordings are split without a gap in the service
        until(lambda: store.value("SELECT COUNT(*) FROM sessions WHERE ended IS NOT NULL") >= 2)
        monkeypatch.setattr(pipeline, "time_to_split", lambda run, t: False)

        until(lambda: state()["live"])
        camera.on = False
        time.sleep(3)
        began = time.time()
        assert c.post("/api/cameras/sample-ramp/stop").json() == dict(stopped=True)     # also while the camera is away
        assert time.time() - began < 15 and not state()["running"]
    assert store.value("SELECT COUNT(*) FROM sessions WHERE ended IS NULL") == 0
    assert store.value("SELECT COUNT(*) FROM sessions WHERE provenance != 'live'") == 0
    store.close()


def test_a_live_camera_tries_again_after_an_error(tmp_path, monkeypatch):
    from ramp_replay.api.live import Hub, Runner
    calls = []

    def run_camera(*_, **__):
        calls.append(1)
        if len(calls) < 3:
            raise SourceError("no picture for 60 s")
        return 7
    monkeypatch.setattr(pipeline, "run_camera", run_camera)
    done = []
    runner = Runner({"cameras": {"a": {"source": "rtsp://x"}, "b": {"source": "b.mp4"}}}, None, tmp_path, Hub(), done.append, again_s=.05)
    runner.start("a")
    until(lambda: done, 5)
    runner.stop_all()
    assert done[0] == 7 and "a" not in runner.errors

    calls.clear()
    runner.start("b")
    until(lambda: not runner.running("b"), 5)
    assert len(calls) == 1 and "Trying again" not in runner.errors["b"]                # a file is played once


def test_a_power_cut_does_not_hide_the_shift(tmp_path):
    store, now = Store(tmp_path / "ramp.db"), 1_796_130_000.0
    base = dict(camera="a", title="A", created=now, timebase="clock", zone="America/New_York", detector="x", calibrated=0, config="{}")
    cut = store.insert("sessions", **base, provenance="live", started=now - 3600, stats='{"seconds": 1800}')
    going = store.insert("sessions", **base, provenance="live", started=now - 60, stats='{"seconds": 50}')
    assert store.close_cut_off(now) == [cut]
    assert store.value("SELECT ended FROM sessions WHERE id=?", cut) == now - 1800
    assert store.value("SELECT ended FROM sessions WHERE id=?", going) is None
    store.close()


def test_a_recording_is_split_when_the_stand_is_quiet():
    from types import SimpleNamespace as N
    quiet = N(turns=N(open={}), rules=N(live={}), fod_open={}, bad=None)
    busy = N(turns=N(open={"A1": 1}), rules=N(live={}), fod_open={}, bad=None)
    assert [pipeline.time_to_split(r, h * 3600) for r in (quiet, busy) for h in (1, 3, 12)] == [False, True, True, False, False, True]
