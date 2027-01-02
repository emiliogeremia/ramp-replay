"""Shared pieces: a small calibrated camera, hand-made tracks and a painted piece of pavement."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ramp_replay.calibration import fit
from ramp_replay.calibration.pose import CameraPose
from ramp_replay.core.camera import PinholeCamera
from ramp_replay.rules.space import GroundSpace
from ramp_replay.store import Store
from ramp_replay.vision.shapes import footprint

CAMERA = PinholeCamera((0.0, -6.0, 8.0), (0.0, 22.0, 0.0), 62, 960, 540)
TAPED = np.array([(-12, 14), (12, 14), (-14, 40), (14, 40), (0, 24), (6, 18), (-6, 32)], float)


def ground_px(points):
    p = np.atleast_2d(np.asarray(points, float))
    return CAMERA.project(np.column_stack([p, np.zeros(len(p))]))[0]


@pytest.fixture(scope="session")
def cal():
    return fit(ground_px(TAPED), TAPED, (960, 540))


@pytest.fixture(scope="session")
def pose(cal):
    return CameraPose(cal)


@pytest.fixture
def space(cal):
    return GroundSpace(cal)


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "ramp.db")
    yield s
    s.close()


def track(id, cls, x, y, heading=np.pi / 2, speed=0.0, sigma=.3, dims=None, hits=50, **more):
    """A track as the rules see it."""
    dims = dims or {"aircraft": (8.3, 11.0, 2.7), "vehicle": (5.4, 1.9, 1.8), "object": (5.4, 1.9, 1.8)}.get(cls)
    pos, vel = np.array([x, y], float), speed * np.array([np.cos(heading), np.sin(heading)])
    px = ground_px([pos])[0]
    t = SimpleNamespace(id=id, cls=cls, pos=pos, vel=vel, speed=speed, heading=heading, heading_known=True, moving=speed > .45, hits=hits, seen=1e9, first=0.0, conf=.9, sigma=sigma, cov=np.eye(2) * sigma ** 2, dims=dims,
                        box=np.array([px[0] - 20, px[1] - 60, px[0] + 20, px[1]]), vbox=np.zeros(4), type_code=None, misfit=0.0, votes=np.eye(4)[("aircraft", "vehicle", "person", "object").index(cls)])
    t.nose = pos + .41 * (dims or (8.3,))[0] * np.array([np.cos(heading), np.sin(heading)])
    t.shape = lambda: footprint(cls, t.pos, t.heading, dims)
    for k, v in more.items():
        setattr(t, k, v)
    return t


class Pavement:
    """Concrete with texture and painted marks, seen by the test camera. Things can be put down on it."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        n = cv2.GaussianBlur(rng.normal(size=(540, 960)).astype("f4"), (0, 0), 3)
        self.base = np.repeat((165 + 7 * n / n.std())[..., None], 3, axis=2).astype(np.float32)
        self.rng, self.things = rng, []
        for a, b in (((-10, 20), (10, 20)), ((0, 14), (0, 38))):       # a stop bar and a lead-in line
            cv2.line(self.base, *(tuple(int(v) for v in p) for p in ground_px([a, b])), (60, 190, 225), 3, cv2.LINE_AA)
        for p in ground_px([(-6, 26), (6, 26)]):                       # tie-down rings
            cv2.circle(self.base, tuple(int(v) for v in p), 3, (70, 74, 76), -1, cv2.LINE_AA)
        crack = ground_px([(3, 16), (3.6, 17.5), (3.3, 19), (4.4, 21)]).astype(int)
        cv2.polylines(self.base, [crack], False, (110, 112, 114), 1, cv2.LINE_AA)
        drain = ground_px([(-7, 16.4), (-6.2, 16.4), (-6.2, 17.2), (-7, 17.2)]).astype(int)
        cv2.fillPoly(self.base, [drain], (90, 92, 94), cv2.LINE_AA)

    def patch(self, x, y, w, d, colour=None, shade=None):
        """Flat paint or shade on the ground, w metres wide and d deep."""
        self.things.append((ground_px([(x - w / 2, y), (x + w / 2, y), (x + w / 2, y + d), (x - w / 2, y + d)]), colour, shade))

    def box(self, x, y, size, colour):
        """A solid standing on the ground."""
        s = size / 2
        c = CAMERA.project(np.array([(x + i * s, y + j * s, k * s) for i in (-1, 1) for j in (-1, 1) for k in (0, 1)]))[0]
        self.things.append((cv2.convexHull(c.astype(np.float32))[:, 0], colour, None))

    def frame(self, light=1.0):
        img = self.base.copy()
        for poly, colour, shade in self.things:
            m = np.zeros(img.shape[:2], np.uint8)
            cv2.fillPoly(m, [np.round(poly * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
            a = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), .6)[..., None]
            img = img * (1 - a) + (img * shade if shade else np.array(colour, np.float32)) * a
        return np.clip(img * light + self.rng.normal(0, 1.6, img.shape), 0, 255).astype(np.uint8)


@pytest.fixture
def pavement():
    return Pavement()


# ---- a small recorded ramp, built once through the real pipeline
@pytest.fixture(scope="session")
def built(tmp_path_factory):
    """Two simulated shifts of 15 minutes in a real database, with the simulated reviewer's verdicts."""
    from ramp_replay.core.config import load_site
    from ramp_replay.sim.datasets import write_sample_site
    from ramp_replay.sim.history import run_shift

    root = tmp_path_factory.mktemp("site")
    write_sample_site(root)
    site, s = load_site(root / "config/site.yaml"), Store(root / "ramp.db")
    weather = root / "weather"
    weather.mkdir()
    cam = site["cameras"]["sample-ramp"]
    shifts = [run_shift(site, cam, s, root / "media", seed, 1796130000.0 + 86400 * n, .25, work=weather) for n, seed in enumerate((500, 502))]
    s.close()
    return site, root, shifts


@pytest.fixture
def filled(built, tmp_path):
    """A fresh copy of that database for a test to change."""
    import shutil

    site, root, _ = built
    shutil.copy(root / "ramp.db", tmp_path / "ramp.db")
    s = Store(tmp_path / "ramp.db")
    yield site, s, tmp_path
    s.close()


@pytest.fixture(scope="module")
def ramp(built, tmp_path_factory):
    _, root, _ = built
    data = tmp_path_factory.mktemp("data")
    shutil.copy(root / "ramp.db", data / "ramp.db")

    def go(*args, code=0, text=None):
        r = subprocess.run([sys.executable, "-m", "ramp_replay", "--data", str(data), "--by", "tester", *map(str, args)], cwd=Path(__file__).resolve().parent.parent, capture_output=True, text=True, input=text, env={**os.environ, "COLUMNS": "200"})
        assert r.returncode == code, r.stdout + r.stderr
        assert "Traceback" not in r.stderr
        return r.stdout + r.stderr
    go.data = data
    return go
