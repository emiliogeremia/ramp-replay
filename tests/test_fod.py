"""Possible-FOD tests on small synthetic videos."""
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from ramp_replay.detect import PERSON
from ramp_replay.fod import find_fod
from ramp_replay.track import Perspective, Track, speeds

CFG = yaml.safe_load((Path(__file__).parent.parent / "config" / "config.yaml").read_text())["fod"]
FPS, N = 30, 210
P = Perspective([[0, 80], [400, 80.01]])
AREA = [[[20, 60], [620, 60], [620, 380], [20, 380]]]


def person():
    """Walks in, stands at the spot around frame 100 and walks away."""
    f = np.arange(N)
    x = np.interp(f, [0, 80, 100, 115, 140, N], [-60, -60, 300, 300, 720, 720])
    boxes = np.stack([x - 15, np.full(N, 170.0), x + 15, np.full(N, 250.0)], 1)
    return Track(PERSON, 0, boxes, np.full(N, 0.9), speeds(boxes, P, FPS), 1)


def video(tmp_path, paint):
    path = tmp_path / "clip.avi"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (640, 400))
    noise = np.random.default_rng(0).integers(-4, 5, (400, 640, 1))
    walker = person()
    for f in range(N):
        img = np.clip(np.full((400, 640, 3), 170) + noise, 0, 255).astype(np.uint8)
        paint(img, f)
        x0, y0, x1, y1 = walker.box(f).astype(int)
        cv2.rectangle(img, (x0, y0), (x1, y1), (40, 40, 40), -1)
        out.write(img)
    out.release()
    return path, walker


def flags(tmp_path, paint, people=True):
    path, walker = video(tmp_path, paint)
    empty = [np.zeros((0, 6))] * N
    return find_fod(path, empty, [walker] if people else [], AREA, CFG, P, FPS)


def cone(img, x=300, y=235):
    cv2.rectangle(img, (x - 9, y - 12), (x + 9, y + 12), (40, 80, 230), -1)


def test_object_left_behind_is_flagged_once(tmp_path):
    (i,) = flags(tmp_path, lambda img, f: cone(img) if f > 105 else None)
    assert i.title == "Possible FOD, check this"
    assert abs((i.region[0] + i.region[2]) / 2 - 300) < 8 and i.start > 130


def test_object_there_from_the_start_is_not_flagged(tmp_path):
    assert flags(tmp_path, lambda img, f: cone(img)) == []


def test_object_taken_away_is_not_flagged(tmp_path):
    assert flags(tmp_path, lambda img, f: cone(img) if f < 105 else None) == []


def test_shadow_is_not_flagged(tmp_path):
    def shade(img, f):
        if f > 105:
            img[200:260, 270:330] = (img[200:260, 270:330] * 0.6).astype(np.uint8)
    assert flags(tmp_path, shade) == []


def test_nobody_left_it_so_it_is_not_flagged(tmp_path):
    assert flags(tmp_path, lambda img, f: cone(img, 520, 120) if f > 105 else None) == []


@pytest.mark.xfail(reason="Known limit: only colour change is used, so grey debris is missed", strict=True)
def test_grey_debris(tmp_path):
    def grey(img, f):
        if f > 105:
            cv2.rectangle(img, (291, 223), (309, 247), (95, 95, 95), -1)
    assert flags(tmp_path, grey)
