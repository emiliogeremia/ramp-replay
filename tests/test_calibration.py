import cv2
import numpy as np
import pytest

from ramp_replay.calibration import Calibration, CalibrationError, fit
from ramp_replay.calibration.guard import CameraGuard
from ramp_replay.core.camera import PinholeCamera

CAM = PinholeCamera((0, -6, 8), (0, 27, 0), 62)
GROUND = np.array([(-12, 16), (12, 15), (-15, 45), (14, 46), (0, 30), (6, 22)], float)


def pixels(g):
    return CAM.project(np.column_stack([g, np.zeros(len(g))]))[0]


def test_homography_matches_projection():
    h = CAM.ground_homography()
    q = np.column_stack([GROUND, np.ones(6)]) @ h.T
    assert np.allclose(q[:, :2] / q[:, 2:], pixels(GROUND), atol=1e-6)


def test_perfect_points_recover_the_ground():
    c = fit(pixels(GROUND), GROUND)
    test = np.array([(-8, 20), (9, 38.0)])
    assert np.allclose(c.to_ground(pixels(test)), test, atol=1e-4)
    assert c.quality()["residual_px_rms"] < 1e-4


def test_four_points_is_the_minimum():
    fit(pixels(GROUND[:4]), GROUND[:4])
    with pytest.raises(CalibrationError, match="at least 4"):
        fit(pixels(GROUND[:3]), GROUND[:3])


def test_points_in_a_line_are_refused():
    line = np.array([(0, 10), (0, 20), (0, 30), (0, 40.0)])
    with pytest.raises(CalibrationError):
        fit(pixels(line), line)


def test_error_bars_are_honest():
    """Over many noisy calibrations, about 68% of true distances fall within one sigma."""
    rng, hits, n = np.random.default_rng(1), 0, 300
    a, b = np.array([-5, 24.0]), np.array([4, 33.0])
    true = np.hypot(*(a - b))
    for _ in range(n):
        c = fit(pixels(GROUND + rng.normal(0, .03, GROUND.shape)) + rng.normal(0, 1.5, (6, 2)), GROUND)
        seen = c.to_ground(pixels(np.array([a, b])) + rng.normal(0, 2.0, (2, 2)))
        d, s = c.distance(*seen)
        hits += abs(d - true) <= s
    assert .58 < hits / n < .82


def test_error_grows_with_range_and_above_horizon_is_nan():
    c = fit(pixels(GROUND), GROUND)
    near, far = c.covariance([(0, 15), (0, 80)])
    assert far[1, 1] > 20 * near[1, 1]
    assert np.isnan(c.to_ground([(960, 10)])).all()


def test_wrong_tape_measurement_shows_up():
    bad = GROUND.copy()
    bad[4] += (0, 3)
    c = fit(pixels(GROUND), bad)
    assert c.quality()["leave_one_out_rms_m"] > 1.0


def test_save_and_load(tmp_path):
    c = fit(pixels(GROUND), GROUND, note="test")
    c.save(tmp_path / "c.json")
    d = Calibration.load(tmp_path / "c.json")
    assert np.allclose(c.h, d.h) and d.note == "test"


def scene(shift=0):
    rng = np.random.default_rng(0)
    img = np.full((1080, 1960, 3), 120, np.uint8)
    for _ in range(260):
        x, y = rng.integers(0, 1900), rng.integers(0, 1040)
        cv2.rectangle(img, (int(x), int(y)), (int(x + rng.integers(12, 60)), int(y + rng.integers(12, 50))), tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
    return img[:, shift:shift + 1920]


def test_guard_sees_a_knocked_camera():
    g = CameraGuard(scene())
    assert g.check(scene(), 0).state == "ok"
    h = g.check(scene(24), 1)
    assert h.state == "moved" and abs(h.shift_px - 24) < 6 and not h.trusted


def test_guard_sees_frozen_dark_and_covered():
    g = CameraGuard(scene(), frozen_s=5)
    assert [g.check(scene(), t).state for t in (1, 3, 7)] == ["ok", "ok", "frozen"]
    assert g.check(np.zeros((1080, 1920, 3), np.uint8), 8).state == "dark"
    assert g.check(np.full((1080, 1920, 3), 90, np.uint8), 9).state == "covered"
