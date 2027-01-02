"""Recovers the whole camera from the pavement calibration, so things above the pavement can be placed too.

A homography plus two fair assumptions, square pixels and a lens centred on the picture, gives
focal length, height and tilt. That turns "a box this tall" into "about 2.6 m high, standing there".
"""
from __future__ import annotations

import numpy as np

from .homography import Calibration, CalibrationError


class CameraPose:
    def __init__(self, cal: Calibration):
        w, h = cal.size
        m = np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1]]) @ cal.h
        a, b = m[:, 0], m[:, 1]
        # r1 . r2 = 0 and |r1| = |r2| each give 1/f^2. Solve both together by least squares.
        lhs = np.array([a[0] * b[0] + a[1] * b[1], a[0] ** 2 + a[1] ** 2 - b[0] ** 2 - b[1] ** 2])
        rhs = -np.array([a[2] * b[2], a[2] ** 2 - b[2] ** 2])
        inv_f2 = float(lhs @ rhs / (lhs @ lhs))
        if not np.isfinite(inv_f2) or inv_f2 <= 0:
            raise CalibrationError("the points do not give a believable camera. Check for swapped points")
        self.focal = inv_f2 ** -.5
        k_inv = np.diag([1 / self.focal, 1 / self.focal, 1])
        q = k_inv @ m
        q /= (np.linalg.norm(q[:, 0]) + np.linalg.norm(q[:, 1])) / 2
        middle = np.append(cal.ground.mean(0), 1)
        if (q @ middle)[2] < 0:
            q = -q
        r = np.column_stack([q[:, 0], q[:, 1], np.cross(q[:, 0], q[:, 1])])
        u, _, vt = np.linalg.svd(r)
        self.r, self.t = u @ vt, q[:, 2]
        self.centre = np.array([w / 2, h / 2])
        self.size = (w, h)
        self.position = -self.r.T @ self.t
        if self.position[2] <= 0:
            raise CalibrationError("the camera comes out below the pavement. Check for mirrored or swapped points")

    def project(self, p):
        """World points (..., 3) to pixels (..., 2)."""
        q = np.asarray(p, float) @ self.r.T + self.t
        return q[..., :2] / np.maximum(q[..., 2:], .1) * self.focal + self.centre

    def height_at(self, ground, row):
        """Height in metres of something standing at a ground point whose top is at picture row `row`."""
        x, y = ground
        lo = self.project((x, y, 0))[1]
        per_m = lo - self.project((x, y, 1))[1]
        h = (lo - row) / max(per_m, 1e-6)
        for _ in range(4):
            r = self.project((x, y, h))[1]
            slope = (r - self.project((x, y, h + .1))[1]) / .1
            h += (r - row) / max(slope, 1e-6)
        return float(h)
