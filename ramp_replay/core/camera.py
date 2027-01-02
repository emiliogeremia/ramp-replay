"""Pinhole camera. World frame: x right, y away from the camera, z up, in metres. The pavement is z = 0."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PinholeCamera:
    position: tuple
    target: tuple
    hfov_deg: float
    width: int = 1920
    height: int = 1080

    @property
    def focal(self):
        return self.width / 2 / np.tan(np.radians(self.hfov_deg) / 2)

    def rotation(self):
        """Rows are the camera's right, down and forward axes in world coordinates."""
        p, t = np.array(self.position, float), np.array(self.target, float)
        forward = (t - p) / np.linalg.norm(t - p)
        right = np.cross(forward, (0, 0, 1.0))
        right /= np.linalg.norm(right)
        return np.stack([right, np.cross(forward, right), forward])

    def project(self, points):
        """World points (n, 3) to pixels (n, 2) and depth (n,). Depth <= 0 is behind the camera."""
        q = (np.atleast_2d(np.asarray(points, float)) - self.position) @ self.rotation().T
        z = np.where(np.abs(q[:, 2]) < 1e-9, 1e-9, q[:, 2])
        uv = q[:, :2] / z[:, None] * self.focal + (self.width / 2, self.height / 2)
        return uv, q[:, 2]

    def ground_homography(self):
        """3x3 matrix taking pavement metres (x, y, 1) to pixels."""
        r, p = self.rotation(), np.array(self.position, float)
        k = np.array([[self.focal, 0, self.width / 2], [0, self.focal, self.height / 2], [0, 0, 1]])
        h = k @ np.column_stack([r[:, 0], r[:, 1], -r @ p])
        return h / h[2, 2]
