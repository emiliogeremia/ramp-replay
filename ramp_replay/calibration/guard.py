"""Watches the camera itself: has it been knocked, covered, frozen or blinded?

A knocked camera silently makes every distance wrong, so the guard compares fixed texture in
the picture with the day it was calibrated. When it moves, distances are withdrawn.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

SMALL = (640, 360)


@dataclass
class Health:
    state: str                    # ok, moved, covered, frozen, dark, blurred
    shift_px: float = 0.0         # at full size
    note: str = ""

    @property
    def trusted(self):
        return self.state == "ok"


class CameraGuard:
    def __init__(self, reference, max_shift_px=6.0, frozen_s=20.0):
        self.scale = reference.shape[1] / SMALL[0]
        self.max_shift, self.frozen_s = max_shift_px, frozen_s
        self.reference = self._prepare(reference)
        self.sharp = self._sharpness(self.reference)
        self.orb = cv2.ORB_create(700, fastThreshold=8)
        self.points, self.words = self.orb.detectAndCompute(self.reference, None)
        self.last, self.same_since = None, None

    @staticmethod
    def _prepare(frame):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        return cv2.resize(g, SMALL, interpolation=cv2.INTER_AREA)

    @staticmethod
    def _sharpness(g):
        return float(cv2.Laplacian(g, cv2.CV_32F).var())

    def check(self, frame, t, hidden=()):
        """hidden: boxes of tracked objects, ignored because they are allowed to move."""
        g = self._prepare(frame)
        still = self.last is not None and np.array_equal(g, self.last)
        self.same_since = (self.same_since if still else None) or t
        self.last = g
        if still and t - self.same_since >= self.frozen_s:
            return Health("frozen", note=f"the same picture for {t - self.same_since:.0f} s")
        if g.mean() < 8:
            return Health("dark", note="the picture is black")
        if g.std() < 6:
            return Health("covered", note="almost no detail in the picture")
        if self._sharpness(g) < .12 * self.sharp:
            return Health("blurred", note="much softer than on calibration day")
        return self._shift(g, hidden)

    def _shift(self, g, hidden):
        mask = np.full(g.shape, 255, np.uint8)
        for b in hidden:
            x0, y0, x1, y1 = (int(v / self.scale) for v in b)
            mask[max(y0 - 3, 0):y1 + 3, max(x0 - 3, 0):x1 + 3] = 0
        points, words = self.orb.detectAndCompute(g, mask)
        if words is None or self.words is None or len(points) < 20:
            return Health("ok", note="too little fixed detail to check for movement")
        pairs = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(self.words, words)
        pairs = [m for m in pairs if m.distance < 48]
        if len(pairs) < 15:
            return Health("ok", note="too few matches to check for movement")
        a = np.float32([self.points[m.queryIdx].pt for m in pairs])
        b = np.float32([points[m.trainIdx].pt for m in pairs])
        m, good = cv2.estimateAffinePartial2D(a, b, ransacReprojThreshold=1.5)
        if m is None or good.sum() < 12:
            return Health("ok", note="no clear movement")
        corners = np.float32([(0, SMALL[1] * .4), (SMALL[0], SMALL[1] * .4), (0, SMALL[1]), (SMALL[0], SMALL[1])])
        shift = float(np.linalg.norm(corners @ m[:, :2].T + m[:, 2] - corners, axis=1).max() * self.scale)
        if shift > self.max_shift:
            return Health("moved", shift, f"the camera has moved about {shift:.0f} px since calibration")
        return Health("ok", shift)
