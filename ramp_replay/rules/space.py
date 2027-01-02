"""Where distances come from. Metres with an error bar on a calibrated camera, a rough ratio otherwise.

`PictureSpace` exists so an uncalibrated camera can still raise a hand. Its unit is the height of a
standing person at that depth. It is never shown as a distance.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.geom import inside, polygon_gap


@dataclass
class Gap:
    value: float
    sigma: float                  # nan when there is no honest error bar
    a: tuple                      # closest points, in the space's own units
    b: tuple

    def chance_within(self, limit):
        """Probability that the true gap is under the limit, given the error bar."""
        if not np.isfinite(self.sigma):
            return 1.0 if self.value <= limit else 0.0
        from math import erf
        return .5 * (1 + erf((limit - self.value) / max(self.sigma, 1e-6) / 2 ** .5))


class GroundSpace:
    unit, measured = "m", True

    def __init__(self, calibration):
        self.cal = calibration

    def point(self, tr):
        return tr.pos

    def has(self, tr):
        return tr.pos is not None

    def gap(self, a, b):
        best = min((polygon_gap(p, q) for p in a.shape() for q in b.shape()), key=lambda g: g[0])
        return Gap(best[0], self.sigma(a, b), tuple(map(float, best[1])), tuple(map(float, best[2])))

    def gap_to_point(self, a, point, sigma=0.0):
        best = min((polygon_gap(p, [point]) for p in a.shape()), key=lambda g: g[0])
        return Gap(best[0], float(np.hypot(a.sigma, sigma)), tuple(map(float, best[1])), tuple(map(float, point)))

    def sigma(self, a, b):
        d = a.pos - b.pos
        u = d / max(np.hypot(*d), 1e-6)
        return float(np.sqrt(u @ (a.cov + b.cov) @ u))

    def in_zone(self, tr, polygon):
        return inside(polygon, *tr.pos)


class PictureSpace:
    unit, measured = "person-heights", False
    SMALLEST = 46                 # a person shorter than this in the picture is too far away to judge gaps
    DEPTH = 2.5                   # one pixel up the picture covers more ground than one sideways
    STRIP = dict(aircraft=(.15, .12), vehicle=(.30, 0), person=(.15, 0), object=(.30, 0))

    def __init__(self, perspective):
        (y0, h0), (y1, h1) = perspective
        self.slope, self.y0, self.h0, self.low = (h1 - h0) / (y1 - y0), y0, h0, min(h0, h1) * .6

    def height(self, row):
        return max(self.h0 + self.slope * (row - self.y0), self.low)

    def point(self, tr):
        return np.array([(tr.box[0] + tr.box[2]) / 2, tr.box[3]])

    def has(self, tr):
        return True

    def _strip(self, tr):
        (up, inset), b = self.STRIP[tr.cls], tr.box
        w, h = b[2] - b[0], b[3] - b[1]
        return b[0] + w * inset, b[3] - h * up, b[2] - w * inset, b[3]

    def gap(self, a, b):
        p, q = self._strip(a), self._strip(b)
        pa, pb = np.zeros(2), np.zeros(2)
        for k in (0, 1):
            lo, hi = max(p[k], q[k]), min(p[k + 2], q[k + 2])
            if lo <= hi:
                pa[k] = pb[k] = (lo + hi) / 2
            elif p[k + 2] < q[k]:
                pa[k], pb[k] = p[k + 2], q[k]
            else:
                pa[k], pb[k] = p[k], q[k + 2]
        d, unit = np.abs(pa - pb) * (1, self.DEPTH), self.height((p[3] + q[3]) / 2)
        return Gap(float(np.hypot(*d) / unit) if unit >= self.SMALLEST else float("inf"), float("nan"), tuple(map(float, pa)), tuple(map(float, pb)))

    def in_zone(self, tr, polygon):
        return inside(polygon, *self.point(tr))
