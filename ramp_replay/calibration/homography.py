"""Picture to pavement, with the error carried along.

Four or more points with a known pixel and a known place on flat pavement give a homography.
Clicks and tape measures are both a little wrong, so the fit also returns a covariance. Every
distance computed from it gets a one-sigma error. The model assumes flat pavement and a lens
without strong distortion, and the leave-one-out error is how you find out if that is false.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


class CalibrationError(ValueError):
    pass


def _normaliser(p):
    c, s = p.mean(0), np.sqrt(2) / max(np.linalg.norm(p - p.mean(0), axis=1).mean(), 1e-9)
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])


def _apply(h, p):
    q = np.column_stack([p, np.ones(len(p))]) @ h.T
    return q[:, :2] / q[:, 2:]


def _dlt(src, dst):
    ta, tb = _normaliser(src), _normaliser(dst)
    a, b = _apply(ta, src), _apply(tb, dst)
    rows = []
    for (x, y), (u, v) in zip(a, b):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y, -u], [0, 0, 0, x, y, 1, -v * x, -v * y, -v]]
    _, s, vt = np.linalg.svd(np.array(rows))
    if s[7] / s[0] < 1e-7:
        raise CalibrationError("the points do not pin down the pavement. Spread them out and avoid three in a line")
    h = np.linalg.inv(tb) @ vt[-1].reshape(3, 3) @ ta
    return h / h[2, 2]


def _jac_params(h, p):
    """d(u, v) / d(h0..h7) for ground points p, shape (n, 2, 8)."""
    x, y = p[:, 0], p[:, 1]
    w = h[2, 0] * x + h[2, 1] * y + 1
    uv, z, o = _apply(h, p), np.zeros_like(x), np.ones_like(x)
    top = np.stack([x, y, o, z, z, z, -uv[:, 0] * x, -uv[:, 0] * y], 1)
    low = np.stack([z, z, z, x, y, o, -uv[:, 1] * x, -uv[:, 1] * y], 1)
    return np.stack([top, low], 1) / w[:, None, None]


def _jac_ground(h, p):
    """d(u, v) / d(x, y) at ground points p, shape (n, 2, 2)."""
    w = h[2, 0] * p[:, 0] + h[2, 1] * p[:, 1] + 1
    uv = _apply(h, p)
    return (h[None, :2, :2] - uv[:, :, None] * h[None, 2:3, :2]) / w[:, None, None]


def _solve(ground, image, sigma_px, sigma_m):
    """Weighted least squares on pixel residuals, tape error folded into the weights."""
    h = _dlt(ground, image)
    lam = 1e-3
    cost_of = lambda m, w: float(np.einsum("ni,nij,nj->", image - _apply(m, ground), w, image - _apply(m, ground)))
    for _ in range(60):
        g = _jac_ground(h, ground)
        weight = np.linalg.inv(np.eye(2) * sigma_px ** 2 + sigma_m ** 2 * g @ g.transpose(0, 2, 1))
        j, r = _jac_params(h, ground), image - _apply(h, ground)
        a, b = np.einsum("nia,nij,njb->ab", j, weight, j), np.einsum("nia,nij,nj->a", j, weight, r)
        d = 1 / np.sqrt(np.diag(a))
        step = d * np.linalg.solve(a * np.outer(d, d) + lam * np.eye(8), b * d)
        trial = (h.ravel()[:8] + step).tolist() + [1.0]
        trial = np.array(trial).reshape(3, 3)
        if cost_of(trial, weight) <= cost_of(h, weight):
            h, lam = trial, lam / 5
            if np.abs(step * np.sqrt(np.diag(a))).max() < 1e-6:
                break
        else:
            lam *= 8
    d = 1 / np.sqrt(np.diag(a))
    return h, np.outer(d, d) * np.linalg.inv(a * np.outer(d, d))


@dataclass
class Calibration:
    h: np.ndarray                 # ground metres to pixels
    cov: np.ndarray               # 8x8 covariance of h's first eight numbers
    image: np.ndarray             # the points it was fitted on
    ground: np.ndarray
    sigma_px: float = 2.0         # how well the contact point of an object is seen
    loo_m: list = field(default_factory=list)
    size: tuple = (1920, 1080)
    note: str = ""

    @property
    def inverse(self):
        return np.linalg.inv(self.h)

    def to_ground(self, pixels):
        """Pixels (n, 2) to metres (n, 2). Points above the horizon come back as nan."""
        p = np.atleast_2d(np.asarray(pixels, float))
        q = np.column_stack([p, np.ones(len(p))]) @ self.inverse.T
        out = q[:, :2] / np.where(np.abs(q[:, 2:]) < 1e-12, np.nan, q[:, 2:])
        ahead = (out @ self.h[2, :2] + 1) * self._side() > 0
        out[~ahead] = np.nan
        return out

    def _side(self):
        return np.sign(np.median(self.ground @ self.h[2, :2] + 1))

    def to_image(self, metres):
        return _apply(self.h, np.atleast_2d(np.asarray(metres, float)))

    def covariance(self, metres, sigma_px=None):
        """2x2 position covariance at each ground point: pixel error plus calibration error."""
        p = np.atleast_2d(np.asarray(metres, float))
        inv = np.linalg.inv(_jac_ground(self.h, p))
        jp = _jac_params(self.h, p)
        pixel = np.eye(2) * (self.sigma_px if sigma_px is None else sigma_px) ** 2 + jp @ self.cov @ jp.transpose(0, 2, 1)
        return inv @ pixel @ inv.transpose(0, 2, 1)

    def distance(self, a, b):
        """Distance between two ground points and its one-sigma error.

        The calibration error is shared by both points, so nearby points partly cancel it.
        """
        p = np.array([a, b], float)
        d = p[0] - p[1]
        gap = float(np.hypot(*d))
        unit = d / gap if gap > 1e-6 else np.array([0.0, 1.0])
        inv, jp = np.linalg.inv(_jac_ground(self.h, p)), _jac_params(self.h, p)
        shared = unit @ (inv[0] @ jp[0] - inv[1] @ jp[1])
        own = sum(float(np.sum((unit @ m) ** 2)) for m in inv) * self.sigma_px ** 2
        return gap, float(np.sqrt(own + shared @ self.cov @ shared))

    def pixels_per_metre(self, metres):
        """Picture scale sideways and along the ground away from the camera, at each point."""
        s = np.linalg.svd(_jac_ground(self.h, np.atleast_2d(np.asarray(metres, float))), compute_uv=False)
        return s[:, 0], s[:, 1]

    def quality(self):
        r = np.linalg.norm(self.to_image(self.ground) - self.image, axis=1)
        m = np.linalg.norm(self.to_ground(self.image) - self.ground, axis=1)
        return dict(points=len(self.image), residual_px_rms=float(np.sqrt((r ** 2).mean())), residual_px_max=float(r.max()),
                    residual_m_rms=float(np.sqrt((m ** 2).mean())), leave_one_out_m=[round(float(v), 3) for v in self.loo_m],
                    leave_one_out_rms_m=float(np.sqrt(np.mean(np.square(self.loo_m)))) if self.loo_m else None)

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(dict(
            format=1, size=list(self.size), h=self.h.tolist(), cov=self.cov.tolist(), sigma_px=self.sigma_px, note=self.note,
            points=[dict(image=i, ground=g) for i, g in zip(self.image.tolist(), self.ground.tolist())], loo_m=list(map(float, self.loo_m)),
            quality=self.quality()), indent=1))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        if d.get("format") != 1:
            raise CalibrationError(f"{path}: unknown calibration format")
        return cls(np.array(d["h"]), np.array(d["cov"]), np.array([p["image"] for p in d["points"]], float),
                   np.array([p["ground"] for p in d["points"]], float), d["sigma_px"], d["loo_m"], tuple(d["size"]), d.get("note", ""))


def fit(image, ground, size=(1920, 1080), click_px=1.5, tape_m=0.03, sigma_px=2.0, note=""):
    """Fit from matching points. click_px and tape_m are how wrong each click and each taped spot may be."""
    image, ground = np.asarray(image, float).reshape(-1, 2), np.asarray(ground, float).reshape(-1, 2)
    if len(image) != len(ground):
        raise CalibrationError("each picture point needs one pavement point")
    if len(image) < 4:
        raise CalibrationError(f"need at least 4 points, got {len(image)}")
    h, cov = _solve(ground, image, click_px, tape_m)
    if len(image) > 4:            # with spare points, a bad fit must widen the error bars
        r = image - _apply(h, ground)
        g = _jac_ground(h, ground)
        w = np.linalg.inv(np.eye(2) * click_px ** 2 + tape_m ** 2 * g @ g.transpose(0, 2, 1))
        cov = cov * max(1.0, float(np.einsum("ni,nij,nj->", r, w, r)) / (2 * len(image) - 8))
    loo = []
    if len(image) > 4:
        for k in range(len(image)):
            keep = np.arange(len(image)) != k
            try:
                other = Calibration(*_solve(ground[keep], image[keep], click_px, tape_m), image[keep], ground[keep])
                loo.append(float(np.linalg.norm(other.to_ground(image[k:k + 1])[0] - ground[k])))
            except (CalibrationError, np.linalg.LinAlgError):
                loo.append(float("nan"))
    if np.isnan(loo).any():
        raise CalibrationError("without one of the points the rest no longer pin down the pavement. Add a point away from the others")
    return Calibration(h, cov, image, ground, sigma_px, loo, tuple(size), note)
