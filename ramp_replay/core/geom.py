"""Plane geometry on polygons and points. Units are whatever the caller uses."""
from __future__ import annotations

import numpy as np


def inside(poly, x, y):
    result, j = False, len(poly) - 1
    for i in range(len(poly)):
        (xi, yi), (xj, yj) = poly[i], poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            result = not result
        j = i
    return result


def area(poly):
    p = np.asarray(poly, float)
    x, y = p[:, 0], p[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return float(inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter))


def iou_matrix(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    low, high = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(high - low, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    size = lambda q: (q[:, 2] - q[:, 0]) * (q[:, 3] - q[:, 1])
    return inter / np.maximum(size(a)[:, None] + size(b)[None] - inter, 1e-9)


def share_inside(a, b):
    """Share of box a that lies inside box b."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0) / max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)


def _to_edges(points, poly):
    """Nearest point on every edge of poly for every point. Returns distances (n, m) and the spots (n, m, 2)."""
    a, d = poly, np.roll(poly, -1, 0) - poly
    t = np.clip(((points[:, None] - a) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-12), 0, 1)
    spot = a + t[..., None] * d
    return np.sqrt(((points[:, None] - spot) ** 2).sum(-1)), spot


def _crossing(a, b):
    """A point where the outlines cross, or None."""
    r, s = np.roll(a, -1, 0) - a, np.roll(b, -1, 0) - b
    den = r[:, None, 0] * s[None, :, 1] - r[:, None, 1] * s[None, :, 0]
    q = b[None] - a[:, None]
    flat = np.abs(den) < 1e-12
    den = np.where(flat, 1.0, den)
    t, u = (q[..., 0] * s[None, :, 1] - q[..., 1] * s[None, :, 0]) / den, (q[..., 0] * r[:, None, 1] - q[..., 1] * r[:, None, 0]) / den
    hit = np.argwhere(~flat & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1))
    return None if not len(hit) else a[hit[0][0]] + t[tuple(hit[0])] * r[hit[0][0]]


def polygon_gap(a, b):
    """Shortest distance between two polygons and the two closest points. 0 when they touch."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(b) > 2 and inside(b, *a[0]):
        return 0.0, a[0], a[0]
    if len(a) > 2 and inside(a, *b[0]):
        return 0.0, b[0], b[0]
    hit = _crossing(a, b) if len(a) > 1 and len(b) > 1 else None
    if hit is not None:
        return 0.0, hit, hit
    (d1, s1), (d2, s2) = _to_edges(a, b), _to_edges(b, a)
    if d1.min() <= d2.min():
        i, j = np.unravel_index(d1.argmin(), d1.shape)
        return float(d1[i, j]), a[i], s1[i, j]
    i, j = np.unravel_index(d2.argmin(), d2.shape)
    return float(d2[i, j]), s2[i, j], b[i]


def rectangle(centre, heading, length, width):
    """Corners of a rectangle whose long side points along `heading` (radians from +x)."""
    c, s = np.cos(heading), np.sin(heading)
    corners = np.array([(length / 2, width / 2), (-length / 2, width / 2), (-length / 2, -width / 2), (length / 2, -width / 2)])
    return corners @ np.array([[c, s], [-s, c]]) + np.asarray(centre, float)
