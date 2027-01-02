"""Finds where an object really stands by fitting a simple solid to its box.

The bottom edge of a box is not the middle of a vehicle, and the wing of an aircraft is not on
the ground. So each class gets a few 3D points. The fit moves and turns them on the pavement
until their picture matches the box. Edges cut off by the frame are left out.
"""
from __future__ import annotations

import numpy as np

from ..adsb.airframes import airframe
from ..core.geom import rectangle

VEHICLE_SIZES = ((3.2, 1.6, 1.9), (5.4, 1.9, 1.8), (7.0, 2.1, 2.6), (10.0, 2.5, 3.4))


AIRCRAFT_SIZES = ((8.3, 11.0, 2.7), (13.0, 16.5, 4.4), (31.0, 28.0, 9.5))


def solid(length, width, height):
    """A vehicle: a body that hangs clear of the ground, on four wheels set in from its corners.

    A body drawn down to the pavement puts every truck a metre or two too far away.
    """
    body = [(i * length / 2, j * width / 2, k * height) for i in (-1, 1) for j in (-1, 1) for k in (.17, 1)]
    return np.array(body + [(i * .36 * length, j * width / 2, 0) for i in (-1, 1) for j in (-1, 1)], float)


def aircraft(length, span, tail):
    """Nose along +x with the origin near the main wheels, which is where the centre of weight sits."""
    nose, back, k = .41 * length, -.54 * length, length / 8.3
    p = [(nose, 0, z * k) for z in (.3, 1.15, 2.0)] + [(back, 0, 1.4 * k), (back, 0, tail), (.29 * length, 0, 0), (-.02 * length, 1.3 * k, 0), (-.02 * length, -1.3 * k, 0)]
    p += [(x * k, s * span / 2, z * k) for x in (.25, 1.45) for s in (-1, 1) for z in (1.3, 2.2)] + [(-.47 * length, s * .155 * span, 1.5 * k) for s in (-1, 1)]
    return np.array(p)


def _boxes(pose, points, xy, heading):
    """Predicted boxes for (..., 2) positions and (...) headings. Returns (..., 4)."""
    c, s = np.cos(heading)[..., None], np.sin(heading)[..., None]
    x = xy[..., :1] + points[:, 0] * c - points[:, 1] * s
    y = xy[..., 1:] + points[:, 0] * s + points[:, 1] * c
    uv = pose.project(np.stack([x, y, np.broadcast_to(points[:, 2], x.shape)], -1))
    return np.concatenate([uv.min(-2), uv.max(-2)], -1)


def cut_edges(box, size, margin=3):
    """1 for a usable edge, 0 for one that touches the frame."""
    w, h = size
    return np.array([box[0] > margin, box[1] > margin, box[2] < w - 1 - margin, box[3] < h - 1 - margin], float)


def place(pose, box, points, headings, guess, steps=5):
    """Best pavement position for each heading. Returns positions (n, 2) and misfit as a share of box size (n,)."""
    box, headings = np.asarray(box, float), np.atleast_1d(np.asarray(headings, float))
    weight = cut_edges(box, pose.size)
    xy = np.tile(np.asarray(guess, float), (len(headings), 1))
    e = .05
    for _ in range(steps):
        base = _boxes(pose, points, xy, headings)
        jx = (_boxes(pose, points, xy + (e, 0), headings) - base) / e * weight
        jy = (_boxes(pose, points, xy + (0, e), headings) - base) / e * weight
        r = (box - base) * weight
        a, b, d = (jx * jx).sum(-1) + 1e-6, (jx * jy).sum(-1), (jy * jy).sum(-1) + 1e-6
        u, v = (jx * r).sum(-1), (jy * r).sum(-1)
        det = np.maximum(a * d - b * b, 1e-9)
        step = np.clip(np.stack([(d * u - b * v) / det, (a * v - b * u) / det], -1), -4, 4)
        xy = xy + step
        if np.abs(step).max() < .005:
            break
    r = (box - _boxes(pose, points, xy, headings)) * weight
    scale = np.array([box[2] - box[0], box[3] - box[1]] * 2) * .5 + 6
    return xy, np.sqrt(((r / scale) ** 2).sum(-1) / max(weight.sum(), 1))


def footprint(cls, xy, heading, dims):
    """Ground shape used for clearances: a list of polygons in metres."""
    if cls == "person":
        return [rectangle(xy, 0.0, .5, .5)]
    if cls == "aircraft":
        length, span = dims[:2]
        f = np.array([np.cos(heading), np.sin(heading)])
        return [rectangle(xy - .065 * length * f, heading, .95 * length, .14 * length), rectangle(xy + .09 * length * f, heading, .18 * length, span)]
    return [rectangle(xy, heading, dims[0], dims[1])]


def default_dims(cls, type_code=None):
    return airframe(type_code)[:3] if cls == "aircraft" else VEHICLE_SIZES[1] if cls in ("vehicle", "object") else (.5, .5, 1.75)


def points_for(cls, dims):
    return aircraft(*dims[:3]) if cls == "aircraft" else solid(*dims)
