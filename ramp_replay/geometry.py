"""Image-space ground geometry. Nothing here is a real-world measurement."""
from __future__ import annotations

import numpy as np

from .detect import CLASS_NAMES
from .track import inside


def footprint(box, cls, cfg):
    """The strip of a box that roughly touches the ground."""
    shape = cfg["footprint"][CLASS_NAMES[cls].lower()]
    w, h = box[2] - box[0], box[3] - box[1]
    return np.array([
        box[0] + w * shape["side_inset"], box[3] - h * shape["height_share"],
        box[2] - w * shape["side_inset"], box[3],
    ])


def closest_points(a, b):
    """Closest points of two rectangles. When they overlap on an axis, use the shared middle."""
    pa, pb = np.zeros(2), np.zeros(2)
    for k in (0, 1):
        lo, hi = max(a[k], b[k]), min(a[k + 2], b[k + 2])
        if lo <= hi:
            pa[k] = pb[k] = (lo + hi) / 2
        elif a[k + 2] < b[k]:
            pa[k], pb[k] = a[k + 2], b[k]
        else:
            pa[k], pb[k] = a[k], b[k + 2]
    return pa, pb


def ground_gap(box_a, cls_a, box_b, cls_b, cfg, perspective):
    """Gap between two footprints in person-heights, and the two closest points."""
    a, b = footprint(box_a, cls_a, cfg), footprint(box_b, cls_b, cfg)
    pa, pb = closest_points(a, b)
    d = np.abs(pa - pb) * (1, cfg["depth_weight"])
    return float(np.hypot(*d) / perspective.height((a[3] + b[3]) / 2)), pa, pb


def in_zone(box, polygon):
    """An object is in a zone when the middle of its ground edge is."""
    return inside(polygon, (box[0] + box[2]) / 2, box[3])
