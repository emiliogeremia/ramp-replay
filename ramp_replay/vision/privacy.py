"""Hides heads and number plates before any picture is saved.

There is no face recognition here and no face is ever searched for. The top of every person box is
blurred, and the lower part of every vehicle close enough for a plate to be readable. Weak
detections count too, because a wrong blur costs nothing and a missed face does. A person the
detector does not see at all is not blurred, so exports still need a look before they are shared.
"""
from __future__ import annotations

import cv2
import numpy as np

from .detect import OBJECT, PERSON, VEHICLE

READABLE_PX = 90                  # a plate is about a fifth of a vehicle's width, and unreadable under about 18 px


def _smear(frame, x0, y0, x1, y1):
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = max(int(x0), 0), max(int(y0), 0), min(int(np.ceil(x1)), w), min(int(np.ceil(y1)), h)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    patch = frame[y0:y1, x0:x1]
    small = cv2.resize(patch, (max(1, min(4, (x1 - x0) // 6)), max(1, min(3, (y1 - y0) // 6))), interpolation=cv2.INTER_AREA)
    frame[y0:y1, x0:x1] = cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)


def regions(rows, tracks=()):
    """The parts of the picture to blur, as x0, y0, x1, y1. rows: raw detections including weak ones."""
    boxes = [(r[:4], int(r[5])) for r in rows] + [(t.box, {"person": PERSON, "vehicle": VEHICLE, "object": OBJECT}.get(t.cls)) for t in tracks]
    for (x0, y0, x1, y1), cls in boxes:
        w, h = x1 - x0, y1 - y0
        if cls == PERSON or (cls == OBJECT and h > w):        # an unnamed upright shape may be a person
            yield x0 - .05 * w, y0 - .05 * h, x1 + .05 * w, y0 + .24 * h
        elif cls in (VEHICLE, OBJECT) and w > READABLE_PX:
            yield x0 + .05 * w, y0 + .55 * h, x1 - .05 * w, y0 + .92 * h


def redact(frame, areas):
    """Returns a copy of the picture with those parts blurred."""
    out = frame.copy()
    for area in areas:
        _smear(out, *area)
    return out
