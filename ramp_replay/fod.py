"""Possible FOD: something small that was not there, now sits still, after someone left.

This is background comparison, not object recognition. It cannot name what it found, and
it only looks at pavement it saw clearly at the start of the video.
"""
from __future__ import annotations

import cv2
import numpy as np

from .detect import AIRCRAFT
from .events import Incident


def _cover(shape, boxes, pad):
    mask = np.zeros(shape, np.uint8)
    for b in boxes:
        cv2.rectangle(mask, (int(b[0] - pad), int(b[1] - pad)), (int(b[2] + pad), int(b[3] + pad)), 255, -1)
    return mask > 0


def find_fod(video, raw_detections, tracks, polygons, cfg, perspective, fps):
    if not polygons:
        return []
    cap = cv2.VideoCapture(str(video))
    points = np.concatenate([np.array(p) for p in polygons])
    x0, y0 = np.maximum(points.min(0), 0)
    x1, y1 = points.max(0)
    shape = (int(y1 - y0), int(x1 - x0))
    pavement = np.zeros(shape, np.uint8)
    for p in polygons:
        cv2.fillPoly(pavement, [np.array(p) - (x0, y0)], 255)
    pavement = pavement > 0
    offset = np.array([x0, y0, x0, y0])

    def view(frame):
        lab = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).astype(np.float32)
        return cv2.GaussianBlur(lab, (0, 0), 1.0)

    def covered(f):
        boxes = [r[:4] - offset for r in raw_detections[f] if r[4] >= cfg["cover_confidence"]]
        boxes += [t.box(f) - offset for t in tracks if t.has(f)]
        return _cover(shape, boxes, cfg["cover_padding_px"])

    # What the clear pavement looked like at the start. Pixels never seen clear stay unknown.
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n_ref = round(cfg["reference_s"] * fps)
    stack = []
    for f in range(n_ref):
        ok, frame = cap.read()
        if not ok:
            break
        if f % 4 == 0:
            v = view(frame)
            v[covered(f)] = np.nan
            stack.append(v)
    stack = np.stack(stack)
    seen = (~np.isnan(stack[..., 0])).mean(0)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reference = np.nanmedian(stack, axis=0)
    known = (seen >= cfg["reference_seen_share"]) & pavement
    reference[~known] = 0
    del stack

    age = np.zeros(shape, np.int32)
    first = np.zeros(shape, np.int32)
    memory = reference.copy()
    need = round(cfg["still_s"] * fps)
    clear_need = round(cfg["clear_s"] * fps)
    found = []
    for f in range(n_ref, count):
        ok, frame = cap.read()
        if not ok:
            break
        now = view(frame)
        hidden = covered(f)
        change = now - reference
        colour = np.hypot(change[..., 1], change[..., 2])
        # Colour change only. A shadow or a cloud changes brightness, not colour, and would
        # otherwise be flagged every time an aircraft parks. The cost: grey objects are missed.
        different = (colour > cfg["min_colour_change"]) & known
        steady = np.abs(now - memory).max(-1) < cfg["steady_tolerance"]
        fresh = different & ~hidden & (~steady | (age == 0))
        grow = different & ~hidden & steady & (age > 0)
        first[fresh] = f
        age[fresh] = 1
        memory[fresh] = now[fresh]
        age[grow] += 1
        age[~different & ~hidden] = 0

        if f % 3:
            continue
        ripe = ((age >= need) & different & ~hidden).astype(np.uint8)
        ripe = cv2.morphologyEx(ripe, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, _, stats, centres = cv2.connectedComponentsWithStats(ripe, connectivity=8)
        for k in range(1, n):
            x, y, w, h, area = stats[k]
            unit = float(perspective.height(y + h + y0))
            if not cfg["min_size"] <= max(w, h) / unit <= cfg["max_size"] or area < cfg["min_area_px"]:
                continue
            if max(w, h) / min(w, h) > cfg["max_elongation"]:
                continue          # long and thin is a painted line in changing light
            if area / (w * h) < cfg["min_fill"]:
                continue
            if not _added(now, reference, ripe, (x, y, w, h)):
                continue          # something was taken away, not left behind
            cx, cy = centres[k] + (x0, y0)
            box = (x + x0, y + y0, x + w + x0, y + h + y0)
            near = cfg["leave_radius"] * unit
            if any(np.hypot(cx - g[0], cy - g[1]) < cfg["same_spot"] * unit for g in (q["at"] for q in found)):
                continue
            appeared = int(np.median(first[y:y + h, x:x + w][ripe[y:y + h, x:x + w] > 0]))
            owner = _owner(tracks, cx, cy, appeared, near, fps, cfg)
            if owner is None or _someone_near(tracks, cx, cy, f, near, clear_need):
                continue
            found.append(dict(at=(cx, cy), box=box, seen=f, appeared=appeared, owner=owner))

    # Follow each flag until the object is gone or hidden for good.
    out = []
    for q in found:
        out.append(Incident(
            "fod", "Possible FOD, check this", q["seen"], count - 1, [q["owner"]], key_frame=q["seen"],
            region=q["box"], extra={"appeared": q["appeared"]},
            note=f"First seen at {q['appeared'] / fps:.1f} s after {q['owner'].name} was at the spot",
        ))
    return out


def _added(now, reference, ripe, rect):
    """True when the spot now stands out from the pavement around it more than it used to."""
    x, y, w, h = rect
    m = max(w, h)
    Y0, Y1, X0, X1 = max(0, y - m), y + h + m, max(0, x - m), x + w + m
    spot = ripe[Y0:Y1, X0:X1] > 0
    ring = ~cv2.dilate(spot.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)

    def contrast(img):
        patch = img[Y0:Y1, X0:X1, 1:]
        return np.linalg.norm(patch[spot].mean(0) - np.median(patch[ring], axis=0))

    return contrast(now) > contrast(reference)


def _feet(t, f):
    b = t.box(f)
    return (b[0] + b[2]) / 2, b[3], (b[2] - b[0]) / 2


def _owner(tracks, x, y, appeared, near, fps, cfg):
    best = None
    for t in tracks:
        if t.cls == AIRCRAFT:
            continue
        for f in range(max(t.start, appeared - round(cfg["owner_before_s"] * fps)), min(t.end, appeared + round(cfg["owner_after_s"] * fps)) + 1):
            fx, fy, half = _feet(t, f)
            d = np.hypot(max(0, abs(fx - x) - half), fy - y)
            if d < near and (best is None or d < best[0]):
                best = (d, t)
    return best[1] if best else None


def _someone_near(tracks, x, y, f, near, window):
    for t in tracks:
        if t.cls == AIRCRAFT:
            continue
        for g in range(max(t.start, f - window), min(t.end, f) + 1):
            fx, fy, half = _feet(t, g)
            if np.hypot(max(0, abs(fx - x) - half), fy - y) < near:
                return True
    return False
