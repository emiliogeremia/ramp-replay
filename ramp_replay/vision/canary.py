"""The blind-spot map: what is the smallest thing this camera could find, at each spot, right now?

It paints boxes of known size into copies of the last few frames and asks the real FOD code whether
it would have noticed. Nothing painted is ever stored as an incident. The map only covers
noticing a change. It does not test the steps that decide who left it.
"""
from __future__ import annotations

import cv2
import numpy as np

SIZES = (.03, .05, .10, .15, .20, .30, .50)
LOOKS = {"grey metal": (.55, 0, 0), "red cap": (.55, 42, 26)}      # brightness against the pavement, colour shift


def _paint(lab, origin, pose, x, y, size, look):
    """Draw a box standing on the pavement, half as tall as it is wide, with soft edges."""
    s = size / 2
    corners = pose.project(np.array([(x + i * s, y + j * s, k * s) for i in (-1, 1) for j in (-1, 1) for k in (0, 1)])) - origin
    hull = cv2.convexHull(corners.astype(np.float32))[:, 0]
    x0, y0 = np.floor(hull.min(0)).astype(int) - 2
    x1, y1 = np.ceil(hull.max(0)).astype(int) + 3
    if x0 < 0 or y0 < 0 or x1 > lab.shape[1] or y1 > lab.shape[0]:
        return None
    k = 8
    m = np.zeros(((y1 - y0) * k, (x1 - x0) * k), np.uint8)
    cv2.fillConvexPoly(m, np.round((hull - (x0, y0)) * k).astype(np.int32), 255)
    m = cv2.GaussianBlur(cv2.resize(m, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, (0, 0), .8)[..., None]
    patch = lab[y0:y1, x0:x1]
    bright, a, b = look
    target = np.array([np.median(patch[..., 0]) * bright, 128 + a, 128 + b], np.float32)
    patch[:] = patch * (1 - m) + target * m
    return (x0 + x1) / 2, (y0 + y1) / 2


def blind_spot_map(watch, pose, zone=None, step=3.0, sizes=SIZES, looks=LOOKS):
    """Returns dict(cells=[...], sizes, looks). Each cell: x, y, range and the smallest size found per look, or None."""
    from ..core.geom import inside

    if watch.ref is None or not watch.recent or watch.cal is None:
        return None
    origin = np.array([watch.x0, watch.y0])
    h, w = watch.shape
    edge = watch.cal.to_ground([(watch.x0 + w * fx, watch.y0 + h * fy) for fx in (0, .5, 1) for fy in (.02, .5, 1)])
    edge = edge[np.isfinite(edge).all(1)]
    lo, hi = edge.min(0), np.minimum(edge.max(0), edge.min(0) + 120)
    cells = []
    for y in np.arange(lo[1] + step / 2, hi[1], step):
        for x in np.arange(lo[0] + step / 2, hi[0], step):
            u, v = np.round(pose.project((x, y, 0)) - origin).astype(int)
            if 0 <= u < w and 0 <= v < h and watch.pavement[v, u] and (zone is None or inside(zone, x, y)):
                covered = all(hid[v, u] for _, hid in watch.recent)
                cells.append(dict(x=round(float(x), 2), y=round(float(y), 2), range=round(float(np.hypot(*((x, y) - pose.position[:2]))), 1), covered=bool(covered), found={}))
    for lab, hidden in watch.recent:                    # something already stands out here, so it cannot be tested
        mask, now = watch.change(lab, hidden)
        for bx, by, bw, bh, *_ in watch.blobs(mask, now):
            at = np.array([bx + bw / 2, by + bh / 2])
            for c in cells:
                if np.hypot(*(pose.project((c["x"], c["y"], 0)) - at)) < 12 + max(bw, bh):
                    c["covered"] = True
    for name, look in looks.items():
        for size in sizes:
            hits = np.zeros(len(cells), int)
            for lab, hidden in watch.recent:
                copy, spots = lab.copy(), {}
                for i, c in enumerate(cells):
                    if not c["covered"]:
                        spots[i] = _paint(copy, origin, pose, c["x"], c["y"], size, look)
                mask, now = watch.change(copy, hidden)
                found = [(x - origin[0] + bw / 2, y - origin[1] + bh / 2, max(bw, bh)) for x, y, bw, bh, *_ in watch.blobs(mask, now)]
                for i, at in spots.items():
                    if at and any(np.hypot(fx - at[0], fy - at[1]) < 4 + reach / 2 for fx, fy, reach in found):
                        hits[i] += 1
            for i, c in enumerate(cells):
                if hits[i] == len(watch.recent) and name not in c["found"]:
                    c["found"][name] = size
    return dict(cells=cells, sizes=list(sizes), looks=list(looks), step=step)


def summary(result, look="grey metal"):
    """Share of the pavement in plain view where each size would be noticed."""
    usable = [c for c in result["cells"] if not c["covered"]]
    return {f"{s:.2f}": round(sum(1 for c in usable if c["found"].get(look) is not None and c["found"][look] <= s) / max(len(usable), 1), 3) for s in result["sizes"]}
