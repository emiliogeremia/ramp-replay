"""Multi-object tracking: Ultralytics ByteTrack per class, then offline clean-up.

The clean-up joins broken tracks, drops weak ones and smooths boxes. It only works on
boxes the detector returned. Frames filled in between two detections are marked with
confidence 0 so the export stays honest about them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from .detect import AIRCRAFT, CLASS_NAMES, PERSON, VEHICLE


@dataclass
class Track:
    cls: int
    start: int
    boxes: np.ndarray            # (n, 4) smoothed boxes, one per frame from `start`
    conf: np.ndarray             # (n,) detector confidence, 0 where the box was filled in
    speed: np.ndarray = None     # (n,) person-heights per second
    number: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def end(self):
        return self.start + len(self.boxes) - 1

    @property
    def name(self):
        return f"{CLASS_NAMES[self.cls]} {self.number}"

    def has(self, f):
        return self.start <= f <= self.end

    def box(self, f):
        return self.boxes[f - self.start]

    def moving(self, f, threshold):
        return self.speed[f - self.start] > threshold


class Perspective:
    """Apparent height of a standing person, in pixels, at a given row of the picture."""

    def __init__(self, points):
        (y0, h0), (y1, h1) = points
        self.slope = (h1 - h0) / (y1 - y0)
        self.y0, self.h0, self.low = y0, h0, min(h0, h1) * 0.6

    def height(self, y):
        return np.maximum(self.h0 + self.slope * (np.asarray(y, float) - self.y0), self.low)


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def overlap_of_smaller(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))


def inside(poly, x, y):
    result, j = False, len(poly) - 1
    for i in range(len(poly)):
        (xi, yi), (xj, yj) = poly[i], poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            result = not result
        j = i
    return result


def _same_rows(a, b, tolerance):
    """Partial boxes of one aircraft share its top and bottom. Two aircraft passing do not."""
    h = max(a[3] - a[1], b[3] - b[1])
    return abs(a[1] - b[1]) < tolerance * h and abs(a[3] - b[3]) < tolerance * h


def clean_detections(rows, cfg, ignore):
    """Remove masked areas and duplicates, and join partial boxes of the same aircraft."""
    rows = [r for r in rows if not any(inside(p, (r[0] + r[2]) / 2, (r[1] + r[3]) / 2) for p in ignore)]
    rows.sort(key=lambda r: -r[4])
    out = []
    for r in rows:
        merged = False
        for k in out:
            if k[5] != r[5]:
                continue
            o = overlap_of_smaller(k, r)
            if r[5] == AIRCRAFT and o > cfg["aircraft_merge_overlap"] and _same_rows(k, r, cfg["aircraft_merge_edge"]):
                k[:4] = [min(k[0], r[0]), min(k[1], r[1]), max(k[2], r[2]), max(k[3], r[3])]
                merged = True
            elif r[5] != AIRCRAFT and o > cfg["duplicate_overlap"]:
                merged = True
            if merged:
                break
        if not merged:
            out.append(np.array(r, dtype=float))
    return np.array(out).reshape(-1, 6)


def _byte_track(frames, cls, cfg, shape):
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker

    key = CLASS_NAMES[cls].lower()
    tracker = BYTETracker(SimpleNamespace(tracker_type="bytetrack", match_thresh=cfg["match_thresh"][key], **cfg["tracker"]))
    pad = cfg["match_padding"][key]
    raw = {}
    for f, rows in enumerate(frames):
        rows = rows[rows[:, 5] == cls]
        padded = rows.copy()
        w, h = (rows[:, 2] - rows[:, 0]) * pad / 2, (rows[:, 3] - rows[:, 1]) * pad / 4
        padded[:, 0] -= w
        padded[:, 2] += w
        padded[:, 1] -= h
        padded[:, 3] += h
        for t in tracker.update(Boxes(padded.astype(np.float32), shape)):
            det = rows[int(t[7])]
            raw.setdefault(int(t[4]), {})[f] = det[:5]
    return list(raw.values())


def _centre(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def _split(piece, moving_s, static_s, static_iou, max_leap, fps):
    """Cut a track wherever it was unseen for too long, so gaps are not invented."""
    out, last = [{}], None
    for f in sorted(piece):
        if last is not None:
            gap = (f - last - 1) / fps
            limit = static_s if iou(piece[last], piece[f]) > static_iou else moving_s
            a, b = piece[last], piece[f]
            ratio = (a[3] - a[1]) / (b[3] - b[1])
            leap = np.linalg.norm(_centre(a) - _centre(b)) / max(a[2] - a[0], b[2] - b[0])
            before = piece.get(last - 1)
            steady = gap == 0 and before is not None and np.linalg.norm(
                (_centre(b) - _centre(a)) - (_centre(a) - _centre(before))
            ) < 0.6 * np.linalg.norm(_centre(b) - _centre(a))
            after = piece.get(f + 1)
            steady = steady or (gap == 0 and after is not None and np.linalg.norm(
                (_centre(after) - _centre(b)) - (_centre(b) - _centre(a))
            ) < 0.6 * np.linalg.norm(_centre(b) - _centre(a)))
            if gap > limit or not 0.55 < ratio < 1.8 or (leap > max_leap and not steady):
                out.append({})
        out[-1][f] = piece[f]
        last = f
    return out


def _fast_movers(frames, cls, pieces, cfg):
    """Link confident detections that move too far per frame for box overlap to connect.

    Time-lapse trucks can jump more than their own length between frames. A chain needs
    steady size, steady motion and several frames in a row, all from real detections.
    """
    used = {(f, tuple(np.round(b[:4], 1))) for p in pieces for f, b in p.items()}
    free = [
        [r[:5] for r in rows if r[5] == cls and r[4] >= cfg["confidence"] and (f, tuple(np.round(r[:4], 1))) not in used]
        for f, rows in enumerate(frames)
    ]
    out = []

    def alike(a, b):
        w, h = (b[2] - b[0]) / (a[2] - a[0]), (b[3] - b[1]) / (a[3] - a[1])
        return max(w, 1 / w) < cfg["size_ratio"] and max(h, 1 / h) < cfg["size_ratio"]

    for f in range(len(free) - 1):
        for a in list(free[f]):
            best = None
            for b in free[f + 1]:
                width = max(a[2] - a[0], b[2] - b[0])
                if not alike(a, b) or np.linalg.norm(_centre(b) - _centre(a)) > cfg["max_step_widths"] * width:
                    continue
                chain, step = {f: a, f + 1: b}, _centre(b) - _centre(a)
                g, last = f + 2, b
                while g < len(free):
                    guess = _centre(last) + step
                    options = [c for c in free[g] if alike(last, c)
                               and np.linalg.norm(_centre(c) - guess) < cfg["path_tolerance"] * max(np.linalg.norm(step), 0.3 * width)]
                    if not options:
                        break
                    c = min(options, key=lambda c: np.linalg.norm(_centre(c) - guess))
                    step, last = _centre(c) - _centre(last), c
                    chain[g] = c
                    g += 1
                if len(chain) >= cfg["min_frames"] and (best is None or len(chain) > len(best)):
                    best = chain
            if best:
                out.append(best)
                for g, c in best.items():
                    free[g] = [r for r in free[g] if r is not c]
    return out


def _keep_parked(pieces, frames, cfg, fps):
    """Undo an ID theft: something drives past a parked object and takes its track.

    If a parked object is still being detected in its old spot after its track moved off,
    the moved part becomes a new track and the parked one carries on where it was.
    """
    need, look = round(fps * 1.0), round(fps * 0.4)
    todo, out = list(pieces), []
    while todo:
        piece = todo.pop()
        keys = sorted(piece)
        cut = None
        for i in range(need, len(keys) - 1):
            # The thief may peel away over a few frames, so look a little further back for home.
            for lag in range(1, min(look, i - need) + 2):
                first = i - lag + 1
                home = np.median([piece[k][:4] for k in keys[max(0, first - need):first]], axis=0)
                if iou(home, piece[keys[first - 1]]) >= 0.7 and iou(home, piece[keys[i]]) <= 0.45:
                    break
            else:
                continue
            for f in range(keys[i], min(keys[i] + look, len(frames))):
                now = piece.get(f)
                if any(iou(home, d) > 0.6 and (now is None or iou(d, now) < 0.5) for d in frames[f]):
                    cut = (first, home)
                    break
            if cut:
                break
        if not cut:
            out.append(piece)
            continue
        i, home = cut
        parked = {k: piece[k] for k in keys[:i]}
        gone = {k: piece[k] for k in keys[i:]}
        last = keys[i - 1]
        for f in range(keys[i], len(frames)):
            if f - last > cfg["stitch_static_s"]["vehicle"] * fps:
                break
            match = [d for d in frames[f] if iou(home, d) > 0.6]
            if match:
                parked[f] = max(match, key=lambda d: iou(home, d))[:5]
                last = f
        out.append(parked)
        todo.append(gone)
    return out


def _stitch(pieces, frames, cfg, fps, moving_s, static_s):
    """Greedy joining of track pieces, closest gap first."""
    pieces = _keep_parked(pieces, frames, cfg, fps)
    pieces = [q for p in pieces for q in _split(p, moving_s, static_s, cfg["stitch_static_iou"], cfg["stitch_moving_widths"], fps)]
    pieces.sort(key=min)
    while True:
        best = None
        for i, a in enumerate(pieces):
            ea = max(a)
            for j, b in enumerate(pieces):
                sb = min(b)
                gap = (sb - ea) / fps
                if i == j or gap <= 0 or gap > max(static_s, moving_s):
                    continue
                A, B = a[ea], b[sb]
                width = max(A[2] - A[0], B[2] - B[0])
                prev = a.get(ea - 3, A)
                velocity = (_centre(A) - _centre(prev)) / 3
                predicted = _centre(A) + velocity * min(sb - ea, 5)
                dist = min(np.linalg.norm(predicted - _centre(B)), np.linalg.norm(_centre(A) - _centre(B)))
                size = (A[3] - A[1]) / (B[3] - B[1])
                parked = iou(a.get(ea - 3, a[min(a)]), A) > cfg["stitch_static_iou"]
                still = parked and gap <= static_s and iou(A, B) > cfg["stitch_static_iou"]
                near = gap <= moving_s and dist < cfg["stitch_moving_widths"] * width and 0.6 < size < 1.67
                if near and not still and any(iou(A, d) > cfg["stitch_static_iou"] for d in frames[sb]):
                    continue   # the first object is still sitting there, so this is another one
                if (still or near) and (best is None or gap + dist / width < best[0]):
                    best = (gap + dist / width, i, j)
        if best is None:
            return pieces
        _, i, j = best
        pieces[i].update(pieces[j])
        del pieces[j]


def _gauss(x, sigma):
    if sigma < 0.3 or len(x) < 3:
        return x.copy()
    r = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    p = np.pad(x, ((r, r), (0, 0)), mode="edge")
    return np.stack([np.convolve(p[:, c], k, mode="valid") for c in range(x.shape[1])], 1)


def _median(x, r):
    p = np.pad(x, ((r, r), (0, 0)), mode="edge")
    return np.median(np.stack([p[i:i + len(x)] for i in range(2 * r + 1)]), axis=0)


def ground_point(box):
    return np.array([(box[0] + box[2]) / 2, box[3]])


def _travel(a, b):
    """How far a box really moved. Uses the edges that moved least, so growing is not driving."""
    return np.hypot(min(abs(b[0] - a[0]), abs(b[2] - a[2])), min(abs(b[1] - a[1]), abs(b[3] - a[3])))


def speeds(boxes, perspective, fps, radius_s=0.125):
    """Speed in person-heights per second over a short centred window."""
    n, r = len(boxes), max(1, round(fps * radius_s))
    out = np.zeros(n)
    for i in range(n):
        a, b = max(0, i - r), min(n - 1, i + r)
        if b > a:
            out[i] = _travel(boxes[a], boxes[b]) / perspective.height(boxes[i, 3]) / ((b - a) / fps)
    return out


def _really_moving(boxes, cls, cfg, perspective, fps):
    """Compare the median box just before and just after each frame.

    Detector boxes flicker, above all on large aircraft. A flicker comes back within a few
    frames and leaves the medians alone. Driving off does not.
    """
    key = CLASS_NAMES[cls].lower()
    r = max(1, round(cfg["motion_window_s"][key] * fps))
    n, out = len(boxes), np.zeros(len(boxes), bool)
    for i in range(n):
        a = np.median(boxes[max(0, i - r):i + 1], axis=0)
        b = np.median(boxes[i:i + r + 1], axis=0)
        size = max(perspective.height(boxes[i, 3]), cfg["motion_box_share"] * (boxes[i, 2] - boxes[i, 0]))
        out[i] = _travel(a, b) > cfg["motion_step"] * size
    return out


def _finish(piece, cls, cfg, perspective, fps):
    start, end = min(piece), max(piece)
    n = end - start + 1
    known = np.array(sorted(piece))
    values = np.array([piece[k][:4] for k in known], dtype=float)
    boxes = np.stack([np.interp(np.arange(start, end + 1), known, values[:, c]) for c in range(4)], 1)
    conf = np.zeros(n)
    conf[known - start] = [piece[k][4] for k in known]

    # Smooth hard while an object stands still and barely at all while it moves.
    # Still stretches are smoothed on their own so a box never lags behind a departure.
    static_s = cfg["smooth_static_s"][CLASS_NAMES[cls].lower()]
    moving = _really_moving(boxes, cls, cfg, perspective, fps)
    smooth = _gauss(boxes, cfg["smooth_moving_s"] * fps)
    i = 0
    while i < n:
        j = i
        while j < n and moving[j] == moving[i]:
            j += 1
        if not moving[i] and j - i >= 3:
            part, r = boxes[i:j], min(round(static_s * fps), (j - i - 1) // 2)
            smooth[i:j] = _gauss(_median(part, max(1, r)), static_s * fps * 0.5)
        i = j
    smooth = _gauss(smooth, 0.6)
    speed = speeds(smooth, perspective, fps, cfg["motion_window_s"]["person"])
    speed[~moving] = 0
    return Track(cls, start, smooth, conf, speed)


def build_tracks(detections, cfg, ignore, perspective, fps, shape):
    frames = [clean_detections(d, cfg, ignore) for d in detections]
    tracks = []
    for cls in (AIRCRAFT, VEHICLE, PERSON):
        key = CLASS_NAMES[cls].lower()
        pieces = _byte_track(frames, cls, cfg, shape)
        if cls != AIRCRAFT:
            pieces += _fast_movers(frames, cls, pieces, cfg["fast_vehicles" if cls == VEHICLE else "fast_people"])
        for piece in _stitch(
            pieces, [f[f[:, 5] == cls] for f in frames], cfg, fps, cfg["stitch_moving_s"][key], cfg["stitch_static_s"][key]
        ):
            conf = np.array([v[4] for v in piece.values()])
            span = max(piece) - min(piece) + 1
            if span < cfg["min_track_s"][key] * fps - 0.5 or len(piece) / span < cfg["min_detected_share"]:
                continue
            if conf.max() < cfg["min_peak_confidence"][key] or conf.mean() < cfg["min_mean_confidence"][key]:
                continue
            tracks.append(_finish(piece, cls, cfg, perspective, fps))
    tracks.sort(key=lambda t: (t.cls, t.start))
    counters = {}
    for t in tracks:
        counters[t.cls] = counters.get(t.cls, 0) + 1
        t.number = counters[t.cls]
    return tracks
