"""Object detection. Stock YOLO weights on real pixels, or simulated boxes for long simulated histories.

Both give the same thing for a frame: an (n, 6) array of x1, y1, x2, y2, confidence, class index.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

CLASSES = ("aircraft", "vehicle", "person", "object")
AIRCRAFT, VEHICLE, PERSON, OBJECT = range(4)
COCO = {0: PERSON, 2: VEHICLE, 4: AIRCRAFT, 5: VEHICLE, 7: VEHICLE}
EMPTY = np.zeros((0, 6), np.float32)


def merge_duplicates(rows, same=.6, inside=.8):
    """Keep the strongest of overlapping boxes, across classes, except a person in front of something big."""
    rows = rows[np.argsort(-rows[:, 4], kind="stable")]
    keep = []
    for r in rows:
        for k in keep:
            w, h = min(r[2], k[2]) - max(r[0], k[0]), min(r[3], k[3]) - max(r[1], k[1])
            if w <= 0 or h <= 0:
                continue
            inter, a, b = w * h, (r[2] - r[0]) * (r[3] - r[1]), (k[2] - k[0]) * (k[3] - k[1])
            if inter / (a + b - inter) > same or (r[5] == k[5] and inter / min(a, b) > inside):
                break
        else:
            keep.append(r)
    return np.array(keep, np.float32).reshape(-1, 6)


class YoloDetector:
    provenance = "stock YOLO on real pixels"

    def __init__(self, model="yolo11m.pt", size=1280, floor=.10, device="auto", folder="models"):
        self.name, self.size, self.floor, self.folder = model, size, floor, Path(folder)
        self.device, self._model = device, None

    @property
    def key(self):
        return dict(model=self.name, size=self.size, floor=self.floor)

    def _load(self):
        import torch
        from ultralytics import YOLO

        if self.device == "auto":
            self.device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        self.folder.mkdir(parents=True, exist_ok=True)
        self._model = YOLO(str(self.folder / self.name))

    def __call__(self, frame, t=None):
        if self._model is None:
            self._load()
        b = self._model.predict(frame, imgsz=self.size, conf=self.floor, iou=.6, classes=list(COCO), device=self.device, verbose=False)[0].boxes
        if not len(b):
            return EMPTY
        rows = np.column_stack([b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), [COCO[int(c)] for c in b.cls.cpu().numpy()]])
        return merge_duplicates(rows.astype(np.float32))


class CachedDetector:
    """Remembers detections per frame of one clip on disk, so a re-run skips the slow part."""

    def __init__(self, inner, clip, folder):
        stat = Path(clip).stat()
        key = hashlib.sha256(json.dumps([Path(clip).name, stat.st_size, inner.key], sort_keys=True).encode()).hexdigest()[:12]
        self.inner, self.path, self.rows, self.dirty = inner, Path(folder) / f"{Path(clip).stem}-{key}.npz", {}, False
        self.provenance = inner.provenance
        if self.path.exists():
            z = np.load(self.path)
            cuts = np.cumsum(z["counts"])[:-1]
            self.rows = {int(f): r for f, r in zip(z["frames"], np.split(z["rows"], cuts))}

    def __call__(self, frame, t=None, index=None):
        if index not in self.rows:
            self.rows[index] = self.inner(frame, t)
            self.dirty = True
        return self.rows[index]

    def save(self):
        if self.dirty:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            frames = sorted(self.rows)
            np.savez_compressed(self.path, frames=np.array(frames), counts=np.array([len(self.rows[f]) for f in frames]), rows=np.concatenate([self.rows[f] for f in frames]).reshape(-1, 6))
            self.dirty = False


class SimulatedDetector:
    """Boxes from the simulated world with misses, jitter and false boxes added. Never used on real video."""

    provenance = "simulated boxes, no pixels"
    kinds = {"aircraft": AIRCRAFT, "vehicle": VEHICLE, "fuel": VEHICLE, "person": PERSON}

    def __init__(self, world, seed=0, miss=None, jitter=.018, false_rate=.004):
        self.world, self.rng = world, np.random.default_rng(seed)
        self.miss, self.jitter, self.false_rate = miss or {AIRCRAFT: .03, VEHICLE: .06, PERSON: .10}, jitter, false_rate

    def __call__(self, frame=None, t=0.0, index=None):
        rows, rng = [], self.rng
        for a in self.world.active(t):
            cls = self.kinds.get(a.kind)
            box = self.world.box(a, t) if cls is not None else None
            if box is None:
                continue
            tall = box[3] - box[1]
            if rng.random() < self.miss[cls] + .5 * np.exp(-tall / 14):
                continue
            s = np.array([box[2] - box[0], tall] * 2)
            rows.append([*(box + rng.normal(0, self.jitter, 4) * s + rng.normal(0, .8, 4)), np.clip(rng.normal(.72, .12), .12, .97), cls])
        if rng.random() < self.false_rate:
            x, y = rng.uniform(100, 1700), rng.uniform(420, 900)
            rows.append([x, y, x + 40, y + 90, rng.uniform(.2, .6), PERSON])
        return np.array(rows, np.float32).reshape(-1, 6)
