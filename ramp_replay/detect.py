"""Stock YOLO detection, cached on disk so analysis and rendering can be re-run cheaply.

Nothing is added, moved or invented here. Low-confidence boxes are kept because the
tracker uses them to hold an existing track, never to start a new one.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

AIRCRAFT, VEHICLE, PERSON = 0, 1, 2
CLASS_NAMES = {AIRCRAFT: "Aircraft", VEHICLE: "Vehicle", PERSON: "Person"}


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {path}")
    info = dict(
        fps=cap.get(cv2.CAP_PROP_FPS),
        frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    cap.release()
    return info


def _cache_key(video, det):
    stat = Path(video).stat()
    blob = json.dumps([Path(video).name, stat.st_size, det], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def _pick_device(wanted):
    if wanted != "auto":
        return wanted
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def detect(video, det, root):
    """Return a list with one (N, 6) array per frame: x1, y1, x2, y2, confidence, class."""
    video, root = Path(video), Path(root)
    cache = root / "cache" / f"{video.stem}-{_cache_key(video, det)}.npz"
    if cache.exists():
        z = np.load(cache)
        return [z["rows"][z["frame"] == i] for i in range(int(z["count"]))]

    from ultralytics import YOLO

    weights = root / "models" / det["model"]
    weights.parent.mkdir(exist_ok=True)
    model = YOLO(str(weights))
    class_map = {int(k): v for k, v in det["coco_classes"].items()}
    names = {v.lower(): k for k, v in CLASS_NAMES.items()}
    device = _pick_device(det["device"])

    cap, rows, frames, count = cv2.VideoCapture(str(video)), [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = model.predict(
            frame, imgsz=det["image_size"], conf=det["min_confidence"], iou=det["nms_iou"],
            classes=list(class_map), device=device, verbose=False,
        )[0]
        for box, conf, cls in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
            rows.append([*box, conf, names[class_map[int(cls)]]])
            frames.append(count)
        count += 1
        if count % 60 == 0:
            print(f"  detecting {video.name}: frame {count}", flush=True)
    cap.release()
    rows = np.array(rows, dtype=np.float32).reshape(-1, 6)
    cache.parent.mkdir(exist_ok=True)
    np.savez_compressed(cache, rows=rows, frame=np.array(frames, dtype=np.int32), count=count)
    return detect(video, det, root)
