"""The pictures attached to an incident: the whole scene with the reason drawn on it, and a close crop.

Heads and plates are already blurred in the frame this gets. A distance is only ever printed with
its error bar, and only on a calibrated camera.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from . import style as S


def distance_text(distance, sigma, measured):
    if not measured:
        return "uncalibrated, distance estimated"
    if distance is None:
        return ""
    return f"{distance:.1f} m ± {max(sigma or 0, .1):.1f}"


def draw_shot(frame, incident, when, links_px=None, notice="Shadow mode. For a person to check."):
    """Full scene, the objects in red, a line for the gap and one caption."""
    img = (frame * .82).astype(np.uint8)
    for x0, y0, x1, y1, *_ in incident.boxes:
        img[max(int(y0), 0):int(y1), max(int(x0), 0):int(x1)] = frame[max(int(y0), 0):int(y1), max(int(x0), 0):int(x1)]
    for b in incident.boxes:
        S.brackets(img, b[:4], S.RED, 3, outline=.35)
    label = distance_text(incident.closest, incident.sigma, incident.measured) if incident.links else ""
    if links_px is not None:
        a, b = np.asarray(links_px, float)
        S.strokes(img, [[a, b]], S.RED, 3, halo=.5)
        for p in (a, b):
            S.blit(img, S.dot(5, S.RED), p[0] - 6, p[1] - 6)
        if label:
            w, h = S.pill_size(label, 24)
            m = (a + b) / 2
            S.pill(img, np.clip(m[0] - w / 2, 12, img.shape[1] - w - 12), np.clip(m[1] + 16, 12, img.shape[0] - h - 120), label, 24, S.RED)
    h, w = img.shape[:2]
    lines = [incident.title]
    detail = " · ".join(v for v in (when, incident.zone, incident.note) if v)
    width = max(S.text(lines[0], 30, 650).shape[1], S.text(detail, 20).shape[1], S.text(notice, 16).shape[1]) + 56
    S.panel(img, 28, h - 146, min(width, w - 56), 118, 14)
    S.put(img, lines[0], 56, h - 134, 30, 650)
    S.put(img, detail, 56, h - 92, 20, 500, S.MUTED)
    S.put(img, notice, 56, h - 62, 16, 500, S.FAINT)
    return img


def draw_crop(frame, boxes, size=(640, 480), pad=.45):
    b = np.array([q[:4] for q in boxes], float)
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, max((x1 - x0) * (1 + 2 * pad), 60), max((y1 - y0) * (1 + 2 * pad), 45)
    ratio = size[0] / size[1]
    w, h = max(w, h * ratio), max(h, w / ratio)
    H, W = frame.shape[:2]
    w, h = min(w, W), min(h, H)
    x, y = int(np.clip(cx - w / 2, 0, W - w)), int(np.clip(cy - h / 2, 0, H - h))
    return cv2.resize(frame[y:y + int(h), x:x + int(w)], size, interpolation=cv2.INTER_CUBIC if w < size[0] else cv2.INTER_AREA)


def save(path, img, quality=88):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, quality]):
        raise OSError(f"could not write {path}")
