"""One look for everything: colours, type and drawing helpers.

Text is drawn with PIL and Inter, never OpenCV's built-in font. Images are BGR arrays.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = Path(__file__).resolve().parent.parent / "assets" / "fonts" / "Inter.ttf"

# RGB
INK = (9, 13, 18)
PANEL = (11, 16, 22)
WHITE = (244, 247, 250)
MUTED = (150, 162, 175)
FAINT = (84, 96, 109)
ACCENT = (76, 201, 240)       # the only accent
RED = (239, 68, 68)           # alerts only


def bgr(c):
    return (c[2], c[1], c[0])


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


@lru_cache(maxsize=64)
def font(size, weight):
    f = ImageFont.truetype(str(FONT), size)
    f.set_variation_by_axes([min(max(size, 14), 32), weight])
    return f


@lru_cache(maxsize=4096)
def text(string, size, weight=500, colour=WHITE, tracking=0.0, tabular=False):
    """An RGBA sprite of a line of text. Height depends only on size, so baselines line up."""
    f = font(size, weight)
    cell = max(f.getlength(d) for d in "0123456789") if tabular else 0
    advances = []
    for i, ch in enumerate(string):
        if tabular and ch.isdigit():
            advances.append(cell)
        elif i + 1 < len(string) and not (tabular and string[i + 1].isdigit()):
            advances.append(f.getlength(string[i:i + 2]) - f.getlength(string[i + 1]))
        else:
            advances.append(f.getlength(ch))
    width = int(np.ceil(sum(advances) + tracking * max(len(string) - 1, 0))) + 4
    height = int(round(size * 1.32))
    img = Image.new("L", (max(width, 1), height), 0)
    d = ImageDraw.Draw(img)
    x = 1.0
    for ch, adv in zip(string, advances):
        dx = (cell - f.getlength(ch)) / 2 if tabular and ch.isdigit() else 0
        d.text((x + dx, height * 0.5 + size * 0.36), ch, font=f, fill=255, anchor="ls")
        x += adv + tracking
    out = np.zeros((height, img.width, 4), np.uint8)
    out[..., :3] = bgr(colour)
    out[..., 3] = np.asarray(img)
    return out


@lru_cache(maxsize=1024)
def round_mask(w, h, r):
    k = 4
    img = Image.new("L", (w * k, h * k), 0)
    ImageDraw.Draw(img).rounded_rectangle((0, 0, w * k - 1, h * k - 1), r * k, fill=255)
    return np.asarray(img.resize((w, h), Image.LANCZOS))


@lru_cache(maxsize=1024)
def round_border(w, h, r, t=1.0):
    k = 4
    img = Image.new("L", (w * k, h * k), 0)
    ImageDraw.Draw(img).rounded_rectangle((0, 0, w * k - 1, h * k - 1), r * k, outline=255, width=max(1, int(t * k)))
    return np.asarray(img.resize((w, h), Image.LANCZOS))


@lru_cache(maxsize=16)
def dot(radius, colour, hollow=False):
    k, s = 8, radius * 2 + 2
    img = Image.new("L", (s * k, s * k), 0)
    d = ImageDraw.Draw(img)
    d.ellipse((k, k, (s - 1) * k, (s - 1) * k), fill=255)
    if hollow:
        d.ellipse((3 * k, 3 * k, (s - 3) * k, (s - 3) * k), fill=0)
    out = np.zeros((s, s, 4), np.uint8)
    out[..., :3] = bgr(colour)
    out[..., 3] = np.asarray(img.resize((s, s), Image.LANCZOS))
    return out


def _clip(canvas, x, y, w, h):
    H, W = canvas.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1, x0 - x, y0 - y


def blend_mask(canvas, mask, colour, x, y, alpha=1.0):
    """Paint one colour through an 8-bit mask."""
    c = _clip(canvas, x, y, mask.shape[1], mask.shape[0])
    if c is None or alpha <= 0:
        return
    x0, y0, x1, y1, u, v = c
    a = mask[v:v + y1 - y0, u:u + x1 - x0].astype(np.float32)[..., None] * (alpha / 255.0)
    roi = canvas[y0:y1, x0:x1]
    roi[:] = (roi * (1 - a) + np.array(bgr(colour), np.float32) * a + 0.5).astype(np.uint8)


def blit(canvas, sprite, x, y, alpha=1.0):
    x, y = int(round(x)), int(round(y))
    c = _clip(canvas, x, y, sprite.shape[1], sprite.shape[0])
    if c is None or alpha <= 0:
        return
    x0, y0, x1, y1, u, v = c
    s = sprite[v:v + y1 - y0, u:u + x1 - x0]
    a = s[..., 3:].astype(np.float32) * (alpha / 255.0)
    roi = canvas[y0:y1, x0:x1]
    roi[:] = (roi * (1 - a) + s[..., :3] * a + 0.5).astype(np.uint8)


def put(canvas, string, x, y, size, weight=500, colour=WHITE, tracking=0.0, tabular=False, align="left", alpha=1.0):
    s = text(string, size, weight, colour, tracking, tabular)
    if align == "right":
        x -= s.shape[1]
    elif align == "centre":
        x -= s.shape[1] / 2
    blit(canvas, s, x, y, alpha)
    return s.shape[1]


def panel(canvas, x, y, w, h, r=16, alpha=1.0, fill=0.86, border=WHITE, border_alpha=0.16, blur=True, shadow=True):
    """A dark glass panel: soft shadow, blurred backdrop, near-black fill, 1 px border."""
    x, y, w, h = int(round(x)), int(round(y)), int(round(w)), int(round(h))
    if alpha <= 0:
        return
    if shadow:
        pad = 26
        blend_mask(canvas, _shadow(w, h, r, pad), (0, 0, 0), x - pad, y - pad + 6, 0.42 * alpha)
    mask = round_mask(w, h, r)
    c = _clip(canvas, x, y, w, h)
    if c is None:
        return
    x0, y0, x1, y1, u, v = c
    roi = canvas[y0:y1, x0:x1]
    a = mask[v:v + y1 - y0, u:u + x1 - x0].astype(np.float32)[..., None] * (alpha / 255.0)
    if blur and min(roi.shape[:2]) > 16:
        small = cv2.resize(roi, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA)
        back = cv2.resize(cv2.GaussianBlur(small, (0, 0), 2.5), (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_LINEAR)
    else:
        back = roi
    glass = back * (1 - fill) + np.array(bgr(PANEL), np.float32) * fill
    roi[:] = (roi * (1 - a) + glass * a + 0.5).astype(np.uint8)
    blend_mask(canvas, round_border(w, h, r), border, x, y, border_alpha * alpha)


@lru_cache(maxsize=256)
def _shadow(w, h, r, pad):
    m = np.zeros((h + 2 * pad, w + 2 * pad), np.uint8)
    m[pad:pad + h, pad:pad + w] = round_mask(w, h, r)
    return cv2.GaussianBlur(m, (0, 0), pad / 2.6)


SHIFT = 4


def _fix(p):
    return tuple(int(round(v * (1 << SHIFT))) for v in p)


def strokes(canvas, lines, colour, thickness, alpha=1.0, halo=0.0):
    """Anti-aliased polylines at sub-pixel positions, with an optional dark halo for bright pavement."""
    pts = np.concatenate([np.asarray(l, float) for l in lines])
    pad = thickness + 8
    x, y = (np.floor(pts.min(0)) - pad).astype(int)
    X, Y = (np.ceil(pts.max(0)) + pad).astype(int)
    H, W = canvas.shape[:2]
    x, y, X, Y = max(x, 0), max(y, 0), min(X, W), min(Y, H)
    if X <= x or Y <= y or alpha <= 0:
        return
    for extra, col, a in ((4, (0, 0, 0), halo * alpha), (0, colour, alpha)):
        if a <= 0:
            continue
        m = np.zeros((Y - y, X - x), np.uint8)
        for l in lines:
            q = np.array([_fix((px - x, py - y)) for px, py in l], np.int32).reshape(-1, 1, 2)
            cv2.polylines(m, [q], False, 255, thickness + extra, cv2.LINE_AA, SHIFT)
        if extra:
            m = cv2.GaussianBlur(m, (0, 0), 1.6)
        blend_mask(canvas, m, col, x, y, a)


def brackets(canvas, box, colour, thickness=3, alpha=1.0, outline=0.0):
    """Rounded corner brackets, plus an optional faint full outline."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if w < 4 or h < 4:
        return
    arm = float(np.clip(min(w, h) * 0.24, 7, 44))
    r = min(arm * 0.45, 10)
    t = np.linspace(0, np.pi / 2, 6)
    corners = []
    for cx, cy, sx, sy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x1, y1, -1, -1), (x0, y1, 1, -1)):
        arc = [(cx + sx * (r - r * np.sin(k)), cy + sy * (r - r * np.cos(k))) for k in t]
        corners.append([(cx + sx * arm, cy)] + arc + [(cx, cy + sy * arm)])
    if outline:
        ring = []
        for (cx, cy, sx, sy), flip in zip(((x0, y0, 1, 1), (x1, y0, -1, 1), (x1, y1, -1, -1), (x0, y1, 1, -1)), (1, 0, 1, 0)):
            arc = [(cx + sx * (r - r * np.sin(k)), cy + sy * (r - r * np.cos(k))) for k in t]
            ring += arc[::-1] if flip else arc
        strokes(canvas, [ring + ring[:1]], colour, 1, alpha * outline)
    strokes(canvas, corners, colour, thickness, alpha, halo=0.45)


def pill(canvas, x, y, label, size=26, accent=ACCENT, hollow=False, alpha=1.0, fill=PANEL, colour=WHITE, weight=600):
    """Label pill with a class dot. Returns its rectangle."""
    s = text(label, size, weight, colour, 0.2, True)
    h = int(size * 1.5)
    r = max(4, int(size * 0.2))
    w = s.shape[1] + h // 2 + r * 2 + 14
    x, y = int(round(x)), int(round(y))
    m = round_mask(w, h, h // 4)
    blend_mask(canvas, m, fill, x, y, 0.88 * alpha)
    blend_mask(canvas, round_border(w, h, h // 4), WHITE, x, y, 0.16 * alpha)
    d = dot(r, accent, hollow)
    blit(canvas, d, x + 11, y + (h - d.shape[0]) / 2, alpha)
    blit(canvas, s, x + 11 + r * 2 + 9, y + (h - s.shape[0]) / 2, alpha)
    return x, y, w, h


def pill_size(label, size=26):
    r = max(4, int(size * 0.2))
    return text(label, size, 600, WHITE, 0.2, True).shape[1] + int(size * 1.5) // 2 + r * 2 + 14, int(size * 1.5)


def clock(seconds):
    m, s = divmod(max(seconds, 0), 60)
    return f"{int(m):02d}:{int(s):02d}.{int(s * 10) % 10}"
