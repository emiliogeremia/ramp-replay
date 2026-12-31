"""Draws the demo: annotated footage, live panel, alerts, movement map and cards."""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from .detect import AIRCRAFT, PERSON, VEHICLE
from .geometry import ground_gap
from .style import (
    ACCENT, FAINT, INK, MUTED, RED, WHITE, bgr, blend_mask, blit, brackets, clock, dot, ease, panel, pill,
    pill_size, put, round_mask, strokes, text,
)

MARGIN = 48
KIND_LABEL = {"proximity": "Proximity", "zone": "Wrong zone", "fod": "Possible FOD"}
PRIORITY = {"fod": 0, "zone": 1, "proximity": 2}


class Pace:
    """Maps screen time to video time using the pace table in the config."""

    def __init__(self, table, fps):
        self.src, self.out = [table[0][0]], [0.0]
        for a, b, speed in table:
            self.src.append(b)
            self.out.append(self.out[-1] + (b - a) / speed)
        self.length = self.out[-1]
        self.frames = int(self.length * fps)

    def source(self, t):
        return float(np.interp(t, self.out, self.src))

    def screen(self, s):
        return float(np.interp(s, self.src, self.out))


def ground(box):
    return np.array([(box[0] + box[2]) / 2, box[3]])


class Scene:
    def __init__(self, analysis, cfg, earlier_incidents=0):
        self.a, self.cfg, self.demo = analysis, cfg, cfg["demo"]
        self.fps, self.total = analysis.fps, analysis.info["frames"]
        self.W, self.H = analysis.info["width"], analysis.info["height"]
        self.earlier = earlier_incidents
        self.moving_speed = cfg["tracking"]["moving_speed"]
        self.pace = Pace(analysis.camera["pace"], self.demo["fps"])
        self.zone_rgb, self.zone_a = self._zone_layer(WHITE, 0.055, 0.5)
        self.zone_red = {z["name"]: self._zone_layer(RED, 0.16, 0.95, [z]) for z in analysis.camera["zones"]}
        self.paths = {id(t): self._path(t) for t in analysis.tracks}
        self.map = MiniMap(self)
        self.banners = self._queue_banners()
        self.seen = {id(t): self._seen(t) for t in self.a.tracks if t.cls == PERSON}
        self.fod_crops = {}

    # ---------------------------------------------------------- preparation

    def _zone_layer(self, colour, fill, line, zones=None):
        """Zone fills and dashed outlines as one colour and one alpha map."""
        k = 2
        alpha = np.zeros((self.H * k, self.W * k), np.float32)
        for z in zones or self.a.camera["zones"]:
            p = np.array(z["polygon"], np.float32) * k
            m = np.zeros(alpha.shape, np.uint8)
            cv2.fillPoly(m, [p.astype(np.int32)], 255, cv2.LINE_AA)
            np.maximum(alpha, m * (fill / 255), out=alpha)
            m[:] = 0
            for a, b in zip(p, np.roll(p, -1, 0)):
                n = max(1, int(np.linalg.norm(b - a) / (22 * k)))
                for i in range(n):
                    q0, q1 = a + (b - a) * (i / n), a + (b - a) * ((i + 0.6) / n)
                    cv2.line(m, tuple(int(v) for v in q0), tuple(int(v) for v in q1), 255, 2 * k, cv2.LINE_AA)
            np.maximum(alpha, m * (line / 255), out=alpha)
        alpha = cv2.resize(alpha, (self.W, self.H), interpolation=cv2.INTER_AREA)
        return np.array(bgr(colour), np.float32), alpha

    def _path(self, t):
        """Ground path, smoothed for drawing."""
        p = np.stack([(t.boxes[:, 0] + t.boxes[:, 2]) / 2, t.boxes[:, 3]], 1)
        if len(p) < 5:
            return p
        k = np.array([1, 4, 6, 4, 1]) / 16
        q = np.pad(p, ((2, 2), (0, 0)), mode="edge")
        return np.stack([np.convolve(q[:, c], k, mode="valid") for c in (0, 1)], 1)

    @staticmethod
    def _seen(t):
        """1 on frames close to a real detection, 0 on frames that were only filled in."""
        hits = np.flatnonzero(t.conf > 0)
        away = np.abs(np.arange(len(t.conf))[:, None] - hits[None]).min(1)
        return np.interp(away, [1, 3], [1.0, 0.0])

    def _queue_banners(self):
        """One banner at a time. Waiting events queue: possible FOD first, then zones, then proximity.

        An event that will still be active after the others have been shown lets them go first,
        so no banner appears long after its event."""
        waiting = [(self.pace.screen(i.start / self.fps), i) for i in self.a.incidents]
        out, now = [], 0.0
        while waiting:
            ready = [w for w in waiting if w[0] <= now + 1e-6]
            if not ready:
                now = min(w[0] for w in waiting)
                continue
            others = sum(self.demo["banner_min_s"][w[1].kind] for w in ready)
            can_wait = lambda i: len(ready) > 1 and self.pace.screen(i.end / self.fps) > now + others
            pick = min(ready, key=lambda w: (can_wait(w[1]), PRIORITY[w[1].kind], w[0]))
            waiting.remove(pick)
            length = self.demo["banner_min_s"][pick[1].kind]
            out.append([now, min(now + length, self.pace.length), pick[1]])
            now += length + 0.08
        # Hold a banner longer when nothing is waiting behind it.
        for k, (s, e, i) in enumerate(out):
            limit = out[k + 1][0] - 0.08 if k + 1 < len(out) else self.pace.length
            out[k][1] = max(e, min(limit, self.pace.screen(i.end / self.fps) + 0.6, s + 3.2))
        return [b for b in out if b[0] < self.pace.length - 0.4]

    # ---------------------------------------------------------- state

    def redness(self, incident, t_out, frame):
        """0 to 1: how red this incident is on screen right now."""
        on = self.pace.screen(incident.start / self.fps)
        off = self.pace.screen(incident.end / self.fps)
        if t_out < on:
            return 0.0
        fade_in = ease((t_out - on) / 0.15 + 0.4)
        linger = self.demo["alert_linger_s"]
        return fade_in * (1 - ease((t_out - off - linger * 0.45) / (linger * 0.55)))

    def track_alpha(self, t, t_out, f):
        on, off = self.pace.screen(t.start / self.fps), self.pace.screen((t.end + 1) / self.fps)
        a = 1.0 if t.start <= 1 else ease((t_out - on) / 0.18 + 0.25)
        if t.end < self.total - 2:
            a *= 1 - ease((t_out - off) / 0.3)
        if t.has(f):
            unseen = 0
            while f - t.start - unseen >= 0 and t.conf[f - t.start - unseen] == 0:
                unseen += 1
            if unseen > 3:
                a *= 0.4          # not detected right now, so do not pretend otherwise
        return a

    # ---------------------------------------------------------- drawing

    def draw(self, frame, f, t_out, force=None, ui=True, banner=None):
        """Annotate one frame. `force` is an incident to show as active, for screenshots."""
        img = frame.copy()
        red = {}
        if force is not None:
            red[id(force)] = 1.0
        else:
            for i in self.a.incidents:
                r = self.redness(i, t_out, f)
                if r > 0.01:
                    red[id(i)] = r
        live = [i for i in self.a.incidents if id(i) in red]

        self._zones(img, live, red, f)
        self._trails(img, f)
        self._zone_tags(img)
        self._objects(img, f, t_out, live, red, force is not None)
        for i in live:
            if i.kind == "fod":
                self._fod_marker(img, i, red[id(i)])
        if ui:
            self._panel(img, f, t_out)
            self.map.draw(img, f, live)
        if force is not None:
            self._banner(img, force, 1.0, f, still=True)
            if force.kind == "fod":
                self._fod_inset(img, force, 1.0)
        elif ui:
            for s, e, i in self.banners:
                if s <= t_out < e + 0.25:
                    a = min(ease((t_out - s) / 0.25), 1 - ease((t_out - e) / 0.25))
                    self._banner(img, i, a, f)
                    if i.kind == "fod":
                        self._fod_inset(img, i, a)
        return img

    def _paint(self, img, layer, strength=1.0):
        colour, alpha = layer
        rows = np.flatnonzero(alpha.max(1) > 0)
        if not len(rows):
            return
        y0, y1 = rows[0], rows[-1] + 1
        a = (alpha[y0:y1] * strength)[..., None]
        img[y0:y1] = (img[y0:y1] * (1 - a) + colour * a + 0.5).astype(np.uint8)

    def _zones(self, img, live, red, f):
        self._paint(img, (self.zone_rgb, self.zone_a))
        for i in live:
            if i.kind == "zone":
                self._paint(img, self.zone_red[i.zone], red[id(i)])

    def _zone_tags(self, img):
        self._tags = []
        for z in self.a.camera["zones"]:
            s = text(z["name"].upper(), 19, 600, WHITE, 1.6)
            x, y = z.get("tag", z["polygon"][-1])
            h = 30
            w = s.shape[1] + 20
            x, y = int(np.clip(x, 10, self.W - w - 10)), int(np.clip(y, 10, self.H - h - 10))
            self._tags.append((x - 4, y - 4, x + w + 4, y + h + 4))
            blend_mask(img, round_mask(w, h, 6), INK, x, y, 0.62)
            blit(img, s, x + 10, y + (h - s.shape[0]) / 2, 0.86)

    def _trails(self, img, f):
        n = round(self.demo["trail_s"] * self.fps)
        for t in self.a.tracks:
            if t.cls == PERSON or not t.has(f):
                continue
            k = f - t.start
            pts = self.paths[id(t)][max(0, k - n):k + 1]
            if len(pts) < 3 or np.linalg.norm(pts - pts[-1], axis=1).max() < 26:
                continue
            m = len(pts) - 1
            for j in range(m):
                if np.linalg.norm(pts[j + 1] - pts[j]) < 0.4:
                    continue
                u = (j + 1) / m
                strokes(img, [pts[j:j + 2]], ACCENT, 1 + int(round(4 * u)), 0.05 + 0.5 * u ** 1.6)
            glow = 26 if t.cls == AIRCRAFT else 20
            for r, a in ((glow, 0.10), (glow * 2 // 3, 0.16), (6, 0.9)):
                d = dot(r, ACCENT)
                blit(img, d, pts[-1][0] - d.shape[1] / 2, pts[-1][1] - d.shape[0] / 2, a)

    def _moved_lately(self, t, f, window):
        a = max(0, f - t.start - round(window * self.fps))
        return bool((t.speed[a:f - t.start + 1] > self.moving_speed).any())

    def _objects(self, img, f, t_out, live, red, still=False):
        state = {}
        for i in live:
            if i.kind == "fod":
                continue
            who = i.tracks
            if i.kind == "zone":
                who = i.extra["present"].get(min(max(f, i.start), i.end), [])
            for t in who:
                state[id(t)] = max(state.get(id(t), 0), red[id(i)])
        labels = []
        stand = {id(t.aircraft) for t in self.a.turnarounds if t.first <= f <= t.last + 8}
        for t in sorted(self.a.tracks, key=lambda t: t.cls):
            g = min(max(f, t.start), t.end)
            if abs(g - f) > self.fps or f < t.start:
                continue
            a = 1.0 if still and t.has(f) else self.track_alpha(t, t_out, f) * (1 if t.has(f) or not still else 0)
            if t.cls == PERSON:   # a person can walk out of view, so never box an empty spot for long
                a *= self.seen[id(t)][g - t.start]
            if a < 0.02:
                continue
            box = t.box(g).copy()
            box[[0, 2]] = np.clip(box[[0, 2]], 3, self.W - 4)
            box[[1, 3]] = np.clip(box[[1, 3]], 3, self.H - 4)
            r = state.get(id(t), 0.0)
            moved = self._moved_lately(t, f, 0.5)
            fresh = 1 < t.start and (f - t.start) / self.fps < 0.8
            key = t.cls == AIRCRAFT and id(t) in stand
            focus = key or moved or fresh or r > 0
            base = {AIRCRAFT: ACCENT, VEHICLE: WHITE, PERSON: WHITE}[t.cls]
            thick = {AIRCRAFT: 4, VEHICLE: 3, PERSON: 2}[t.cls]
            quiet = 1.0 if focus else 0.42
            if r < 1:
                brackets(img, box, base, thick, a * quiet * (1 - r), outline=0.22 if focus else 0.0)
            if r > 0:
                brackets(img, box, RED, thick + 1, a * r, outline=0.5)
            small = t.cls == PERSON and not r
            if focus and not (small and not moved):
                rank = (r > 0.3, key, t.cls == AIRCRAFT, t.cls == VEHICLE, t.box(g)[3])
                labels.append((rank, t, box, a, r))
        near = [i for i in live if i.kind == "proximity"]
        shown = [i for s, e, i in self.banners if s <= t_out < e and i in near]
        speaking = (live if still else shown or sorted(near, key=lambda i: -i.start))[:1]
        for i in sorted(near, key=lambda i: i in speaking):   # the one with a label goes on top
            if all(t.has(min(f, t.end)) and f - t.end < 6 for t in i.tracks):
                self._link(img, i, f, red[id(i)], i in speaking, still)
        self._labels(img, labels)

    def _labels(self, img, labels):
        taken = [(0, 0, MARGIN + 470, 500), (self.W - MARGIN - 440, 0, self.W, 336)]
        taken += getattr(self, "_busy", []) + self._tags
        for rank, t, box, a, r in sorted(labels, key=lambda l: l[0], reverse=True):
            size = 28 if t.cls != PERSON or r > 0.3 else 23
            w, h = pill_size(t.name, size)
            spots = [(box[0], box[1] - h - 8), (box[2] - w, box[1] - h - 8), (box[0], box[3] + 8), (box[0], box[1] - 2 * h - 14), (box[2] - w, box[3] + 8)]
            for x, y in spots:
                x = float(np.clip(x, 8, self.W - w - 8))
                if y < 8 or y + h > self.H - 8:
                    continue
                rect = (x - 3, y - 3, x + w + 3, y + h + 3)
                if all(rect[2] <= q[0] or rect[0] >= q[2] or rect[3] <= q[1] or rect[1] >= q[3] for q in taken):
                    taken.append(rect)
                    accent = RED if r > 0.3 else (ACCENT if t.cls == AIRCRAFT else WHITE)
                    pill(img, x, y, t.name, size, accent, hollow=t.cls == PERSON, alpha=a)
                    break
        self._busy = []

    def _link(self, img, i, f, r, say, still=False):
        a, b = i.tracks
        fa, fb = min(f, a.end), min(f, b.end)
        _, pa, pb = ground_gap(a.box(fa), a.cls, b.box(fb), b.cls, self.cfg["geometry"], self.a.perspective)
        ca, cb = self._anchor(a.box(fa), a.cls), self._anchor(b.box(fb), b.cls)
        strokes(img, [[ca, cb]], RED, 3, r, halo=0.5)
        for p in (ca, cb):
            d = dot(7, RED)
            blit(img, d, p[0] - d.shape[1] / 2, p[1] - d.shape[0] / 2, r)
        if not say:
            return
        g = min(max(f, i.start), i.end)
        label = "Too close" if still else f"Too close  {(g - i.start + 1) / self.fps:.1f} s"
        w, h = pill_size(label, 26)
        x, y = (ca[0] + cb[0] - w) / 2, max(ca[1], cb[1]) + 14   # under both ends, so the line stays visible
        x, y = float(np.clip(x, 8, self.W - w - 8)), float(np.clip(y, 520, self.H - h - 8))
        pill(img, x, y, label, 26, WHITE, alpha=r, fill=(176, 32, 32), weight=600)
        self._busy = getattr(self, "_busy", []) + [(x - 4, y - 4, x + w + 4, y + h + 4)]

    @staticmethod
    def _anchor(box, cls):
        """Line ends sit low on each object: the nose area for aircraft, the body for the rest."""
        return np.array([(box[0] + box[2]) / 2, box[3] - (box[3] - box[1]) * (0.2 if cls == AIRCRAFT else 0.4)])

    # ---------------------------------------------------------- possible FOD

    def _fod_marker(self, img, i, r):
        x0, y0, x1, y1 = i.region
        m = 14
        brackets(img, (x0 - m, y0 - m, x1 + m, y1 + m), RED, 4, r, outline=0.5)

    def _crops(self, i):
        if id(i) not in self.fod_crops:
            cap = cv2.VideoCapture(str(self.root / self.a.camera["video"]))
            x0, y0, x1, y1 = i.region
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            half = max(x1 - x0, y1 - y0) * 1.9
            sx = int(np.clip(cx - half, 0, self.W - 2 * half))
            sy = int(np.clip(cy - half, 0, self.H - 2 * half))
            out = []
            for f in (round(self.cfg["fod"]["reference_s"] * self.fps) - 1, i.key_frame):
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                g = cap.read()[1][sy:sy + int(2 * half), sx:sx + int(2 * half)]
                out.append(cv2.resize(g, (150, 150), interpolation=cv2.INTER_CUBIC))
            cap.release()
            self.fod_crops[id(i)] = out
        return self.fod_crops[id(i)]

    root = Path(".")

    def _fod_inset(self, img, i, a):
        before, now = self._crops(i)
        c, w, h = 150, 366, 222
        x, y = MARGIN + 430 + 24, 196 + int((1 - a) * -10)
        panel(img, x, y, w, h, 14, a)
        for k, (crop, label, col) in enumerate(((before, "At the start", MUTED), (now, "Now", WHITE))):
            cx, cy = x + 22 + k * (c + 22), y + 20
            m = round_mask(c, c, 8).astype(np.float32)[..., None] * (a / 255)
            roi = img[cy:cy + c, cx:cx + c]
            roi[:] = (roi * (1 - m) + crop * m + 0.5).astype(np.uint8)
            put(img, label, cx, cy + c + 7, 22, 600, col, alpha=a)

    # ---------------------------------------------------------- interface

    def _banner(self, img, i, a, f, still=False):
        if a <= 0:
            return
        s = text(i.title, 38, 700)
        g = min(max(f, i.start), i.end)
        bits = [KIND_LABEL[i.kind]]
        if i.kind == "fod":
            bits = [f"Left behind, still there after {(g - i.extra['appeared']) / self.fps:.1f} s"]
        else:
            done = still or f > i.end
            bits.append(f"lasted {i.length_s(self.fps):.1f} s" if done else f"{(g - i.start + 1) / self.fps:.1f} s so far")
        sub = text("   ".join(bits), 25, 500, MUTED, 0.2, True)
        w = max(s.shape[1], sub.shape[1]) + 92
        lo, hi = MARGIN + 430 + 24, self.W - MARGIN - 432 - 24
        x = int(np.clip((self.W - w) / 2, lo, max(lo, hi - w)))
        y = MARGIN - int((1 - a) * 22)
        panel(img, x, y, w, 122, 16, a, fill=0.9)
        blend_mask(img, round_mask(6, 74, 3), RED, x + 24, y + 24, a)
        blit(img, s, x + 50, y + 15, a)
        blit(img, sub, x + 51, y + 71, a)

    def counts(self, f, t_out):
        standing = [t for t in self.a.turnarounds if t.first <= f <= t.last]
        active = [i for i in self.a.incidents if i.start <= f <= i.end or (f > i.end and self.redness(i, t_out, f) > 0.5)]
        total = self.earlier + sum(i.start <= f for i in self.a.incidents)
        return standing, active, total

    def _panel(self, img, f, t_out):
        x, y, w, h = MARGIN, MARGIN, 430, 412
        panel(img, x, y, w, h)
        px, right = x + 30, x + w - 30
        put(img, "RAMP REPLAY", px, y + 20, 26, 700, WHITE, 3.2)
        put(img, self.a.camera["title"], right, y + 21, 24, 500, MUTED, align="right")
        blend_mask(img, np.full((3, 64), 255, np.uint8), ACCENT, px, y + 64)
        blend_mask(img, np.full((1, w - 60 - 64), 255, np.uint8), WHITE, px + 64, y + 65, 0.14)

        standing, active, total = self.counts(f, t_out)
        done = [t for t in self.a.turnarounds if t.last < f]
        shown = standing or done[-1:]
        seconds = (min(f, shown[0].last) - shown[0].first) / self.fps if shown else 0
        name = "STAND TIMER" if standing or not done else "LAST STAND TIME"
        put(img, name, px, y + 86, 21, 600, MUTED, 1.8)
        put(img, clock(seconds), px - 3, y + 108, 74, 600, WHITE if standing else MUTED, -1.0, True)
        put(img, "video time", right, y + 85, 21, 500, FAINT, align="right")

        blend_mask(img, np.full((1, w - 60), 255, np.uint8), WHITE, px, y + 222, 0.12)
        cells = [("AT STAND", len(standing), WHITE), ("ALERTS", len(active), RED if active else WHITE), ("INCIDENTS", total, WHITE)]
        for k, (label, value, col) in enumerate(cells):
            cx = px + (0, 132, 244)[k]
            put(img, label, cx, y + 240, 20, 600, MUTED, 1.2)
            put(img, str(value), cx - 3, y + 264, 60, 600, col)
        blend_mask(img, np.full((1, w - 60), 255, np.uint8), WHITE, px, y + 354, 0.12)
        put(img, "Prototype. A person checks every flag.", px, y + 367, 20, 500, MUTED)


class MiniMap:
    """The paths as a playbook: the camera view of the pavement, flattened. Not to scale."""

    w, h = 432, 278

    def __init__(self, scene):
        self.s = scene
        self.top = scene.a.camera.get("map_top", 640)
        self.x, self.y = scene.W - MARGIN - self.w, MARGIN
        self.px, self.py = 24, 60
        self.sx = (self.w - 2 * self.px) / scene.W
        self.sy = (self.h - self.py - 24) / (scene.H - self.top)

    def to_map(self, p):
        p = np.asarray(p, float)
        return np.stack([self.x + self.px + p[..., 0] * self.sx, self.y + self.py + np.clip(p[..., 1] - self.top, 0, None) * self.sy], -1)

    def draw(self, img, f, live):
        panel(img, self.x, self.y, self.w, self.h)
        put(img, "MOVEMENT", self.x + self.px, self.y + 18, 21, 600, MUTED, 1.8)
        put(img, "not to scale", self.x + self.w - self.px, self.y + 17, 21, 500, FAINT, align="right")
        for z in self.s.a.camera["zones"]:
            p = self.to_map(z["polygon"])
            hot = any(i.kind == "zone" and i.zone == z["name"] for i in live)
            strokes(img, [list(p) + [p[0]]], RED if hot else WHITE, 1, 0.85 if hot else 0.24)
        reds = {id(t) for i in live for t in i.tracks if i.kind != "fod"}
        for t in self.s.a.tracks:
            if t.start > f:
                continue
            pts = self.s.paths[id(t)][:f - t.start + 1]
            q = self.to_map(pts)
            if t.cls != PERSON and len(q) > 2 and np.linalg.norm(q - q[0], axis=1).max() > 5:
                keep = q[np.r_[True, np.linalg.norm(np.diff(q, axis=0), axis=1) > 0.25]]
                if len(keep) > 2:
                    strokes(img, [keep], ACCENT, 2 if t.cls == AIRCRAFT else 1, 0.75 if t.cls == AIRCRAFT else 0.5)
        for t in self.s.a.tracks:
            if not t.has(f):
                continue
            q = self.to_map(self.s.paths[id(t)][f - t.start])
            hot = id(t) in reds
            d = dot({AIRCRAFT: 6, VEHICLE: 4, PERSON: 3}[t.cls], RED if hot else (ACCENT if t.cls == AIRCRAFT else WHITE))
            blit(img, d, q[0] - d.shape[1] / 2, q[1] - d.shape[0] / 2, 1.0 if t.cls != PERSON or hot else 0.7)
        for i in live:
            if i.kind == "fod":
                q = self.to_map(((i.region[0] + i.region[2]) / 2, i.region[3]))
                d = dot(5, RED)
                blit(img, d, q[0] - d.shape[1] / 2, q[1] - d.shape[0] / 2)


# -------------------------------------------------------------- cards

def base_card(W, H):
    img = np.full((H, W, 3), bgr(INK), np.uint8)
    return img


def title_card(W, H, tagline, t, length):
    img = base_card(W, H)
    a = ease(t / 0.3)
    cy = H // 2 - 70
    put(img, "RAMP REPLAY", W / 2, cy - 66, 104, 700, WHITE, 14, align="centre", alpha=a)
    w = int(220 * ease((t - 0.1) / 0.45))
    if w > 2:
        blend_mask(img, np.full((4, w), 255, np.uint8), ACCENT, (W - w) // 2, cy + 100)
    put(img, tagline, W / 2, cy + 136, 42, 500, MUTED, 0.2, align="centre", alpha=ease((t - 0.15) / 0.3))
    return fade(img, length - t)


def camera_card(W, H, camera, t, length):
    img = base_card(W, H)
    a = ease(t / 0.2)
    put(img, camera["title"], W / 2, H // 2 - 96, 84, 700, WHITE, 0, align="centre", alpha=a)
    w = int(120 * ease(t / 0.35))
    if w > 2:
        blend_mask(img, np.full((4, w), 255, np.uint8), ACCENT, (W - w) // 2, H // 2 + 30)
    put(img, camera["card"], W / 2, H // 2 + 56, 38, 500, MUTED, align="centre", alpha=a)
    return fade(img, length - t)


def fade(img, left, over=0.18):
    k = ease(left / over)
    return img if k >= 1 else (img * k).astype(np.uint8)


def end_card(W, H, stats, t, length):
    img = base_card(W, H)
    a = ease(t / 0.35)
    x0, x1 = 210, W - 210
    put(img, "RAMP REPLAY", x0, 150, 34, 700, WHITE, 5, alpha=a)
    put(img, "Summary of this footage", x1, 151, 32, 500, MUTED, align="right", alpha=a)
    w = int((x1 - x0) * ease(t / 0.6))
    if w > 2:
        blend_mask(img, np.full((1, w), 255, np.uint8), WHITE, x0, 216, 0.2)
        blend_mask(img, np.full((4, min(w, 120)), 255, np.uint8), ACCENT, x0, 214)
    grow = ease(t / 0.9)
    third = (x1 - x0) // 3
    for k, (label, value, kind) in enumerate((
        ("AIRCRAFT TRACKED", stats["aircraft"], "n"), ("INCIDENTS FLAGGED", stats["incidents"], "n"), ("LONGEST STAND TIME", stats["longest"], "t"),
    )):
        shown = f"{round(value * grow)}" if kind == "n" else clock(value * grow)
        x = x0 + third * k
        put(img, label, x, 300, 27, 600, MUTED, 2, alpha=a)
        put(img, shown, x - 5, 338, 150 if kind == "n" else 116, 600, WHITE, -2, True, alpha=a)
        if kind == "t":
            put(img, "video time, from time-lapse", x, 494, 27, 500, MUTED, alpha=a)
    y = 600
    blend_mask(img, np.full((1, x1 - x0), 255, np.uint8), WHITE, x0, y, 0.14 * a)
    for k, (label, value) in enumerate(stats["kinds"]):
        x = x0 + third * k
        put(img, str(value), x, y + 26, 54, 600, WHITE, 0, True, alpha=a)
        put(img, label, x + 26 + 32 * len(str(value)), y + 44, 32, 500, MUTED, alpha=a)
    put(img, "This is a prototype.", x0, 790, 46, 600, WHITE, alpha=ease((t - 0.35) / 0.35))
    put(img, "It flags things for a person to check. It does not replace an inspection.", x0, 852, 40, 500, MUTED, alpha=ease((t - 0.35) / 0.35))
    return fade(img, length - t, 0.35)


# -------------------------------------------------------------- video

class Writer:
    def __init__(self, path, W, H, fps, crf):
        self.p = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
             "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
             "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-g", str(fps), str(path)],
            stdin=subprocess.PIPE,
        )

    def write(self, img):
        self.p.stdin.write(img.tobytes())

    def close(self):
        self.p.stdin.close()
        if self.p.wait():
            raise SystemExit("ffmpeg failed while writing the video")


def render_chunk(job):
    """Draw part of one camera's demo. Lives in this module so a spawned worker can import it."""
    analysis, cfg, root, earlier, path, first, last = job
    cv2.setNumThreads(2)
    scene = Scene(analysis, cfg, earlier)
    scene.root = Path(root)
    fps, n = scene.demo["fps"], scene.pace.frames
    out = Writer(path, scene.W, scene.H, fps, scene.demo["crf"])
    cap = cv2.VideoCapture(str(scene.root / analysis.camera["video"]))
    at, frame = -1, None
    for k in range(first, last):
        t = k / fps
        f = min(int(scene.pace.source(t) * scene.fps + 1e-6), scene.total - 1)
        while at < f - 1 and cap.grab():
            at += 1
        if at < f:
            ok, g = cap.read()
            if ok:
                frame, at = g, at + 1
        img = scene.draw(frame, f, t)
        edge = min(t / 0.2, (n - 1 - k) / fps / 0.2)
        if edge < 1:
            img = (img * ease(edge)).astype(np.uint8)
        out.write(img)
    out.close()
    cap.release()
    return path


def split(frames, fps, parts):
    """Chunk borders on whole seconds, so each part starts on a key frame."""
    step = max(1, -(-frames // (parts * fps))) * fps
    return [(a, min(a + step, frames)) for a in range(0, frames, step)]
