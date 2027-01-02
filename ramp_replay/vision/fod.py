"""Possible FOD: something small that was not on the pavement before, sits still, and nobody is with it.

This compares the pavement with how it looked when clear. It cannot name what it found. Slow changes
of light are divided out, shadows are recognised by the pavement texture still showing through, and
big flat patches are treated as wet pavement. Small grey things far away are missed, and
`canary.py` measures exactly how small and how far.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..core.geom import inside

CONFIG = dict(every_s=1.0, learn_s=4.0, still_s=4.0, clear_s=2.0, leave_m=2.0, owner_s=8.0, min_change=8.0, noise_gain=5.0, min_px=10, min_m=.02, max_m=1.4,
              flat_m=1.0, tall_m=.9, same_spot_m=.6, adapt=.03, shadow_texture=.75, light_doubt=1.2, steady=9.0, pad_px=8,
              wing_m=9.0, wing_s=90.0, wing_change=16.0)


def _size(d):
    """How big a change of colour is, with brightness counting a little less."""
    light, a, b = cv2.split(d)
    return np.sqrt(.64 * light * light + a * a + b * b)


def _largest(d):
    a, b, c = cv2.split(np.abs(d))
    return cv2.max(cv2.max(a, b), c)


@dataclass
class Find:
    id: int
    at: tuple                     # pavement metres, or pixels when uncalibrated
    box: tuple
    first: float
    flagged: float
    size_m: float | None
    contrast: float
    owner: int | None
    owner_class: str | None
    last: float = 0.0
    gone: float | None = None
    expected: str = ""
    extra: dict = field(default_factory=dict)


class FodWatch:
    def __init__(self, area_px, calibration=None, expected=(), config=None, person_height=None, pose=None, size=None):
        """area_px: polygons of pavement to watch, in pixels. They may run past the picture when its size is given. expected: (name, polygon) where gear is meant to be, in the camera's own units."""
        self.cfg = {**CONFIG, **(config or {})}
        pts = np.concatenate([np.asarray(a, float) for a in area_px])
        self.x0, self.y0 = np.maximum(pts.min(0), 0).astype(int)
        x1, y1 = np.ceil(pts.max(0) if size is None else np.minimum(pts.max(0), size)).astype(int)
        self.shape = (int(y1 - self.y0), int(x1 - self.x0))
        mask = np.zeros(self.shape, np.uint8)
        for a in area_px:
            cv2.fillPoly(mask, [np.round(np.asarray(a) - (self.x0, self.y0)).astype(np.int32)], 1)
        self.pose = pose
        self.pavement, self.cal, self.expected, self.person_height = mask > 0, calibration, expected, person_height
        self.samples, self.ref, self.noise, self.seen = [], None, None, None
        self.age = np.zeros(self.shape, np.float32)
        self.born = np.zeros(self.shape, np.float32)
        self.memory = None
        self.looks, self.planes = 0, {}
        self.last_t, self.visits, self.finds, self.next_id, self.recent = None, [], [], 1, []
        self.tall, self.standing = [], []          # as tall as a person, and named by nobody. Used for blurring

    # ------------------------------------------------------------ pixels
    def _view(self, frame):
        h, w = self.shape
        lab = cv2.cvtColor(frame[self.y0:self.y0 + h, self.x0:self.x0 + w], cv2.COLOR_BGR2LAB).astype(np.float32)
        return cv2.GaussianBlur(lab, (0, 0), .8)

    def _hidden(self, tracks, boxes=(), discs=()):
        m, pad = np.zeros(self.shape, np.uint8), self.cfg["pad_px"]
        for x, y, r in discs:                 # a propeller that starts changes what is seen through it
            cv2.circle(m, (int(x - self.x0), int(y - self.y0)), int(1.35 * r + pad), 1, -1)
        for tr in tracks:
            b = np.asarray(tr.box) - (self.x0, self.y0, self.x0, self.y0)
            grow = pad + .05 * (b[2] - b[0])
            cv2.rectangle(m, (int(b[0] - grow), int(b[1] - pad)), (int(b[2] + grow), int(b[3] + pad + (.22 if tr.cls == "aircraft" else .12) * (b[3] - b[1]))), 1, -1)     # a propeller and its shadow reach below an aircraft's box
        for b in boxes:                       # seen in this very picture, whatever the tracker makes of it
            x0, y0, x1, y1 = np.asarray(b) - (self.x0, self.y0, self.x0, self.y0)
            cv2.rectangle(m, (int(x0 - pad), int(y0 - pad)), (int(x1 + pad), int(y1 + pad)), 1, -1)
        return m > 0

    def _learn(self, lab, hidden):
        v = lab.copy()
        v[hidden] = np.nan
        self.samples.append(v)
        stack = np.stack(self.samples)
        if len(self.samples) < max(4, self.cfg["learn_s"] / self.cfg["every_s"]):
            return
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.ref = np.nanmedian(stack, 0)
                self.noise = np.nanmedian(np.abs(stack - self.ref), 0).max(-1) * 1.5 + .6
        self.seen = ~np.isnan(self.ref[..., 0])
        self.ref = np.nan_to_num(self.ref)
        self.noise = np.nan_to_num(self.noise, nan=2.0)
        self.memory, self.samples = self.ref.copy(), []

    def _level(self, lab, hidden):
        """Divide out slow changes of light, such as a cloud, by comparing wide neighbourhoods."""
        ok = (self.seen & ~hidden & self.pavement).astype(np.float32)
        small = lambda m: cv2.resize(m, None, fx=.125, fy=.125, interpolation=cv2.INTER_AREA)
        blur = lambda m: cv2.blur(small(m), (25, 25))
        weight, few, share = blur(ok), .03, max(float(ok.mean()), 1e-6)      # with little open pavement nearby, the light of the whole picture decides
        level = lambda m: (blur(m * ok) + few * float((m * ok).mean()) / share) / (weight + few)
        usual = level(self.ref[..., 0])
        gain = (level(lab[..., 0]) + 1) / (usual + 1)
        gain = cv2.resize(gain, (self.shape[1], self.shape[0]), interpolation=cv2.INTER_LINEAR)
        out = lab.copy()
        out[..., 0] /= np.clip(gain, .2, 5)
        usual = cv2.resize(usual, (self.shape[1], self.shape[0]), interpolation=cv2.INTER_LINEAR)
        self.doubt = self.cfg["light_doubt"] * np.abs(gain - 1) * np.abs(self.ref[..., 0] - usual)      # white paint and dark stains do not dim in step with the concrete
        return out

    def change(self, lab, hidden):
        """Where the pavement differs from its clear self by more than noise, and the levelled picture."""
        now = self._level(lab, hidden)
        d = now - self.ref
        size = _size(d)
        size[hidden | ~self.seen | ~self.pavement] = 0
        need = np.maximum(self.cfg["min_change"], self.cfg["noise_gain"] * self.noise) + self.doubt
        self.covered = hidden
        self.faint = size > .5 * need        # the wider, weaker change a strong spot may belong to
        return size > need, now

    # ------------------------------------------------------------ shapes
    def _ground(self, px):
        return self.cal.to_ground([px])[0] if self.cal else np.array(px, float)

    def _size(self, x, y, w, h):
        """Widest extent in metres, or None when uncalibrated."""
        if not self.cal:
            return None
        foot = self._ground((x + w / 2, y + h))
        across, _ = self.cal.pixels_per_metre([foot])
        return float(max(w, h * .8) / across[0])

    def blobs(self, mask, now):
        """Compact changed spots that could be an object: (x, y, w, h in full picture pixels, size, contrast, cells)."""
        m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        wide = cv2.morphologyEx(self.faint.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        _, region, whole, _ = cv2.connectedComponentsWithStats(cv2.dilate(wide, np.ones((5, 7), np.uint8)), connectivity=8)
        out, self.tall = [], []
        for k in range(1, n):
            x, y, w, h, area = stats[k]
            if area < self.cfg["min_px"] or area / (w * h) < .25:
                continue
            if min(w, h) == 1 and max(w, h) > 15:
                continue                      # a line one pixel thin is the edge of a crack or of paint that shimmers
            size = self._size(x + self.x0, y + self.y0, w, h)
            if self.pose is not None and h > w and h > 12 and size > .4:
                if .9 < self.pose.height_at(self._ground((x + self.x0 + w / 2, y + self.y0 + h)), y + self.y0) < 2.6:
                    self.tall.append([x + self.x0, y + self.y0, x + self.x0 + w, y + self.y0 + h])
            if size is None:
                unit = self.person_height(y + h + self.y0) if self.person_height else 80
                if not .10 <= max(w, h) / unit <= .9:
                    continue
            elif not self.cfg["min_m"] <= size <= self.cfg["max_m"]:
                continue
            cells = labels[y:y + h, x:x + w] == k
            part_of = np.bincount(region[y:y + h, x:x + w][cells]).argmax()
            if part_of:                       # a fragment of a puddle or of a half-seen aircraft
                bx, by, bw, bh = whole[part_of][:4]
                big = self._size(bx + self.x0, by + self.y0, bw - 6, bh - 4)
                if (big is not None and big > self.cfg["max_m"] and bw * bh > 5 * w * h) or (big is None and bw * bh > 12 * w * h + 900):
                    continue
            if self._is_shadow(now, x, y, w, h, cells, size) or not self._added(now, x, y, w, h, cells):
                continue
            d = (now[y:y + h, x:x + w] - self.ref[y:y + h, x:x + w])[cells]
            if part_of and bw * bh < 12 * w * h:      # the steady core is smaller than the thing, so measure all of it
                size = max(size or 0, big or 0) or None
            if self.pose is not None and size is not None and size > .5:
                foot = self._ground((x + self.x0 + w / 2, y + self.y0 + h))
                if self.pose.height_at(foot, (by if part_of else y) + self.y0) > self.cfg["tall_m"]:
                    continue                  # as tall as this it is a person or a cart nobody recognised
            if size is not None and size > self.cfg["flat_m"] and np.hypot(*np.abs(d[:, 1:]).mean(0)) < 6:
                continue                      # wide, dark and colourless is wet pavement or a stain
            out.append((x + self.x0, y + self.y0, w, h, size, float(np.linalg.norm(d, axis=1).mean()), (slice(y, y + h), slice(x, x + w), cells)))
        return out

    def _is_shadow(self, now, x, y, w, h, cells, size=None):
        """A shadow darkens without changing colour and the concrete still shows through it."""
        a, b = now[y:y + h, x:x + w], self.ref[y:y + h, x:x + w]
        p, q = a[cells], b[cells]
        ratio = (p[:, 0].mean() + 1) / (q[:, 0].mean() + 1)
        green_red, blue_yellow = (p[:, 1:] - q[:, 1:]).mean(0)
        if np.hypot(green_red, blue_yellow) > (10 if blue_yellow < 0 and abs(green_red) < 3 else 7):       # the open sky lights a shadow a little blue
            return False
        each = (p[:, 0] + 1) / (q[:, 0] + 1)
        even = np.subtract(*np.percentile(each, (80, 20))) < .09 * max(ratio, 1)
        if size is not None and size > .2 and even and (.45 < ratio < .9 or 1.1 < ratio < 2.2):
            return True                       # the same share darker all over, as the tip of a wing's shadow is, or lighter, where a shadow used to be
        if ratio > .97:
            return False
        if self.covered[max(0, y - 10):y + h + 10, max(0, x - 14):x + w + 14].any():
            return True                       # grey and dark right against an object is its own shadow
        if cells.sum() < 40:
            return False
        u, v = p[:, 0] - p[:, 0].mean(), q[:, 0] - q[:, 0].mean()
        return float((u * v).sum() / np.sqrt((u * u).sum() * (v * v).sum() + 1e-6)) > self.cfg["shadow_texture"] and v.std() > .8

    def _added(self, now, x, y, w, h, cells):
        """True when the spot stands out from its surroundings more than it used to, so something came rather than went."""
        m = max(w, h, 4)
        sl = slice(max(0, y - m), y + h + m), slice(max(0, x - m), x + w + m)
        spot = np.zeros(now[sl].shape[:2], bool)
        oy, ox = y - sl[0].start, x - sl[1].start
        spot[oy:oy + h, ox:ox + w] = cells
        ring = ~cv2.dilate(spot.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        if ring.sum() < 8:
            return True
        stand_out = lambda img: np.linalg.norm(img[sl][spot].mean(0) - np.median(img[sl][ring], 0))
        return stand_out(now) > 1.3 * stand_out(self.ref)

    # ------------------------------------------------------------ time
    def update(self, frame, tracks, t, boxes=(), discs=()):
        """Returns (new finds, finds that were picked up)."""
        if self.last_t is not None and t - self.last_t < self.cfg["every_s"] - 1e-6:
            return [], []
        dt = 0 if self.last_t is None else t - self.last_t
        self.last_t = t
        lab, hidden = self._view(frame), self._hidden(tracks, boxes, discs)
        for tr in tracks:
            if tr.cls == "aircraft" and self.cal and tr.pos is not None:
                self.planes[tuple(np.round(tr.pos).astype(int))] = t
            elif tr.cls != "aircraft":
                self.visits.append((t, tr.id, tr.cls, self._foot(tr)))
        self.visits = [v for v in self.visits if t - v[0] <= self.cfg["owner_s"] + self.cfg["still_s"] + 20]
        if self.ref is None:
            self._learn(lab, hidden)
            return [], []
        fresh = ~self.seen & ~hidden & self.pavement       # pavement that was covered on day one
        if fresh.any():                                    # remember it in the light of the reference and not in today's cloud
            self.ref[fresh] = self._level(lab, hidden)[fresh]
            self.seen[fresh] = True
        mask, now = self.change(lab, hidden)
        self.blobs(mask, now)
        self.standing = self.tall
        if mask[self.pavement].mean() > .35:               # the whole picture changed, so start again
            self.ref, self.samples, self.age[:] = None, [], 0
            return [], []
        self.recent = (self.recent + [(lab, hidden)])[-3:]
        steady = _largest(now - self.memory) < self.cfg["steady"]
        start = mask & (~steady | (self.age == 0))
        self.age[mask & steady & (self.age > 0)] += dt
        self.age[start], self.born[start] = 1e-3, t
        cv2.copyTo(now, start.astype(np.uint8), self.memory)
        self.age[~mask & ~hidden] = 0
        quick = self.blobs((self.age >= self.cfg["still_s"]) & mask, now)
        calm = ~mask & ~hidden & self.seen
        for f in self.finds:
            if f.gone is None:
                x0, y0, x1, y1 = np.array(f.box) - (self.x0, self.y0, self.x0, self.y0)
                calm[max(y0 - 2, 0):y1 + 2, max(x0 - 2, 0):x1 + 2] = False
        self.looks += 1
        cv2.accumulateWeighted(now, self.ref, max(self.cfg["adapt"], 1 / (self.looks + 4)), calm.astype(np.uint8))
        new = []
        for x, y, w, h, size, contrast, (sy, sx, cells) in quick:
            at = self._ground((x + w / 2, y + h))
            if not np.isfinite(at).all() or any(f.gone is None and self._apart(f.at, at) < self._reach(self.cfg["same_spot_m"], y + h) + (f.size_m or 0) / 2 for f in self.finds):
                continue
            if self._someone_near(at, t, y + h) or self._wing_shadow(at, t, contrast, (now - self.ref)[sy, sx][cells]):
                continue
            born = float(np.median(self.born[sy, sx][cells]))
            owner = self._owner(at, born, y + h)
            f = Find(self.next_id, tuple(map(float, at)), (int(x), int(y), int(x + w), int(y + h)), born, t, size, contrast, *(owner or (None, None)), last=t)
            f.expected = next((n for n, poly in self.expected if inside(poly, *at)), "")
            self.next_id += 1
            self.finds.append(f)
            new.append(f)
        return new, self._cleared(mask, hidden, t)

    def _cleared(self, mask, hidden, t):
        gone = []
        for f in self.finds:
            if f.gone is not None:
                continue
            x0, y0, x1, y1 = np.array(f.box) - (self.x0, self.y0, self.x0, self.y0)
            sl = slice(y0, y1), slice(x0, x1)
            if hidden[sl].any() or mask[sl].mean() > .12:
                f.last = t
            elif t - f.last > 3:
                f.gone = f.last
                gone.append(f)
        return gone

    def _foot(self, tr):
        return tuple(tr.pos) if self.cal and tr.pos is not None else ((tr.box[0] + tr.box[2]) / 2, tr.box[3])

    def _reach(self, metres, row):
        return metres if self.cal else metres / 1.75 * (self.person_height(row) if self.person_height else 80)

    @staticmethod
    def _apart(a, b):
        return float(np.hypot(a[0] - b[0], a[1] - b[1]))

    def _someone_near(self, at, t, row):
        return any(t - v[0] <= self.cfg["clear_s"] and self._apart(v[3], at) < self._reach(self.cfg["leave_m"] + (1.5 if v[2] == "vehicle" else 0), row) for v in self.visits)

    def _wing_shadow(self, at, t, contrast, d):
        """Scraps of shadow come and go with every aircraft, so beside one a faint and colourless change is not enough."""
        if contrast >= self.cfg["wing_change"] or np.hypot(*d[:, 1:].mean(0)) > 9:
            return False
        self.planes = {p: last for p, last in self.planes.items() if t - last < self.cfg["wing_s"]}
        return any(self._apart(p, at) < self.cfg["wing_m"] for p in self.planes)

    def _owner(self, at, born, row):
        near = [(self._apart(v[3], at), v[1], v[2]) for v in self.visits if born - self.cfg["owner_s"] <= v[0] <= born + 2]
        near = [n for n in near if n[0] < self._reach(self.cfg["leave_m"] + (2 if n[2] == "vehicle" else 0), row)]
        return min(near)[1:] if near else None
