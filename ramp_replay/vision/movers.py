"""Second pair of eyes: finds things that move and that the detector has no name for.

Stock YOLO was never shown a belt loader or a tug. On a calibrated camera, a changed patch of picture
has a real size, so anything the size of a vehicle or a person that moves over the pavement is
reported as a plain "object" or a person. It is a guess from size and movement, and is labelled so.

Stock YOLO also draws one box around a parked aircraft and whoever stands at it, so the people who
matter most to the propeller rule are the ones it loses. For that an aircraft that has come to rest
is learned as part of the background. What moves in front of it after that is somebody else.
"""
from __future__ import annotations

import cv2
import numpy as np

from dataclasses import dataclass, field

from ..core.geom import iou_matrix, share_inside
from .detect import OBJECT, PERSON

SCALE = 3
HOLD_S = dict(person=60.0, object=2700.0)      # how long something that stopped stays known
LEARN_LOOKS = 7                # looks at a parked aircraft before it counts as background
PIN_S = 3.0                    # after this long a thing that stopped keeps its outline
SETTLE_S = 5.0                 # a change that has kept still this long, and that nobody is holding, becomes background too


@dataclass
class Parked:
    """An aircraft that stands still and has become part of the background."""
    box: np.ndarray
    cut: tuple                     # where it is in the small picture
    middle: tuple                  # and the part of that which is mostly fuselage
    under: np.ndarray              # the background without it, for when it leaves
    glow: float                    # how light it was then
    looks: list = field(default_factory=list)
    ready: bool = False


class MoverWatch:
    def __init__(self, calibration, pose, size, learn=.01):
        self.cal, self.pose, self.learn = calibration, pose, learn
        self.w, self.h = size[0] // SCALE, size[1] // SCALE
        self.back, self.count, self.before, self.held = None, 0, None, []
        self.glow, self.shade = 1.0, .57
        self.there = set()             # parked aircraft that still look the way they did when they were learned
        self.parked, self.calm, self.restless = {}, np.zeros((self.h, self.w), np.float32), np.zeros((self.h, self.w), np.float32)
        ys, xs = np.mgrid[0:self.h:8, 0:self.w:8]
        g = calibration.to_ground(np.column_stack([xs.ravel(), ys.ravel()]) * SCALE + SCALE / 2)
        near = np.isfinite(g).all(1) & (np.hypot(*(g - pose.position[:2]).T) < 75)
        self.ground = cv2.resize(near.reshape(xs.shape).astype(np.uint8), (self.w, self.h), interpolation=cv2.INTER_NEAREST) > 0

    def __call__(self, frame, known, t=0.0, planes=(), discs=(), followed=()):
        """Returns rows like a detector's.

        known: (box, is it an aircraft) for everything the detector sees in this picture, and for every aircraft that is tracked.
        followed: boxes of people and vehicles that are tracked. They can be kept alive here, but never doubled.
        planes: tracks of aircraft that stand still. discs: (x, y, radius) of their propellers.
        """
        lab = cv2.cvtColor(cv2.resize(frame, (self.w, self.h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.float32)
        if self.back is None:
            self.back, self.before = lab.copy(), lab
            return np.zeros((0, 6), np.float32)
        gain = (cv2.blur(lab[..., 0], (121, 121)) + 1) / (cv2.blur(self.back[..., 0], (121, 121)) + 1)
        now = lab.copy()
        now[..., 0] /= np.clip(gain, .3, 3)
        d = now - self.back
        colour = np.hypot(d[..., 1], d[..., 2])
        size = np.sqrt((.7 * d[..., 0]) ** 2 + colour ** 2)
        # A shadow is a moderate, colourless darkening. Leave it out so sizes are of the thing itself.
        ratio = (now[..., 0] + 1) / (self.back[..., 0] + 1)
        shadow = (ratio > max(.42, self.shade - .15)) & (ratio < .97) & (colour < 7)
        if (shadow & (ratio < .93)).sum() > 500:      # how dark shadows are today. A grey truck bed is darker still
            n, edges = np.histogram(ratio[shadow & (ratio < .93)], 27, (.39, .93))
            self.shade += .05 * (edges[n.argmax()] + .01 - self.shade)
        mask = (size > 13 + 2 * self.restless) & ~shadow & self.ground
        flicker = np.abs(lab - self.before).max(-1)
        moving = flicker > 9
        self.there = {k for k, p in self.parked.items() if p.ready and mask[p.middle].mean() < .5}
        self._park(now, planes, known)
        for x, y, r in discs:                  # a turning propeller: learn how much it flickers, and ask for more than that
            cut = slice(max(int((y - r) / SCALE), 0), int((y + r) / SCALE) + 1), slice(max(int((x - r) / SCALE), 0), int((x + r) / SCALE) + 1)
            self.restless[cut] += .1 * (np.minimum(flicker[cut], 40) - self.restless[cut])      # from look to look, so that somebody standing there is not taken for flicker
        known = [(b, a) for b, a in known if not (a and self._is_parked(b))]
        self.before, self.count = lab, self.count + 1
        rate = max(self.learn, 1 / (self.count + 1)) if self.count < 15 else self.learn
        self.calm = np.where(moving, 0, self.calm + 1)
        settled = self.calm > SETTLE_S * 5
        rate = np.where(shadow & (size > 6), .01 * rate, rate)      # the shade of a parked truck is not the pavement, and would look like a thing when the truck leaves
        kept = self._kept()
        plain = ~mask & ~shadow & ~kept & self.ground
        before = self.back[..., 0][plain].mean() if plain.any() else 1.0
        self.back += np.where(mask, np.where(settled, .15, rate * .12), rate)[..., None] * np.where(kept[..., None], 0, lab - self.back)
        glow = (self.back[..., 0][plain].mean() if plain.any() else 1.0) / max(before, 1e-3)
        self.glow *= glow                      # pavement under a standing truck gets darker and lighter with the rest, unseen
        kept |= shadow & (size > 6)
        self.back[..., 0] = np.where(kept, self.back[..., 0] * glow, self.back[..., 0])
        if self.count < 8:
            return np.zeros((0, 6), np.float32)
        m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m)
        out, held = [], []
        for k in self._together(stats, labels, followed, moving):
            x, y, w, h, area = stats[k]
            if area < 30:
                continue
            cells = labels[y:y + h, x:x + w] == k
            box = np.array([x, y, x + w, y + h], float) * SCALE
            if not moving[y:y + h, x:x + w][cells].mean() > .06:
                old = next((q for q in self.held if iou_matrix(box[None], q[0][None])[0, 0] > .6), None)
                if old is None:                # run together with a propeller that started next to it, or partly the colour of the ground in a new light
                    old = next((q for q in self.held if share_inside(q[0], box) > .7 and w * h * SCALE ** 2 < 3 * np.prod(q[0][2:] - q[0][:2])
                                or t - q[2] > PIN_S and share_inside(box, q[0]) > .8 and w * h * SCALE ** 2 > .25 * np.prod(q[0][2:] - q[0][:2])), None)
                    box = box if old is None else old[0]
                elif t - old[2] > PIN_S:       # it stands still, so its outline does too. Following a shrinking one would let it fade away
                    box = old[0]
                if old is None or t - old[2] > HOLD_S["person" if old[1] == PERSON else "object"] or not self._stands_out(now, x, y, w, h, cells):
                    continue
                held.append((.9 * old[0] + .1 * box, old[1], old[2]))
                if not self._explained(box, known):
                    out.append([*box, self._sure(box, followed), old[1]])
                continue
            if self._is_propeller(box, discs) or self._passing(box, moving, t) or self._sets_off(box):
                continue
            foot = self.cal.to_ground([((box[0] + box[2]) / 2, box[3])])[0]
            if not np.isfinite(foot).all():
                continue
            wide = (box[2] - box[0]) / self.cal.pixels_per_metre([foot])[0][0]
            tall = self.pose.height_at(foot, box[1])
            cls = PERSON if .35 <= wide <= 1.3 and 1.25 <= tall <= 2.3 else OBJECT if 1.5 <= wide <= 12 and 1.0 <= tall <= 5 and area / (w * h) > .35 else None
            if cls is None:
                continue
            held.append((box, cls, t))         # remembered even when the detector sees it now, because the detector may lose it when it stops
            if not self._explained(box, known):
                out.append([*box, self._sure(box, followed), cls])
        for q in self.held:                    # not found by itself this time, as when somebody walks past in front of it
            if any(iou_matrix(q[0][None], r[0][None])[0, 0] > .3 for r in held):
                continue                       # it moved on, and is remembered where it is now
            x0, y0, x1, y1 = (q[0] / SCALE).astype(int)
            there = t - q[2] > PIN_S and t - q[2] < HOLD_S["person" if q[1] == PERSON else "object"] and mask[max(y0, 0):y1, max(x0, 0):x1].mean() > .25
            if there and not self._explained(q[0], known):
                out.append([*q[0], self._sure(q[0], followed), q[1]])
            if there or t - q[2] < PIN_S:
                held.append(q)
        self.held = held
        return np.array(out, np.float32).reshape(-1, 6)

    # ------------------------------------------------------------ parked aircraft
    def _park(self, now, planes, known):
        """Learn aircraft that came to rest, and put the old background back when they leave."""
        here = {a.id for a in planes}
        for k in [k for k in self.parked if k not in here]:
            p = self.parked.pop(k)
            self.back[p.cut] = p.under * np.array([self.glow / p.glow, 1, 1], np.float32)
            self.restless[p.cut] = 0
        for a in planes:
            p = self.parked.get(a.id)
            if p is None:
                w, h = a.box[2] - a.box[0], a.box[3] - a.box[1]
                x0, y0, x1, y1 = (np.array([a.box[0] - .06 * w, a.box[1] - .12 * h, a.box[2] + .06 * w, a.box[3] + .1 * h]) / SCALE).round().astype(int)
                cut = slice(max(y0, 0), max(y1, 1)), slice(max(x0, 0), max(x1, 1))
                xm, ym = (a.box[0] + a.box[2]) / 2 / SCALE, (a.box[1] + a.box[3]) / 2 / SCALE
                middle = slice(max(int(ym - .3 * h / SCALE), 0), int(ym + .3 * h / SCALE) + 2), slice(max(int(xm - .12 * w / SCALE), 0), int(xm + .12 * w / SCALE) + 2)
                p = self.parked[a.id] = Parked(a.box.copy(), cut, middle, self.back[cut].copy(), self.glow)
            if p.ready:
                continue
            look = now[p.cut].copy()
            for box, plane in known:           # somebody in front of it is not part of it
                if not plane:
                    x0, y0, x1, y1 = (np.asarray(box) / SCALE).astype(int) - np.array([p.cut[1].start, p.cut[0].start] * 2)
                    look[max(y0 - 2, 0):max(y1 + 3, 0), max(x0 - 2, 0):max(x1 + 3, 0)] = np.nan
            p.looks.append(look)
            if len(p.looks) >= LEARN_LOOKS:
                stack = np.stack(p.looks)
                seen = np.isfinite(stack).sum(0)[..., 0] >= 3
                stack[:, ~seen] = 0
                usual = np.nanmedian(stack, 0)
                self.back[p.cut] = np.where(seen[..., None], usual, self.back[p.cut])
                self.restless[p.cut] = np.where(seen, np.nanmedian(np.abs(stack - usual), 0).max(-1), 0)       # a turning propeller never looks the same twice
                p.ready, p.looks = True, []

    def _is_parked(self, box):
        """Is this aircraft box one that the background holds already, perhaps stretched around somebody next to it?"""
        b = np.asarray(box, float)
        return any(p.ready and (iou_matrix(b[None], p.box[None])[0, 0] > .5 or share_inside(p.box, b) > .8) for p in self.parked.values())

    @staticmethod
    def _sure(box, followed):
        """Enough to start a track, or only to keep one going when something is tracked there already."""
        return .40 if any(share_inside(box, b) > .25 or share_inside(b, box) > .25 for b in followed) else .48

    @staticmethod
    def _is_propeller(box, discs):
        """A propeller that starts or stops changes the picture too, but all of it within its own disc."""
        for x, y, r in discs:
            r = 1.25 * r
            if share_inside(box, (x - r, y - r, x + r, y + r)) > .75:
                return True
        return False

    @staticmethod
    def _explained(box, known):
        """Is this part of something that has a name? A thing that stands clearly nearer the camera than an aircraft is not part of it."""
        for b, aircraft in known:
            if aircraft and box[3] > b[3] + .12 * (b[3] - b[1]) and share_inside(box, b) < .85 and share_inside(b, box) < .7:
                continue
            if share_inside(box, b) > .35 or share_inside(b, box) > .5:
                return True
        return False

    def _sets_off(self, box):
        """A change as large as the parked aircraft it covers is that aircraft starting to move."""
        return any(p.ready and share_inside(p.box, box) > .5 for p in self.parked.values())

    def _passing(self, box, moving, t):
        """Somebody walks by in front of something that stands still: the outline grows on one side or two, and keeps its place on the others."""
        for q, _, since in self.held:
            if t - since > PIN_S and share_inside(q, box) > .8:
                x0, y0, x1, y1 = np.maximum(q / SCALE, 0).astype(int)
                shift = np.abs(box - q) / SCALE
                if (shift <= 2).sum() >= 2 and shift.max() > 3 and moving[y0:y1, x0:x1].mean() < .35:
                    return True
        return False

    def _together(self, stats, labels, followed, moving):
        """Parts within the outline of one thing that is followed already belong together, as the cab and the bed of a truck whose tank is the colour of the ground. Returns the parts that are left."""
        left = [k for k in range(1, len(stats)) if stats[k][4] >= 30]
        boxes = {k: np.array([stats[k][0], stats[k][1], stats[k][0] + stats[k][2], stats[k][1] + stats[k][3]], float) for k in left}
        for b in followed:
            b = np.asarray(b, float) / SCALE
            w, h = b[2] - b[0], b[3] - b[1]
            if w * h < 400 or h > 1.5 * w:     # only large things come in parts. People do not
                continue
            b = b + np.array([-.12 * w, -.12 * h, .12 * w, .12 * h])
            parts = [k for k in left if share_inside(boxes[k], b) > .8 and moving[labels == k].mean() > .06]
            if len(parts) > 1:
                first, all_of = parts[0], np.array([boxes[k] for k in parts])
                for k in parts[1:]:
                    labels[labels == k] = first
                    left.remove(k)
                x0, y0, x1, y1 = *all_of[:, :2].min(0), *all_of[:, 2:].max(0)
                stats[first] = x0, y0, x1 - x0, y1 - y0, sum(int(stats[k][4]) for k in parts)
                boxes[first] = np.array([x0, y0, x1, y1])
        return left

    def _kept(self):
        """Where something stands that must not fade into the background."""
        m = np.zeros((self.h, self.w), np.uint8)
        for box, *_ in self.held:
            x0, y0, x1, y1 = (box / SCALE).astype(int)
            m[max(0, y0):y1, max(0, x0):x1] = 1
        return m > 0

    def _stands_out(self, now, x, y, w, h, cells):
        """A thing that is there has edges now. Where a thing has left, the edges are in the remembered background instead."""
        rim = cells & ~cv2.erode(cells.astype(np.uint8), np.ones((3, 3), np.uint8), borderValue=0).astype(bool)
        edge = lambda img: cv2.morphologyEx(img[y:y + h, x:x + w, 0], cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))[rim].mean()
        return edge(now) > edge(self.back)
