"""Is an engine running? Three clues, each kept with its source.

1. The red anti-collision beacon. Pilots switch it on before start and off after shutdown, so a
   steady red flash near the top of the aircraft means "treat the propeller as live".
2. Flicker at the nose of a parked aircraft, which is what a turning propeller looks like.
3. Moving under its own power, with no vehicle towing it.

A clue counts from the moment it is sure and stops counting as soon as it is gone: a beacon when the
next flash does not come on time, a propeller when the nose goes still. `proof` says when the engine
was last seen to be live, so a flag can wait for proof that is newer than the person's arrival.

Clues 1 and 2 need real-time video of 8 frames a second or more. They have only been shown to work
on simulated video. On a time-lapse they are switched off.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

TURNING, STOPPED = .95, .75    # change from frame to frame over the propeller disc, as a share of the change just outside it
LEAST = .3                    # and at least this much in grey levels
LOOK_S = .8                   # how much video the propeller is judged on
START_S = 2.0                 # a propeller that was still has to flicker this long with nobody at the nose, because a passing person flickers too


@dataclass
class Beacon:
    """A light that has been seen to flash, and where."""
    x: float
    y: float
    reach: float
    period: float
    least: float              # red pixels above the usual that make a flash
    base: float
    last: float               # last flash seen
    unseen: float = 0.0       # seconds since then in which the view of it was blocked
    lit: bool = False
    live: bool = True


class EngineWatch:
    def __init__(self, pose=None, fps=10.0, window_s=6.0, hold_s=4.0, blocked_s=12.0):
        self.pose, self.fps, self.window, self.hold, self.blocked_s = pose, fps, window_s, hold_s, blocked_s
        self.red, self.flicker, self.nose, self.source = {}, {}, {}, {}
        self.crowded, self.began, self.on = {}, {}, {}
        self.beacons, self.turned, self.seen, self.proof = {}, {}, {}, {}

    @property
    def pictures(self):
        return self.fps >= 8 and self.pose is not None

    def look(self, frame, tracks, t):
        """Cheap per-frame sampling. Call on every frame, not only on detector frames."""
        if not self.pictures:
            return
        for a in tracks:
            if a.cls != "aircraft" or a.pos is None:
                continue
            others = [b for b in tracks if b is not a]
            dt = min(t - self.seen.get(a.id, t), 1.0)
            self.seen[a.id] = t
            self._beacon(frame, a, t, dt, others)
            self._propeller(frame, a, t, others)

    # ------------------------------------------------------------ the beacon
    @staticmethod
    def _reds(patch):
        patch = patch.astype(np.int16)
        return (patch[..., 2] > 170) & (patch[..., 2] - np.maximum(patch[..., 0], patch[..., 1]) > 70)

    def _beacon(self, frame, a, t, dt, others):
        if a.moving:
            self.beacons.pop(a.id, None)
        known = self.beacons.get(a.id)
        if known:
            self._watch(frame, known, t, dt, others)
        x0, y0, x1, y1 = a.box
        h = y1 - y0
        x0, x1, y0, y1 = int(max(x0, 0)), int(min(x1, frame.shape[1])), int(max(y0 - .25 * h, 0)), int(max(y0 + .35 * h, 1))
        patch = frame[y0:y1, x0:x1]
        if patch.size == 0:
            return
        reds = self._reds(patch)
        for o in others:                      # a red vest or another beacon in front would confuse it
            bx0, by0, bx1, by1 = o.box
            pad = 2 + .05 * (bx1 - bx0)
            if bx0 - pad < x1 and bx1 + pad > x0 and by0 - pad < y1 and by1 + pad > y0:
                reds[int(max(by0 - pad - y0, 0)):int(max(by1 + pad - y0, 0)), int(max(bx0 - pad - x0, 0)):int(max(bx1 + pad - x0, 0))] = False
        q = self.red.setdefault(a.id, deque())
        q.append((t, int(reds.sum()), float(x1 - x0), (x0, y0), reds))
        while q and t - q[0][0] > self.window:
            q.popleft()
        if (known is None or not known.live) and not a.moving:
            found = self._flashing(a.id)
            if found:
                self.beacons[a.id] = found

    def _watch(self, frame, b, t, dt, others):
        """Follow a beacon whose place is known. It is off when the next flash does not come on time."""
        r = b.reach
        x0, x1, y0, y1 = int(max(b.x - r, 0)), int(b.x + r + 1), int(max(b.y - r, 0)), int(b.y + r + 1)
        if any(o.box[0] < x1 and o.box[2] > x0 and o.box[1] < y1 and o.box[3] > y0 for o in others):
            b.unseen += dt
            b.live = b.live and b.unseen < self.blocked_s
            return
        lit = int(self._reds(frame[y0:y1, x0:x1]).sum()) > b.least
        if lit and not b.lit:
            b.live = b.live or .6 * b.period < t - b.last - b.unseen < 1.5 * b.period      # back on: two flashes in step are enough
            b.last, b.unseen = t, 0.0
        b.lit = lit
        if t - b.last - b.unseen > 1.25 * b.period + .1:
            b.live = False

    def _flashing(self, key):
        """A beacon comes and goes at a steady 40 to 100 a minute. Red paint is always there."""
        q = self.red.get(key)
        if not q or len(q) < 5 or q[-1][0] - q[0][0] < .65 * self.window:
            return None
        times, n, width = np.array([k[0] for k in q]), np.array([k[1] for k in q], float), q[-1][2]
        base, top = np.median(n), np.quantile(n, .97)
        if top - base < 4 + .03 * base:       # video compression makes red paint shimmer by a percent or two
            return None
        on = n > base + .5 * (top - base)
        starts = times[1:][on[1:] & ~on[:-1]]
        if len(starts) < 4 or on.mean() > .5:
            return None
        gaps = np.diff(starts)
        if not (.55 <= np.median(gaps) <= 1.6 and gaps.std() < .3 * gaps.mean() + .05):
            return None
        where = self._where(q, on, top - base)
        return where and Beacon(*where, max(7.0, .035 * width), float(np.median(gaps)), .4 * (top - base), base, float(times[on][-1]))

    @staticmethod
    def _where(q, on, extra):
        """The one spot that is red in the flashes and not between them. None when the extra red wanders, as the light on a passing aircraft or a red vest does."""
        x0, y0 = min(k[3][0] for k in q), min(k[3][1] for k in q)
        h, w = (max(k[3][i] - o + k[4].shape[j] for k in q) for i, j, o in ((1, 0, y0), (0, 1, x0)))
        share = np.zeros((2, h, w), np.float32)
        for k, lit in zip(q, on):
            (x, y), m = k[3], k[4]
            share[int(lit), y - y0:y - y0 + m.shape[0], x - x0:x - x0 + m.shape[1]] += m
        spot = (share[1] / on.sum() - share[0] / (~on).sum()) > .6
        if spot.sum() < .4 * extra:
            return None
        n, labels, stats, middles = cv2.connectedComponentsWithStats(cv2.dilate(spot.astype(np.uint8), np.ones((3, 3), np.uint8)))
        k = 1 + int(np.argmax(stats[1:, 4]))
        return float(middles[k][0] + x0), float(middles[k][1] + y0)

    # ------------------------------------------------------------ the propeller
    def disc(self, a):
        """Middle and radius of the propeller in the picture."""
        hub = self.pose.project((*a.nose, 1.15 * (a.dims[0] if a.dims else 8.3) / 8.3))
        return float(hub[0]), float(hub[1]), max(6.0, .95 * abs(self.pose.project((*a.nose, 2.1))[1] - hub[1]))

    def _propeller(self, frame, a, t, others):
        if a.moving:
            self.nose.pop(a.id, None)
            self.flicker.pop(a.id, None)
            return
        x, y, r = map(int, self.disc(a))
        out = int(1.5 * r)
        if x - out < 0 or y - out < 0 or x + out >= frame.shape[1] or y + out >= frame.shape[0]:
            return
        patch = cv2.resize(cv2.cvtColor(frame[y - out:y + out, x - out:x + out], cv2.COLOR_BGR2GRAY), (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
        yy, xx = np.mgrid[:48, :48]
        clear = np.ones((48, 48), bool)       # the part with nobody in front of it, now and a moment ago
        for o in others:
            if o.cls != "aircraft":
                x0, y0, x1, y1 = (np.asarray(o.box) - (x - out, y - out, x - out, y - out)) * 24 / out
                clear[(xx > x0 - 2) & (xx < x1 + 1) & (yy > y0 - 2) & (yy < y1 + 1)] = False
        if not clear.all():
            self.crowded[a.id] = t
        before = self.nose.get(a.id)
        self.nose[a.id] = patch, clear
        if before is None:
            return
        d, clear = np.hypot(xx - 23.5, yy - 23.5) / 16, clear & before[1]
        disc, around = (d < .94) & (d > .25), d > 1.15
        if (clear & disc).sum() < .3 * disc.sum() or (clear & around).sum() < .3 * around.sum():
            return
        change = np.abs(patch - before[0])
        q = self.flicker.setdefault(a.id, deque())
        q.append((t, float(change[clear & disc].mean()), float(change[clear & around].mean())))
        while q and t - q[0][0] > LOOK_S:
            q.popleft()

    def _turning(self, key, t):
        """True, False, or None when the nose cannot be seen or it is too close to call."""
        q = self.flicker.get(key)
        if not q or t - q[-1][0] > .5 or len(q) < .6 * LOOK_S * self.fps:
            return None
        disc, around = np.median(np.array(q)[:, 1:], 0)       # the middle value, so a jump of the video coder does not count
        share = disc / (around + .1)
        if share < STOPPED or disc < LEAST:
            self.on[key] = False
            self.began.pop(key, None)
            return False
        if self.on.get(key):
            return True if share > TURNING else None
        if share > TURNING and t - self.crowded.get(key, -1e9) > LOOK_S:
            self.on[key] = t - self.began.setdefault(key, t) >= START_S
            return True if self.on[key] else None
        self.began.pop(key, None)
        return None

    # ------------------------------------------------------------ together
    def state(self, tracks, t):
        """{track id: source} for every aircraft with an engine that is live or was a few seconds ago. `proof` says when it was last seen live."""
        out = {}
        for a in tracks:
            if a.cls != "aircraft":
                continue
            towed = any(v.cls == "vehicle" and v.moving and v.pos is not None and a.pos is not None and np.hypot(*(v.pos - a.pos)) < 12 and np.hypot(*(v.vel - a.vel)) < .8 for v in tracks)
            turning, beacon, proof, clue = self._turning(a.id, t), self.beacons.get(a.id), t, None
            if a.moving and not towed:
                clue, self.on[a.id] = "moving under its own power", True
            elif turning:
                self.turned[a.id], clue = t, "propeller flicker"
            elif beacon and beacon.live:
                clue, proof = "beacon", t if beacon.unseen else min(t, beacon.last + .5 * beacon.period)      # it went off at some point between two flashes, so half way is the best guess
            elif turning is None and beacon is None and t - self.turned.get(a.id, -1e9) < self.blocked_s:
                clue = "propeller flicker"    # it was turning when something got in the way, and nothing says it has stopped
            if clue:
                self.source[a.id], self.proof[a.id] = clue, max(proof, self.proof.get(a.id, -1e9))
            if t - self.proof.get(a.id, -1e9) <= self.hold:
                out[a.id] = self.source[a.id]
        return out
