"""Decides which aircraft in the picture is which ADS-B aircraft, and says so only when it is clear.

Evidence builds up second by second while an aircraft moves. Every pair of a track and an address
gets a score, and a name is given only when one pair clearly beats all others. An address that is
in two places at once is split and never named with confidence. Aircraft the receiver never hears
stay "no ADS-B heard", and aircraft the camera cannot see stay "ADS-B only".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .feeds import STALE_S

SIGMA = {11: 1.5, 10: 3.0, 9: 4.0, 8: 15.0}      # metres, one sigma, by reported accuracy class
NAME_AT, DROP_AT, LEAD = 3.0, -3.0, 2.5


@dataclass
class Anchor:
    """Ties the pavement frame to the map: where (0, 0) is, and the true bearing of the y axis."""
    lat: float
    lon: float
    bearing: float = 0.0

    def to_ground(self, lat, lon):
        east = np.radians(lon - self.lon) * 6378137.0 * np.cos(np.radians(self.lat))
        north = np.radians(lat - self.lat) * 6356752.0
        b = np.radians(self.bearing)
        return np.array([east * np.cos(b) - north * np.sin(b), east * np.sin(b) + north * np.cos(b)])


@dataclass
class Heard:
    """One physical aircraft as the receiver sees it. A shared address gives several of these."""
    key: str
    hex: str
    report: object
    pos: np.ndarray
    first: float
    history: list = field(default_factory=list)   # [(t, pos)]
    duplicate: bool = False
    anonymous: bool = False

    def at(self, t):
        h = self.history
        if not h or t > h[-1][0] + 3 or t < h[0][0] - 1:
            return None
        if t >= h[-1][0] or len(h) == 1:
            v = (h[-1][1] - h[-2][1]) / max(h[-1][0] - h[-2][0], .5) if len(h) > 1 else 0
            return h[-1][1] + v * (t - h[-1][0])
        times = np.array([a for a, _ in h])
        return np.array([np.interp(t, times, [p[k] for _, p in h]) for k in (0, 1)])


@dataclass
class Identity:
    track: int
    key: str
    hex: str
    flight: str
    reg: str
    type: str
    confidence: float
    last_heard: float
    duplicate: bool = False

    def label(self):
        return self.flight or self.reg or self.hex


class Fusion:
    def __init__(self, anchor, offset=0.0, reach=140.0):
        """offset: seconds the receiver's clock runs ahead of the camera's."""
        self.anchor, self.offset, self.reach = anchor, offset, reach
        self.heard, self.score, self.names, self.log, self.ever = {}, {}, {}, [], set()

    # ------------------------------------------------------------ receiver side
    def hear(self, now, reports):
        now -= self.offset
        for r in reports:
            t = r.t - self.offset
            if now - t > STALE_S:
                continue
            pos = self.anchor.to_ground(r.lat, r.lon)
            self._place(r, t, pos)
        self.heard = {k: h for k, h in self.heard.items() if now - h.history[-1][0] < 60}
        counts = {}
        for h in self.heard.values():
            counts[h.hex] = counts.get(h.hex, 0) + 1
        for h in self.heard.values():
            h.duplicate = counts[h.hex] > 1

    def _place(self, r, t, pos):
        same = [h for h in self.heard.values() if h.hex == r.hex]
        for h in same:
            dt = max(t - h.history[-1][0], .5)
            if np.hypot(*(pos - h.history[-1][1])) <= 60 + 130 * dt and not (h.report.flight and r.flight and h.report.flight != r.flight):
                if t > h.history[-1][0]:
                    h.history = [x for x in h.history if t - x[0] < 30] + [(t, pos)]
                    h.report, h.pos = r, pos
                return
        # Nothing with this address could have got here in time. It is a second aircraft using the address.
        key = r.hex if not same else f"{r.hex}#{len(same) + 1}"
        while key in self.heard:
            key += "'"
        new = Heard(key, r.hex, r, pos, t, [(t, pos)], bool(same), r.anonymous)
        if new.duplicate:
            for h in same:
                h.duplicate = True
            self.log.append((t, "duplicate", r.hex, f"address {r.hex} is used by two aircraft at once"))
        self.heard[key] = new

    # ------------------------------------------------------------ matching
    def update(self, planes, t):
        """planes: aircraft tracks with a pavement position. Returns {track id: Identity}."""
        near = {k: h for k, h in self.heard.items() if h.report.ground or (h.report.altitude is None and (h.report.speed or 0) < 30)}
        for a in planes:
            for k, h in near.items():
                p = h.at(t)
                if p is None or np.hypot(*p) > self.reach:
                    continue
                s = np.hypot(SIGMA.get(h.report.nac_p, 15.0), a.sigma)
                d = float(np.hypot(*(p - a.pos)))
                # Log-odds of "same aircraft" against "some other spot within 60 m". Errors last, so each second counts for a third.
                gain = (np.log(60.0 ** 2 / (2 * s * s)) - d * d / (2 * s * s)) / 3
                moved = .25 if not a.moving and (a.id, k) in self.score else 1.0
                self.score[a.id, k] = float(np.clip(self.score.get((a.id, k), 0) + moved * np.clip(gain, -3, 2), -12, 14))
        alive = {a.id for a in planes}
        self.score = {(i, k): v for (i, k), v in self.score.items() if i in alive}
        self._name(t)
        self.names = {i: n for i, n in self.names.items() if i in alive}
        return self.names

    def _name(self, t):
        for (i, k), v in sorted(self.score.items(), key=lambda s: -s[1]):
            h = self.heard.get(k)
            old = self.names.get(i)
            if old and old.key == k:
                if v < DROP_AT:
                    del self.names[i]
                    self.log.append((t, "dropped", old.hex, f"track {i} no longer fits {old.label()}"))
                elif h:
                    old.last_heard, old.duplicate = h.history[-1][0], h.duplicate
                    old.confidence = self._confidence(i, k, h)
                continue
            if old or h is None or v < NAME_AT or h.anonymous:
                continue
            rivals = [w for (a, b), w in self.score.items() if (a == i) != (b == k)]
            if rivals and v - max(rivals) < LEAD:
                continue                      # two fits this close are not a match
            if any(n.key == k for n in self.names.values()):
                continue
            r = h.report
            self.names[i] = Identity(i, k, h.hex, r.flight, r.reg, r.type, self._confidence(i, k, h), h.history[-1][0], h.duplicate)
            self.ever.add(k)
            self.log.append((t, "matched", h.hex, f"track {i} is {self.names[i].label()}"))

    def _confidence(self, i, k, h):
        v = self.score[i, k]
        rivals = [w for (a, b), w in self.score.items() if (a == i) != (b == k)]
        odds = np.exp(v) / (1 + np.exp(v) + sum(np.exp(w) for w in rivals))
        return round(float(min(odds, .5 if h.duplicate else .99)), 2)

    def unseen(self):
        """Aircraft the receiver hears that were never matched to a track. One that was matched and has left does not count."""
        return [h for k, h in self.heard.items() if k not in self.ever]


def label_of(track_id, names, t):
    """Text for the screen. Says plainly when nothing was heard or the signal is old."""
    n = names.get(track_id)
    if n is None:
        return "no ADS-B match", None
    age = t - n.last_heard
    text = n.label() + (f" · {n.type}" if n.type else "")
    if n.duplicate:
        text += " · shared address"
    if age > STALE_S:
        text += f" · last heard {int(age // 60)} min ago" if age >= 60 else f" · last heard {int(age)} s ago"
    return text, n.confidence
