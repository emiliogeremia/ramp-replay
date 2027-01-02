"""Plain facts with a start and an end. This is what the ramp memory is made of.

An alert is an opinion about the ramp. A fact is only what was seen: aircraft 4 was on stand A2 from
here to here, its engine was running from here to here. Keeping facts for everything, flagged or
not, is what lets someone ask a question nobody thought of when the rules were written.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Fact:
    kind: str                     # on_stand, in_zone, engine, near, moving, weather, camera
    subject: int | None           # track id
    cls: str | None
    zone: str | None
    other: int | None             # second track id, for "near"
    start: float
    end: float
    confidence: float = 1.0
    source: str = "vision"
    value: float | None = None
    open: bool = True


MERGE = dict(on_stand=20.0, in_zone=2.0, engine=6.0, near=3.0, moving=2.0, weather=1.0, camera=5.0)
SHORTEST = dict(on_stand=3.0, in_zone=.6, engine=2.0, near=.8, moving=.8, weather=0, camera=0)
NEAR_M, NEAR_PICTURE = 3.0, 1.5


class FactLog:
    def __init__(self, space, zones):
        self.space, self.zones, self.live = space, zones, {}

    def note(self, kind, t, subject=None, cls=None, zone=None, other=None, confidence=1.0, source="vision", value=None):
        key = (kind, subject, zone, other)
        f = self.live.get(key)
        if f is None:
            self.live[key] = Fact(kind, subject, cls, zone, other, t, t, confidence, source, value)
        else:
            f.end, f.confidence = t, .95 * f.confidence + .05 * confidence
            if value is not None:
                f.value = value if f.value is None else min(f.value, value) if kind == "near" else max(f.value, value)

    def update(self, tracks, t, engines, health=None):
        """Returns facts that have ended."""
        s = self.space
        planes = [a for a in tracks if a.cls == "aircraft" and s.has(a)]
        for tr in tracks:
            if not s.has(tr) or tr.seen < t - 1:
                continue
            for z in self.zones:
                if s.in_zone(tr, z["polygon"]):
                    self.note("on_stand" if z["kind"] == "stand" and tr.cls == "aircraft" else "in_zone", t, tr.id, tr.cls, z["name"], confidence=tr.conf)
            if tr.moving:
                self.note("moving", t, tr.id, tr.cls, confidence=tr.conf, value=tr.speed if s.measured else None)
            if tr.cls == "aircraft" and tr.id in engines:
                self.note("engine", t, tr.id, "aircraft", confidence=.75, source=engines[tr.id])
            if tr.cls != "aircraft":
                for a in planes:
                    if s.measured and abs(tr.pos - a.pos).max() > 20:
                        continue
                    g = s.gap(tr, a)
                    if g.value <= (NEAR_M if s.measured else NEAR_PICTURE):
                        self.note("near", t, tr.id, tr.cls, None, a.id, tr.conf, value=g.value if s.measured else None)
        if health and health.state != "ok":
            self.note("camera", t, zone=health.state, source="camera guard")
        return self._close(t)

    def _close(self, t, everything=False):
        out = []
        for key, f in list(self.live.items()):
            if everything or t - f.end > MERGE[f.kind]:
                del self.live[key]
                f.open = False
                if f.end - f.start >= SHORTEST[f.kind]:
                    out.append(f)
        return out

    def finish(self, t):
        return self._close(t, True)
