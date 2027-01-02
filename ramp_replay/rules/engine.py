"""Turns tracks into incidents, one frame at a time.

A rule looks at the current tracks and returns hits. A hit has to hold for a moment before an
incident opens and has to be gone for a moment before it closes, so one event is one incident.
On a calibrated camera a hit also needs the error bar to be small enough. If it is not, the hit
becomes a "too far to measure" note instead of an alert.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SEVERITY = {"prop": "critical", "fod": "warning", "proximity": "warning", "person_moving_aircraft": "warning", "zone": "caution", "speed": "caution", "left_behind": "caution"}
TITLES = {"prop": "Person near a live propeller", "fod": "Possible FOD, check this", "proximity": "Vehicle close to an aircraft", "person_moving_aircraft": "Person close to a moving aircraft",
          "zone": "Wrong zone", "speed": "Vehicle over the ramp speed limit", "left_behind": "Something left in the taxilane"}
# Distances in metres, speeds in metres a second, times in seconds. `picture` limits are person-heights.
DEFAULTS = {
    "prop": dict(on=True, limit=3.0, hold=.4, release=2.5, max_sigma=1.2),
    "proximity": dict(on=True, limit=1.5, picture=1.5, hold=.4, release=2.0, max_sigma=1.2, sure=.6, min_speed=.6),
    "person_moving_aircraft": dict(on=True, limit=3.0, picture=1.0, hold=.6, release=2.0, max_sigma=1.2, sure=.85),
    "zone": dict(on=True, hold=.8, release=8.0, max_sigma=2.0),
    "speed": dict(on=True, limit=8.0, hold=.8, release=2.0, max_sigma=1.5),
    "left_behind": dict(on=True, still=90.0, hold=1.0, release=5.0, max_sigma=2.0),
}

PRESENT_S = .7


@dataclass
class Hit:
    kind: str
    key: tuple                    # what makes this the same event from frame to frame
    title: str
    tracks: list
    where: tuple                  # in the space's units
    gap: object = None            # Gap, when a distance is part of the rule
    limit: float | None = None
    value: float | None = None    # speed or seconds, when that is what was measured
    zone: str = ""
    sigma: float = float("nan")
    proof: float | None = None    # when the thing that makes this dangerous was last seen to be true, if that is not now


@dataclass
class Incident:
    kind: str
    title: str
    severity: str
    start: float
    last: float
    tracks: list                  # track ids
    classes: list
    zone: str = ""
    where: tuple | None = None
    closest: float | None = None
    sigma: float | None = None
    limit: float | None = None
    value: float | None = None
    chance: float | None = None   # probability the limit was really crossed, from the error bar
    key_time: float = 0.0
    measured: bool = False
    boxes: list = field(default_factory=list)
    links: list = field(default_factory=list)
    note: str = ""
    id: int | None = None
    opened: bool = False
    key: tuple = ()
    spot: tuple = (0.0, 0.0)      # where it was last, while `where` is the closest it came


def _name(tr):
    return {"person": "Person", "vehicle": "Vehicle", "aircraft": "Aircraft", "object": "Object"}[tr.cls] + f" {tr.id}"


class RuleEngine:
    def __init__(self, space, zones, rules=None):
        self.space, self.zones = space, zones
        self.rules = {k: {**v, **((rules or {}).get(k) or {})} for k, v in DEFAULTS.items()}
        self.live, self.capped, self.still, self.here = {}, {}, {}, set()

    # ------------------------------------------------------------ rules
    def _hits(self, tracks, t, engines, proof):
        by = lambda c: [tr for tr in tracks if tr.cls == c and self.space.has(tr)]
        people, vehicles, planes = by("person"), by("vehicle") + by("object"), by("aircraft")
        r, s, measured = self.rules, self.space, self.space.measured
        if r["prop"]["on"] and measured:
            for a in planes:
                if not engines.get(a.id):
                    continue
                for p in people:
                    if np.hypot(*(p.pos - a.pos)) > 12:
                        continue
                    g = s.gap_to_point(p, a.nose, a.sigma) if a.heading_known or a.hits > 20 else s.gap(p, a)
                    if g.value <= r["prop"]["limit"]:
                        yield Hit("prop", (p.id, a.id), f"{_name(p)} near the live propeller of {_name(a)}", [p, a], g.a, g, r["prop"]["limit"], sigma=g.sigma, proof=proof.get(a.id))
        for rule, movers, mover in (("proximity", vehicles, 0), ("person_moving_aircraft", people, 1)):
            limit = r[rule]["limit"] if measured else r[rule]["picture"]
            if not r[rule]["on"]:
                continue
            for v in movers:
                for a in planes:
                    who = (v, a)[mover]
                    if not who.moving or (measured and who.speed < r[rule].get("min_speed", .5)):
                        continue
                    if measured and np.hypot(*(v.pos - a.pos)) > 25 + limit:
                        continue
                    if not measured and v.seen < t and v.last is not None and np.prod(v.box[2:] - v.box[:2]) < .25 * np.prod(v.last[2:] - v.last[:2]):
                        continue              # a lost box that has shrunk to nothing is a bad guess, and here no error bar says so
                    if rule == "proximity" and self._towing(v, a):
                        continue
                    g = s.gap(v, a)
                    if g.value <= limit:
                        text = "close to" if rule == "proximity" else "close to moving"
                        yield Hit(rule, (v.id, a.id), f"{_name(v)} {text} {_name(a)}", [v, a], g.a, g, limit, sigma=g.sigma)
        if r["speed"]["on"] and measured:
            for v in vehicles:
                if v.moving and v.hits > 6 and v.speed > r["speed"]["limit"]:
                    yield Hit("speed", (v.id,), f"{_name(v)} over the ramp speed limit", [v], tuple(v.pos), limit=r["speed"]["limit"], value=v.speed, sigma=v.sigma)
        if r["zone"]["on"]:
            yield from self._zone_hits(people, vehicles, planes)
        yield from self._left_behind(vehicles, t)

    def _towing(self, v, a):
        """A tug moves with its aircraft: both moving, same way, same speed."""
        if not (v.moving and a.moving):
            return False
        if self.space.measured:
            return float(np.hypot(*(v.vel - a.vel))) < .8 and np.hypot(*(v.pos - a.pos)) < 15
        return float(np.hypot(*((v.vbox - a.vbox)[:2]))) < .35 * max(np.hypot(*v.vbox[:2]), 1)

    def _zone_hits(self, people, vehicles, planes):
        for z in self.zones:
            occupied = any(self.space.in_zone(a, z["polygon"]) for a in planes) if z["kind"] == "stand" else False
            for rule in z.get("rules", []):
                if rule["when"] == "stand_empty" and occupied:
                    continue
                for tr in people if rule["who"] == "person" else vehicles:
                    if self.space.in_zone(tr, z["polygon"]) and (tr.moving or rule["who"] == "person" or not rule.get("moving")):
                        sigma = tr.sigma if self.space.measured else float("nan")
                        yield Hit("zone", (z["name"], rule["who"], tr.id), rule["message"].format(who=_name(tr)), [tr], tuple(self.space.point(tr)), zone=z["name"], sigma=sigma)

    def _left_behind(self, things, t):
        cfg, seen = self.rules["left_behind"], set()
        for z in self.zones if cfg["on"] else ():
            if z["kind"] != "taxilane":
                continue
            for tr in things:
                if tr.moving or not self.space.in_zone(tr, z["polygon"]):
                    continue
                seen.add(tr.id)
                since = self.still.setdefault(tr.id, t)
                if t - since >= cfg["still"]:
                    yield Hit("left_behind", (tr.id,), f"{_name(tr)} standing in the {z['name'].lower()}", [tr], tuple(self.space.point(tr)), value=t - since, zone=z["name"], sigma=tr.sigma if self.space.measured else float("nan"))
        self.still = {k: v for k, v in self.still.items() if k in seen}

    # ------------------------------------------------------------ incidents
    def update(self, tracks, t, engines=None, proof=None):
        """Returns (opened, closed) incidents for this moment.

        proof: {aircraft id: when its engine was last seen live}. A person who arrives after that is not near a live propeller.
        """
        opened, closed = [], []
        self.here = {x.id for x in tracks if x.cls != "aircraft" and t - x.seen <= PRESENT_S}
        for h in self._hits(tracks, t, engines or {}, proof or {}):
            rule = self.rules[h.kind]
            key = (h.kind, *h.key)
            likely = h.gap is not None and h.limit is not None and h.sigma < 2 and h.gap.chance_within(h.limit) >= rule.get("sure", 2)      # a wide error bar is fine when nearly all of it is inside the limit
            if self.space.measured and np.isfinite(h.sigma) and h.sigma > rule["max_sigma"] and not likely:
                self.capped[key] = self.capped.get(key, 0) + 1
                continue
            i = self.live.get(key) or self._rejoin(key, h, t)
            present = t - h.tracks[0].seen <= PRESENT_S        # a remembered position can keep a flag open but never raise one
            if i is None:
                if not present:
                    continue
                i = self.live[key] = Incident(h.kind, h.title, SEVERITY[h.kind], t, t, [x.id for x in h.tracks], [x.cls for x in h.tracks], h.zone, measured=self.space.measured, limit=h.limit, key=key)
                self._record(i, h, t)
            i.last = t if present or i.opened else i.last
            i.spot = h.where if present else i.spot
            better = (h.gap is not None and h.gap.value < i.closest) or (h.value is not None and h.value > i.value)
            if better:
                self._record(i, h, t)
            if present and not i.opened and (t if h.proof is None else h.proof) - i.start >= rule["hold"]:
                i.opened = True
                opened.append(i)
        for key, i in list(self.live.items()):
            if t - i.last > (self.rules[i.kind]["release"] if i.opened else .7):
                del self.live[key]
                if i.opened:
                    closed.append(i)
        return opened, closed

    def _rejoin(self, key, h, t):
        """A person often loses their number behind a wing. The same rule at the same spot is the same event."""
        if h.kind not in ("prop", "person_moving_aircraft", "zone"):
            return None
        present = {x.id for x in h.tracks}
        for k, i in self.live.items():
            if any(x in self.here for x in i.tracks if x not in present):
                continue                # the first one is still in sight, so this is somebody else
            reach = 1.0 + 1.6 * min(t - i.last, 6) if self.space.measured else 120      # as far as somebody can have walked since
            if k[0] == h.kind and i.last < t and i.zone == h.zone and i.classes == [x.cls for x in h.tracks] and not present >= set(i.tracks):
                if np.hypot(*np.subtract(i.spot, h.where)) < reach:
                    self.live[key] = self.live.pop(k)
                    i.tracks += [x for x in present if x not in i.tracks]
                    return i
        return None

    def _record(self, i, h, t):
        i.key_time, i.where = t, tuple(map(float, h.where))
        i.boxes = [[*map(float, x.box), x.cls, x.id] for x in h.tracks]
        i.sigma = float(h.sigma) if np.isfinite(h.sigma) else None
        if h.gap is not None:
            i.closest = h.gap.value
            i.links = [h.gap.a, h.gap.b]
            i.chance = h.gap.chance_within(h.limit) if self.space.measured else None
        i.value = h.value

    def finish(self):
        """Close everything at the end of a recording."""
        out = [i for i in self.live.values() if i.opened]
        self.live = {}
        return out
