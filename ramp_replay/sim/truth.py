"""What really happened in the simulated world, worked out from true positions.

This does not import the rule engine. It measures gaps by brute force over dense outline points,
so a mistake in the product's geometry cannot hide by being made twice.
"""
from __future__ import annotations

import numpy as np

from .world import GEAR_SPOTS, STANDS, TAXILANE

LIMITS = dict(prop=3.0, proximity=1.5, person_moving_aircraft=3.0, speed=8.0)
HOLD = dict(prop=.4, proximity=.4, person_moving_aircraft=.6, zone=.8, speed=.8)
JOIN = 2.5


def _outline(polys, step=.25):
    pts = []
    for p in polys:
        p = np.asarray(p, float)
        for a, b in zip(p, np.roll(p, -1, 0)):
            n = max(2, int(np.hypot(*(b - a)) / step))
            pts.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    return np.concatenate(pts)


def _gap(a, b):
    return float(np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1)).min())


def _nearest(a, b):
    """The point of outline a that is closest to outline b."""
    d = ((a[:, None] - b[None]) ** 2).sum(-1)
    return tuple(a[int(d.min(1).argmin())])


def _within(p, poly):
    """Inside a convex polygon."""
    p, q = np.asarray(p, float), np.asarray(poly, float)
    e = np.roll(q, -1, 0) - q
    s = e[:, 0] * (p[1] - q[:, 1]) - e[:, 1] * (p[0] - q[:, 0])
    return bool((s >= 0).all() or (s <= 0).all())


def _moment(world, t):
    """(kind, who, where, measure) for everything true at time t."""
    now = [(a, a.at(t)) for a in world.active(t)]
    planes = [(a, s) for a, s in now if a.kind == "aircraft"]
    people = [(a, s) for a, s in now if a.kind == "person"]
    vehicles = [(a, s) for a, s in now if a.kind in ("vehicle", "fuel")]
    shape = {id(a): _outline(a.footprint(t)) for a, s in now if a.kind in ("aircraft", "vehicle", "fuel", "person")}
    for a, s in planes:
        if a.running(t) or any(x <= t < y for x, y in a.beacon):      # beacon on counts as live, the way ramp crews are taught
            for p, q in people:
                d = float(np.hypot(*(np.array(q[:2]) - a.nose(t))))
                if d - .25 <= LIMITS["prop"]:
                    yield "prop", (p.name, a.name), q[:2], d - .25
        for v, q in vehicles:
            if q[3] > .6 and abs(q[0] - s[0]) < 16 and abs(q[1] - s[1]) < 16:
                g = _gap(shape[id(v)], shape[id(a)])
                if g <= LIMITS["proximity"]:
                    yield "proximity", (v.name, a.name), _nearest(shape[id(v)], shape[id(a)]), g      # the spot a flag marks, and not the middle of a long truck
        if s[3] > .5:
            for p, q in people:
                if abs(q[0] - s[0]) < 12 and abs(q[1] - s[1]) < 12:
                    g = _gap(shape[id(p)], shape[id(a)])
                    if g <= LIMITS["person_moving_aircraft"]:
                        yield "person_moving_aircraft", (p.name, a.name), q[:2], g
    for v, q in vehicles:
        if q[3] > LIMITS["speed"]:
            yield "speed", (v.name,), q[:2], q[3]
        for name, (x, _) in STANDS.items():
            stand = [(x - 5.6, 22.5), (x + 5.6, 22.5), (x + 5.6, 37), (x - 5.6, 37)]
            if _within(q[:2], stand) and not any(_within(s[:2], stand) for _, s in planes):
                yield "zone", (v.name, name), q[:2], None
    for p, q in people:
        if _within(q[:2], TAXILANE):
            yield "zone", (p.name, "Taxilane"), q[:2], None


def true_events(world, step=.2, t1=None):
    """Every true event, as dicts with kind, t0, t1, who, x, y, range and the closest measure."""
    live, out = {}, []
    for t in np.arange(0, t1 or world.length, step):
        for kind, who, (x, y), m in _moment(world, float(t)):
            e = live.get((kind, who))
            if e is None or t - e["t1"] > JOIN:
                if e:
                    out.append(e)
                seen = next((a for a in world.active(t) if a.name == who[0]), None)
                e = live[kind, who] = dict(kind=kind, who=who, t0=float(t), t1=float(t), x=x, y=y, best=m, visible=0, moments=0)
            e["t1"], e["moments"] = float(t), e["moments"] + 1
            actor = next(a for a in world.active(t) if a.name == who[0])
            e["visible"] += world.box(actor, float(t)) is not None
            if m is not None and ((kind == "speed" and m > e["best"]) or (kind != "speed" and m < e["best"])):
                e.update(best=m, x=x, y=y)
    out += live.values()
    kept = [e for e in out if e["t1"] - e["t0"] >= HOLD[e["kind"]] and e["visible"] / e["moments"] > .5]
    for a in world.actors:
        if a.kind == "debris" and world.box(a, a.start) is not None and not any(_within(a.at(a.start)[:2], g) for g in GEAR_SPOTS):
            x, y, *_ = a.at(a.start)
            kept.append(dict(kind="fod", who=(a.name,), t0=a.start, t1=min(a.end, t1 or world.length), x=x, y=y, best=None))
    for e in kept:
        e["range"] = float(np.hypot(e["x"] - world.camera.position[0], e["y"] - world.camera.position[1]))
    return sorted(kept, key=lambda e: e["t0"])


def match(flags, truth, slack=3.0, reach=6.0):
    """Pair flags with true events of the same kind, close in time and place.

    A speeding or wrong-zone event can cover a lot of ground, so those only need to be on the same part of the ramp. Returns (pairs, extra flags, missed events).

    flags: dicts with kind, t0, t1, x, y. Extra flags on an event that is already paired are counted as repeats, not as false.
    """
    pairs, extra, left = [], [], list(range(len(truth)))
    fits = lambda f, e: f["kind"] == e["kind"] and f["t0"] <= e["t1"] + slack and f["t1"] >= e["t0"] - slack and (f.get("x") is None or np.hypot(f["x"] - e["x"], f["y"] - e["y"]) < reach + (45 if e["kind"] in ("zone", "speed") else 0))
    for n, f in enumerate(flags):
        options = [k for k in left if fits(f, truth[k])]
        if options:
            k = min(options, key=lambda k: abs(truth[k]["t0"] - f["t0"]))
            left.remove(k)
            pairs.append((n, k))
        else:
            extra.append((n, next((k for k in range(len(truth)) if fits(f, truth[k])), None)))
    return pairs, extra, [truth[k] for k in left]
