"""A made-up flight-school ramp with exact ground truth. Nothing in it is a real airport or a real event.

Actors follow timed waypoints. `World.truth(t)` gives their true places, which is what the
measurements are marked against.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.camera import PinholeCamera
from ..core.geom import inside, rectangle

AREA = (-70.0, 2.0, 140.0, 140.0)
STANDS = {"A1": (-15.0, 29.0), "A2": (0.0, 29.0), "A3": (15.0, 29.0)}
TAXILANE = [(-60, 43), (60, 43), (60, 55), (-60, 55)]
SERVICE_ROAD = [(-40, 9), (40, 9), (40, 15), (-40, 15)]
GEAR_SPOTS = [[(x - 2.2, 17.5), (x + 2.2, 17.5), (x + 2.2, 21.0), (x - 2.2, 21.0)] for x in (-15, 0, 15)]
CAMERA = PinholeCamera((0.0, -6.0, 8.0), (0.0, 27.0, 0.0), 68)
LANE_Y = 49.0
NOSE_IN = -np.pi / 2             # parked aircraft face the camera

# length, width, height
DIMS = {"aircraft": (8.3, 11.0, 2.7), "vehicle": (5.4, 1.9, 1.77), "fuel": (7.0, 2.1, 2.6), "person": (.45, .55, 1.76)}
# FAA report DOT/FAA/TC-24/29 page 3 lists the AC 150/5220-24 items. Sizes here are (w, l, h) in metres.
DEBRIS = {
    "metal cylinder": ((.038, .038, .031), (.55, .56, .58)), "golf ball": ((.043, .043, .043), (.92, .92, .92)),
    "concrete chunk": ((.10, .09, .07), (.50, .49, .46)), "light fixture part": ((.10, .10, .06), (.75, .62, .10)),
    "crescent wrench": ((.20, .05, .02), (.58, .59, .61)), "deep socket": ((.05, .03, .03), (.35, .36, .38)),
    "tyre rubber": ((.10, .08, .03), (.05, .05, .05)), "metal strip": ((.20, .04, .05), (.68, .69, .70)),
    "fuel cap": ((.10, .10, .04), (.60, .08, .07)), "lug nut": ((.04, .04, .03), (.45, .44, .42)),
    "hydraulic line": ((.20, .02, .02), (.08, .08, .09)), "PVC pipe": ((.20, .05, .05), (.93, .93, .92)),
    "shop rag": ((.38, .30, .07), (.62, .07, .06)), "tow bar": ((1.1, .10, .10), (.80, .15, .08)), "clipboard": ((.32, .23, .03), (.12, .22, .55)),
    "foam block": ((.30, .25, .20), (.10, .35, .70)),
}


@dataclass
class Actor:
    name: str
    kind: str                     # aircraft, vehicle, fuel, person, cone, chock, debris, patch
    path: list                    # [(t, x, y)]
    mesh: str = ""
    yaw: float = 0.0              # heading before it first moves
    engine: list = field(default_factory=list)    # spans with the engine running
    beacon: list = field(default_factory=list)    # spans with the red beacon on
    adsb: dict | None = None
    size: tuple | None = None
    final_yaw: float | None = None
    _grid: tuple | None = None

    @property
    def start(self):
        return self.path[0][0]

    @property
    def end(self):
        return self.path[-1][0]

    def _table(self, step=.1):
        if self._grid is None:
            p = np.array(self.path, float)
            t = np.arange(p[0, 0], p[-1, 0] + step, step)
            xy = np.column_stack([np.interp(t, p[:, 0], p[:, k]) for k in (1, 2)])
            if len(t) > 30 and len(p) > 2 and self.kind not in ("cone", "chock", "debris", "patch"):
                r = 7 if self.kind == "person" else 18
                k = np.hanning(2 * r + 3)[1:-1]
                pad = np.pad(xy, ((r, r), (0, 0)), mode="edge")
                xy = np.column_stack([np.convolve(pad[:, c], k / k.sum(), "valid") for c in (0, 1)])
            v = np.gradient(xy, step, axis=0) if len(t) > 1 else np.zeros_like(xy)
            speed, yaw, now = np.hypot(*v.T), np.zeros(len(t)), self.yaw
            heading = np.arctan2(v[:, 1], v[:, 0])
            for i in range(len(t)):
                if speed[i] > .15:
                    now = heading[i]
                yaw[i] = now
            self._grid = (t, xy, v, speed, yaw)
        return self._grid

    def at(self, t):
        """x, y, heading (radians from +x), speed."""
        g, xy, _, speed, yaw = self._table()
        i = int(np.clip(round((t - g[0]) / .1), 0, len(g) - 1))
        return float(xy[i, 0]), float(xy[i, 1]), float(yaw[i]), float(speed[i])

    def on(self, t):
        return self.start <= t <= self.end

    def running(self, t):
        return any(a <= t < b for a, b in self.engine)

    def lit(self, t, period=1.3, flash=.22):
        return any(a <= t < b for a, b in self.beacon) and (t + hash_phase(self.name)) % period < flash

    def footprint(self, t):
        """True shape on the ground: a list of polygons."""
        x, y, yaw, _ = self.at(t)
        if self.kind == "aircraft":
            f = np.array([np.cos(yaw), np.sin(yaw)])
            return [rectangle((x, y) - .5 * f, yaw, 7.8, 1.1), rectangle((x, y) + .75 * f, yaw, 1.5, 11.0)]
        length, width, _ = self.size or DIMS.get(self.kind, (.3, .3, .3))
        return [rectangle((x, y), yaw, length, width)]

    def nose(self, t):
        x, y, yaw, _ = self.at(t)
        return np.array([x + 3.4 * np.cos(yaw), y + 3.4 * np.sin(yaw)])


def hash_phase(name):
    return sum(ord(c) * (i + 3) for i, c in enumerate(name)) % 97 / 97


@dataclass
class World:
    name: str
    actors: list
    length: float
    start: float = 0.0            # epoch seconds
    camera: PinholeCamera = CAMERA
    light: list = field(default_factory=lambda: [(0, 1.0)])    # (t, daylight)
    sun: tuple = (-.45, -.35, .82)
    seed: int = 0
    expected: list = field(default_factory=list)      # hand-written events: dict(kind, t0, t1, who)

    def active(self, t):
        return [a for a in self.actors if a.on(t)]

    def daylight(self, t):
        p = np.array(self.light, float)
        return float(np.interp(t, p[:, 0], p[:, 1]))

    def box(self, actor, t):
        """True picture box, clipped to the frame, or None when out of view."""
        x, y, yaw, _ = actor.at(t)
        c, s = np.cos(yaw), np.sin(yaw)
        pts = SHAPES[actor.kind](actor)
        world = np.column_stack([x + pts[:, 0] * c - pts[:, 1] * s, y + pts[:, 0] * s + pts[:, 1] * c, pts[:, 2]])
        uv, depth = self.camera.project(world)
        if (depth < .5).any():
            return None
        w, h = self.camera.width, self.camera.height
        x0, y0, x1, y1 = uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()
        cut = [max(x0, 0), max(y0, 0), min(x1, w - 1), min(y1, h - 1)]
        if cut[2] - cut[0] < 3 or cut[3] - cut[1] < 3 or (cut[2] - cut[0]) * (cut[3] - cut[1]) < .35 * (x1 - x0) * (y1 - y0):
            return None
        return np.array(cut)

    def truth(self, t):
        out = []
        for a in self.active(t):
            x, y, yaw, speed = a.at(t)
            box = self.box(a, t)
            out.append(dict(name=a.name, kind=a.kind, x=x, y=y, yaw=yaw, speed=speed, box=None if box is None else box.round(1).tolist(),
                            engine=a.running(t), range=float(np.hypot(x - self.camera.position[0], y - self.camera.position[1]))))
        return out


def _aircraft_points(_):
    """Extreme points with x along the nose. Enough to give the true box."""
    p = [(3.45, 0, z) for z in (.3, 1.15, 2.0)] + [(-4.5, 0, z) for z in (1.4, 2.7)] + [(2.4, 0, 0), (-.15, 1.3, 0), (-.15, -1.3, 0)]
    return np.array(p + [(x, s * 5.5, z) for x in (.25, 1.45) for s in (-1, 1) for z in (1.3, 2.3)] + [(-3.9, s * 1.7, 1.5) for s in (-1, 1)], float)


def _solid_points(a):
    l, w, h = a.size or DIMS.get(a.kind, (.5, .5, .7))
    return np.array([(i * l / 2, j * w / 2, k * h) for i in (-1, 1) for j in (-1, 1) for k in (0, 1)], float)


SHAPES = {k: _solid_points for k in ("vehicle", "fuel", "person", "cone", "chock", "debris", "patch")} | {"aircraft": _aircraft_points}


def still(name, kind, x, y, t0, t1, yaw=0.0, mesh="", size=None):
    return Actor(name, kind, [(t0, x, y), (t1, x, y)], mesh or kind, yaw, size=size)


def debris(item, x, y, t0, t1, yaw=.4):
    (w, l, h), _ = DEBRIS[item]
    return still(item, "debris", x, y, t0, t1, yaw, f"debris:{item}", (l, w, h))


def arrival(name, stand, t, side=-1, speed=5.0, mesh="high", leave=None, **extra):
    """Taxi in along the taxilane, turn onto a stand nose to camera, and maybe leave again."""
    sx, sy = STANDS[stand]
    far = side * 58
    t_turn = t + abs(sx - far) / speed
    stop = t_turn + 11
    path = [(t, far, LANE_Y), (t_turn - 1, sx, LANE_Y), (t_turn + 1.5, sx, LANE_Y - 3), (stop - 2, sx, sy + 1.2), (stop, sx, sy)]
    if leave is None:
        leave = stop + 3600
        path += [(leave, sx, sy)]
    else:
        path += [(leave, sx, sy), (leave + 2, sx, sy - .8), (leave + 6, sx + 4, sy - 5), (leave + 10, sx + 7.5, sy - 2), (leave + 17, sx + 7.5, LANE_Y - 4),
                 (leave + 20, sx + 10, LANE_Y), (leave + 20 + (60 - sx - 10) / speed, 60, LANE_Y)]
    return Actor(name, "aircraft", path, mesh, 0 if side < 0 else np.pi, **extra), stop


def walk(name, points, t, speed=1.35, pauses=None):
    """Walk through points at a steady pace, waiting `pauses[i]` seconds at point i."""
    path, now = [(t, *points[0])], t
    for i, (a, b) in enumerate(zip(points, points[1:])):
        wait = (pauses or {}).get(i, 0)
        if wait:
            now += wait
            path.append((now, *a))
        now += np.hypot(b[0] - a[0], b[1] - a[1]) / speed
        path.append((now, *b))
    if (pauses or {}).get(len(points) - 1):
        path.append((now + pauses[len(points) - 1], *points[-1]))
    return Actor(name, "person", path, "person")


def drive(name, points, t, speed=5.0, pauses=None, kind="vehicle"):
    a = walk(name, points, t, speed, pauses)
    a.kind, a.mesh = kind, kind
    d = np.subtract(points[1], points[0])
    a.yaw = float(np.arctan2(d[1], d[0]))
    return a


def sample_shift(start):
    """The eight-minute sample shown in the product. Every event in it was written by hand."""
    a, stop = arrival("SIM101", "A2", 12, leave=412, speed=5.5, mesh="high", adsb=dict(hex="0000A1", flight="SIM101", type="C172"))
    a.engine, a.beacon = [(0, stop + 8), (352, 999)], [(0, stop + 22), (344, 999)]
    passing = Actor("no transponder", "aircraft", [(236, 58, LANE_Y), (262, -58, LANE_Y)], "low", np.pi, engine=[(0, 999)], beacon=[(0, 999)])
    parked = Actor("parked A1", "aircraft", [(0, -15, 29), (480, -15, 29)], "low", NOSE_IN)
    actors = [
        a, passing, parked,
        walk("crew 1", [(1.6, 29.2), (4, 24), (3.0, 19.5), (-20, 12.5), (-40, 11)], 70, pauses={2: 7}),
        still("cone", "cone", -.9, 19.4, 84, 480), still("chock", "chock", 1.0, 20.2, 88, 480),
        drive("fuel truck", [(44, 12), (16, 13), (9.6, 19), (8.6, 25.5), (8.6, 31), (11, 40), (24, 49), (62, 49)], 118, 4.0, {3: 118}, "fuel"),
        walk("fueller", [(6.9, 27.8), (3.2, 27.2), (5.6, 22.2), (7.0, 24.5)], 140, pauses={1: 78, 2: 6}),
        debris("shop rag", 5.3, 21.4, 226, 480), debris("crescent wrench", -4.5, 21, 300, 480),
        drive("pickup 1", [(-62, 47), (62, 46)], 96, 10.5),
        drive("pickup 2", [(-44, 12), (-24, 14), (-22.5, 24), (-22.0, 33), (-26, 46), (-62, 49)], 186, 4.2),
        drive("pickup 3", [(44, 13), (24, 17), (15, 27), (12.5, 40), (-2, 48), (-62, 50)], 306, 5.5),
        walk("pilot", [(-40, 11), (-4, 21), (-4.4, 21.2), (-4.0, 30), (1.5, 33.4), (1.5, 29.5)], 278, pauses={2: 5, 3: 8, 5: 2}),
        walk("student", [(22, 12), (8, 18), (1.4, 23.6), (-5, 20), (-30, 12)], 372, pauses={2: 4}),
        walk("marshaller", [(-40, 47), (-22, 47), (-38, 41), (-60, 41)], 150, pauses={1: 9}),
    ]
    actors[-2].name = "student"
    patch = still("puddle", "patch", -9, 15.5, 205, 480, mesh="patch", size=(2.6, 1.5, .01))
    actors.append(patch)
    expected = [
        dict(kind="speed", t0=96, t1=108, who="pickup 1"), dict(kind="fod", t0=226, t1=480, who="shop rag"), dict(kind="fod", t0=300, t1=480, who="crescent wrench"),
        dict(kind="prop", t0=381, t1=392, who="student"), dict(kind="zone", t0=306, t1=330, who="pickup 3"), dict(kind="zone", t0=155, t1=177, who="marshaller"),
        dict(kind="proximity", t0=193, t1=201, who="pickup 2"),
    ]
    return World("sample shift", actors, 480.0, start, light=[(0, 1), (170, 1), (185, .55), (215, .55), (232, 1), (480, .95)], seed=7, expected=expected)


def random_world(seed, minutes, start=0.0, camera=CAMERA, light=None, with_debris=True):
    """A random stretch of ramp life, used for evaluation and for the simulated past weeks."""
    rng, length, actors = np.random.default_rng(seed), minutes * 60.0, []
    people = trucks = flights = 0
    busy_until = dict.fromkeys(STANDS, 0.0)

    def crew(points, t, pauses=None):
        nonlocal people
        people += 1
        actors.append(walk(f"person {people}", points, t, float(rng.uniform(1.1, 1.6)), pauses))

    for s in STANDS:
        if rng.random() < .35:
            busy_until[s] = length + 1
            actors.append(Actor(f"parked {s}", "aircraft", [(0, *STANDS[s]), (length, *STANDS[s])], str(rng.choice(["high", "low"])), NOSE_IN))
    lane_free, t = 0.0, float(rng.uniform(4, 15))
    while t < length:
        free = [s for s in STANDS if busy_until[s] < t]
        if free and lane_free < t and t < length - 30:
            s, flights = str(rng.choice(free)), flights + 1
            sx, sy = STANDS[s]
            stay = float(rng.gamma(6, 130)) if minutes > 15 else float(rng.uniform(70, 130))
            a, stop = arrival(f"SIM{seed % 100:02d}{flights:02d}", s, t, int(rng.choice([-1, 1])), float(rng.uniform(4.5, 6.5)), str(rng.choice(["high", "low"])), leave=t + 40 + stay)
            leave = t + 40 + stay
            a.engine = [(0, stop + rng.uniform(4, 15)), (leave - rng.uniform(25, 60), 1e9)]
            a.beacon = [(a.engine[0][0], a.engine[0][1] + rng.uniform(3, 20)), (a.engine[1][0] - 6, 1e9)]
            if rng.random() < .7:
                a.adsb = dict(hex=f"00{seed % 256:02X}{flights % 256:02X}", flight=a.name, type="C172" if a.mesh == "high" else "P28A")
            actors.append(a)
            busy_until[s], lane_free = leave + 40, t + 25
            crew([(sx + 1.6, sy), (sx + 3.5, sy - 6), (sx + 6, 14), (float(rng.choice([-42, 42])), 11)], a.engine[0][1] + rng.uniform(4, 15))
            if stay > 300 and rng.random() < .6:
                trucks += 1
                wait = float(rng.uniform(90, 200))
                arrive = a.engine[0][1] + rng.uniform(30, stay * .3)
                if arrive + wait + 60 < leave:
                    gx = sx + (8.6 if s != "A3" else -8.6) + rng.normal(0, .3)
                    actors.append(drive(f"fuel {trucks}", [(44, 12), (gx + 4, 13), (gx, 21), (gx, 26), (gx, 33), (gx + 6, 44), (62, 49)], arrive, 4.0, {3: wait}, "fuel"))
                    crew([(gx - 1.6, 27), (sx + 3.3, 27.5), (gx - 1.6, 26)], arrive + 16, {1: wait * .6})
            board = a.engine[1][0] - rng.uniform(25, 60)
            if board > a.engine[0][1]:
                crew([(-42, 11), (sx - 4, 21), (sx - 4.2, 30), (sx + 1.5, sy + 4), (sx + 1.5, sy + .5)], board - 40, {1: float(rng.uniform(2, 9))})
            if rng.random() < .22:          # someone walks past the nose with the engine running
                crew([(sx + 20, 13), (sx + rng.uniform(1, 2), sy - 5.6), (sx - 20, 13)], a.engine[1][0] + 4, {1: float(rng.uniform(1, 5))})
        roll = rng.random()
        if roll < .40:
            trucks += 1
            side = int(rng.choice([-1, 1]))
            v = float(rng.choice([4.5, 5.5, 6.0, 9.5], p=[.35, .3, .2, .15]))
            y = float(rng.uniform(46, 51))
            route = [(side * 62, y), (-side * 62, y + rng.uniform(-1, 1))] if rng.random() < .45 else [(side * 44, 12), (-side * 44, 12 + rng.uniform(-1, 1))]
            actors.append(drive(f"vehicle {trucks}", route, t, v))
        elif roll < .55:
            s = [q for q in STANDS if busy_until[q] < t]
            if s:                           # cuts across an empty stand
                trucks += 1
                sx, _ = STANDS[s[0]]
                actors.append(drive(f"vehicle {trucks}", [(sx + 20, 12), (sx + 3, 22), (sx - 2, 34), (sx - 14, 47), (-62, 49)], t, 5.5))
        elif roll < .62:
            x = float(rng.uniform(-20, 20))
            crew([(x - 30, 42), (x, 46.5), (x + 30, 41)], t, {1: 4})
        elif roll < .9:
            crew([(float(rng.choice([-42, 42])), 11), (float(rng.uniform(-15, 15)), 13), (float(rng.choice([-42, 42])), 11.5)], t)
        t += float(rng.exponential(75 if minutes > 15 else 22)) + 6
    if with_debris:
        for i, item in enumerate(rng.permutation(["shop rag", "foam block", "clipboard", "fuel cap", "tow bar", "crescent wrench"])[:3]):
            x, y, t0 = float(rng.uniform(-9, 9)), float(rng.uniform(12, 24)), 14 + i * length / 4
            if any(inside(g, x, y) for g in GEAR_SPOTS):
                y = 16.2
            actors.append(debris(str(item), x, y, t0 + 5, length, float(rng.uniform(0, 3))))
            crew([(x - 20, 11), (x, y - .7), (x + 22, 11)], t0 + 5 - (np.hypot(20, y - 11.7) / 1.35), {1: 2})
        actors.append(still("puddle", "patch", float(rng.uniform(-20, 20)), 16, length * .4, length, mesh="patch", size=(2.4, 1.4, .01)))
        actors.append(still("cone", "cone", float(rng.choice([-15, 0, 15])), 19.2, length * .3, length))
    return World(f"random {seed}", actors, length, start, camera, light or [(0, 1.0)], seed=seed)


def propeller_world(seed, minutes, start=0.0, camera=CAMERA, light=None):
    """A ramp where most people who walk up to an aircraft pose the one hard question: is that propeller live right now?

    Some pass the nose with the engine running or the beacon still on. Others do the very same thing just after
    shutdown, or stay a few metres outside the limit. Only the first kind may be flagged.
    """
    rng, length, actors = np.random.default_rng(seed), minutes * 60.0, []
    people = flights = 0

    def crew(points, t, pauses=None):
        nonlocal people
        people += 1
        actors.append(walk(f"person {people}", points, t, float(rng.uniform(1.1, 1.6)), pauses))

    def past_nose(s, t, gap):
        """Reach the nose at time t, `gap` metres in front of the propeller."""
        sx, sy = STANDS[s]
        side, dy = int(rng.choice([-1, 1])), sy - 3.4 - gap
        crew([(sx + side * 14, 14), (sx + side * rng.uniform(0, 1.2), dy), (sx - side * 14, 14)], t - np.hypot(14, dy - 14) / 1.35, {1: float(rng.uniform(1, 5))})

    for n, s in enumerate(rng.permutation(list(STANDS))):
        t = 6.0 + 27 * n + float(rng.uniform(0, 6))
        sx, sy = STANDS[s]
        while t < length - 110:
            flights += 1
            stay = float(rng.uniform(95, 150))
            a, stop = arrival(f"SIM{seed % 100:02d}{flights:02d}", s, t, int(rng.choice([-1, 1])), 5.5, str(rng.choice(["high", "low"])), leave=t + 40 + stay)
            leave, off = t + 40 + stay, stop + rng.uniform(8, 25)
            a.engine = [(0, off), (leave - rng.uniform(25, 45), 1e9)]
            a.beacon = [(0, off + rng.uniform(1, 15)), (a.engine[1][0] - 6, 1e9)]
            actors.append(a)
            quiet, on = a.beacon[0][1], a.beacon[1][0]
            crew([(sx + 1.6, sy), (sx + 3.5, sy - 6), (sx + 6, 14), (float(rng.choice([-42, 42])), 11)], off + rng.uniform(1, 15))
            if rng.random() < .5:                     # while it is still live after stopping
                past_nose(s, rng.uniform(stop + 4, off), float(rng.uniform(.6, 2.2)))
            if rng.random() < .6:                     # soon after everything went quiet
                past_nose(s, quiet + rng.uniform(3, 25), float(rng.uniform(.6, 2.2)))
            if rng.random() < .5:                     # live, but far enough away
                past_nose(s, rng.uniform(on + 8, leave - 4), float(rng.uniform(4.2, 6.5)))
            if rng.random() < .5:                     # engine just started
                past_nose(s, rng.uniform(on + 2, leave - 6), float(rng.uniform(.6, 2.2)))
            t = leave + float(rng.uniform(40, 60))
    return World(f"propellers {seed}", actors, length, start, camera, light or [(0, 1.0)], seed=seed)
