"""Turns a World into video, an ADS-B recording and a truth file."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from . import meshes as M
from .world import AREA, DEBRIS, GEAR_SPOTS, LANE_Y, STANDS, World, hash_phase

# A spot on open water, so the sample never looks like a real airport.
ORIGIN = (28.0, -79.0)


def ground_texture(seed=0, size=4096):
    """Concrete with slab joints, paint, cracks, oil stains, tie-down rings, a drain and lights."""
    rng, k = np.random.default_rng(seed), size / AREA[2]
    img = np.full((size, size, 3), (168, 175, 178), np.float32)
    for sigma, gain in ((2, 5), (18, 5), (130, 8)):
        small = max(1, sigma // 6)
        n = cv2.GaussianBlur(rng.normal(size=(size // small, size // small)).astype("f4"), (0, 0), sigma / small)
        img += cv2.resize(n / n.std(), (size, size))[..., None] * gain
    px = lambda x, y: (int((x - AREA[0]) * k), int((y - AREA[1]) * k))
    line = lambda a, b, c, w: cv2.line(img, px(*a), px(*b), c, max(1, round(w * k)), cv2.LINE_AA)
    for i in np.arange(AREA[0], AREA[0] + AREA[2], 6):
        line((i, 2), (i, 142), (128, 133, 136), .05)
        line((-70, i + 72), (70, i + 72), (128, 133, 136), .05)
    for _ in range(26):
        p = np.array((rng.uniform(-35, 35), rng.uniform(6, 60)))
        for _ in range(12):
            q = p + rng.normal(0, .5, 2)
            line(p, q, (105, 108, 110), .02)
            p = q
    for _ in range(18):
        c, r = px(rng.uniform(-30, 30), rng.uniform(8, 45)), int(rng.uniform(.15, .6) * k)
        layer = img.copy()
        cv2.circle(layer, c, r, (118, 121, 122), -1, cv2.LINE_AA)
        img = cv2.addWeighted(layer, .55, img, .45, 0)
    yellow, white, red = (45, 190, 232), (235, 238, 238), (55, 60, 190)
    line((-60, LANE_Y), (60, LANE_Y), yellow, .18)
    for x, y in STANDS.values():
        line((x, LANE_Y), (x, y - 9), yellow, .15)
        line((x - .7, y - 9), (x + .7, y - 9), yellow, .15)
        for dx, dy in ((-4.5, .8), (4.5, .8), (0, -4.6)):
            cv2.circle(img, px(x + dx, y + dy), max(2, int(.12 * k)), (70, 74, 76), -1, cv2.LINE_AA)
    for y in (9, 15):
        for x in range(-40, 40, 3):
            line((x, y), (x + 1.6, y), white, .12)
    for g in GEAR_SPOTS:
        cv2.polylines(img, [np.array([px(*p) for p in g])], True, red, max(1, round(.08 * k)), cv2.LINE_AA)
    cv2.rectangle(img, px(-7, 16.4), px(-6.2, 17.2), (88, 92, 94), -1)
    for x in (-24, -8, 8, 24):
        cv2.circle(img, px(x, 42), max(2, int(.13 * k)), (200, 130, 60), -1, cv2.LINE_AA)
    img[px(0, 72)[1]:] = (62, 112, 96) + rng.normal(0, 6, (size - px(0, 72)[1], size, 1))
    return np.clip(img, 0, 255).astype(np.uint8)


class SceneRenderer:
    def __init__(self, world: World):
        from .renderer import Renderer, pose

        self.world, self.pose, self.rng = world, pose, np.random.default_rng(world.seed)
        r = self.r = Renderer(world.camera, ground_texture(world.seed), AREA)
        turn = lambda m: M.move(m, yaw=-np.pi / 2)      # meshes face +y, headings start at +x
        r.add("high", turn(M.light_single(True)))
        r.add("low", turn(M.light_single(False, (.55, .1, .1))))
        r.add("vehicle", turn(M.pickup()))
        r.add("fuel", turn(M.fuel_truck()))
        r.add("cone", M.traffic_cone())
        r.add("chock", M.chock())
        r.add("hangar", M.hangar(38, 20, 9))
        r.add("patch", M.box((1.5, 2.6, .004), colour=(.13, .14, .15)))
        r.add("lamp", M.ball(.11, (-4.3, 0, 2.78), (.35, .02, .02)))
        r.add("flash", M.ball(.24, (-4.3, 0, 2.8), (1, .08, .05), 1.0))
        a = np.linspace(0, 2 * np.pi, 33)
        disc = [q for i in range(32) for q in ((3.42, 0, 1.15), (3.42, .92 * np.cos(a[i]), 1.15 + .92 * np.sin(a[i])), (3.42, .92 * np.cos(a[i + 1]), 1.15 + .92 * np.sin(a[i + 1])))]
        r.add("disc", M._mesh(disc, (.25, .25, .27)))
        for i in range(12):
            r.add(f"prop{i}", turn(M.propeller(i * np.pi / 12)))
        vests = {"y": (.80, .95, .15), "o": (.95, .38, .08), "b": (.18, .24, .42)}
        for v, c in vests.items():
            for i in range(8):
                r.add(f"person{v}{i}", turn(M.person(.5 * np.sin(i * np.pi / 4), c)))
        for item, (size, colour) in DEBRIS.items():
            r.add(f"debris:{item}", turn(M.box(size, colour=colour, taper=.85)))

    def frame(self, t):
        items, w = [("hangar", self.pose(-31, 92)), ("hangar", self.pose(26, 94))], self.world
        for a in w.active(t):
            x, y, yaw, _ = a.at(t)
            p = self.pose(x, y, yaw)
            if a.kind == "person":
                _, _, v, *_ = a._table()
                i = int(np.clip(round((t - a.start) / .1), 0, len(v) - 1))
                stepping = int((t * 9) % 8) if np.hypot(*v[i]) > .3 else 0
                items.append((f"person{'yob'[int(hash_phase(a.name) * 3)]}{stepping}", p))
            elif a.kind == "aircraft":
                items += [(a.mesh, p), ("flash" if a.lit(t) else "lamp", p)]
                if a.running(t):
                    items += [(f"prop{int(t * 7919) % 12}", p, .35), ("disc", p, .22 + .1 * ((t * 31) % 1))]
                else:
                    items.append((f"prop{int(hash_phase(a.name) * 12)}", p))
            else:
                items.append((a.mesh, p))
        return self.r.draw(items, sun=w.sun, daylight=w.daylight(t), rng=self.rng)


def adsb_lines(world, rng, offset=0.0):
    """What a receiver on the field would log, one JSON object a second, in the readsb aircraft.json shape.

    Includes an aircraft only the receiver sees and, in the sample shift, a second aircraft sharing an address.
    """
    lat0, lon0 = ORIGIN
    north, east = 1 / 111132.0, 1 / (111320 * np.cos(np.radians(lat0)))
    for t in np.arange(0, world.length, 1.0):
        rows = []
        for a in world.active(t):
            if not a.adsb or (not a.running(t) and rng.random() > .0):
                continue
            x, y, yaw, speed = a.at(t)
            x, y = x + rng.normal(0, 1.6), y + rng.normal(0, 1.6)
            rows.append(dict(hex=a.adsb["hex"], type="adsb_icao", flight=a.adsb["flight"].ljust(8), t=a.adsb["type"], alt_baro="ground", gs=round(speed * 1.94384, 1),
                             track=round((90 - np.degrees(yaw)) % 360, 1), lat=round(lat0 + y * north, 6), lon=round(lon0 + x * east, 6), nac_p=9, seen_pos=round(float(rng.uniform(0, 1.2)), 1)))
        rows.append(dict(hex="0000F7", type="adsb_icao", flight="SIM777  ", t="P28A", alt_baro=int(1100 + t), gs=88.0, track=240.0, lat=round(lat0 + .03 - t * 2e-5, 6), lon=round(lon0 + .02, 6), nac_p=9, seen_pos=.4))
        if world.name == "sample shift" and 200 < t < 300:
            rows.append(dict(hex="0000A1", type="adsb_icao", flight="SIM909  ", t="C172", alt_baro=900, gs=75.0, track=90.0, lat=round(lat0 - .04, 6), lon=round(lon0 + t * 1e-4, 6), nac_p=8, seen_pos=.6))
        yield dict(now=round(world.start + t + offset, 2), messages=int(t * 9), aircraft=rows)


class VideoWriter:
    """H.264 through ffmpeg. Raises when ffmpeg fails instead of leaving a broken file."""

    def __init__(self, path, width, height, fps, crf=21, preset="veryfast"):
        self.path = str(path)
        self.proc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
                                      "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", self.path], stdin=subprocess.PIPE)

    def write(self, frame):
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait():
            raise RuntimeError(f"ffmpeg could not write {self.path}")


def render(world, out, fps=10, t0=0.0, t1=None, progress=None):
    """Write <out>.mp4, <out>.adsb.jsonl and <out>.truth.json."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    scene, cam, t1 = SceneRenderer(world), world.camera, t1 or world.length
    video = VideoWriter(out.with_suffix(".mp4"), cam.width, cam.height, fps)
    times = np.arange(round((t1 - t0) * fps)) / fps + t0
    truth = []
    for i, t in enumerate(times):
        video.write(scene.frame(t))
        if i % max(1, fps // 5) == 0:
            truth.append(dict(t=round(float(t - t0), 3), objects=world.truth(t)))
        if progress and i % 300 == 0:
            progress(i, len(times))
    video.close()
    with open(out.with_suffix(".adsb.jsonl"), "w") as f:
        for row in adsb_lines(world, np.random.default_rng(world.seed + 1)):
            f.write(json.dumps(row) + "\n")
    out.with_suffix(".truth.json").write_text(json.dumps(dict(
        world=world.name, simulated=True, start=world.start, fps=fps, length=float(t1 - t0), origin=ORIGIN, expected=world.expected,
        camera=dict(position=cam.position, target=cam.target, hfov_deg=cam.hfov_deg, width=cam.width, height=cam.height), frames=truth)))
    return out.with_suffix(".mp4")
