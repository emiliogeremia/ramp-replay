"""The simulated clips: one sample shift for the product, and a development and a test set for evaluation.

The test set uses camera positions and light that the development set never has. All thresholds
are tuned on the development set only.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from ..core.camera import PinholeCamera
from .world import CAMERA, DEBRIS, World, debris, propeller_world, random_world, sample_shift

ZONE = "America/New_York"
SAMPLE_START = datetime(2026, 12, 15, 14, 0, tzinfo=ZoneInfo(ZONE)).timestamp()
OVERCAST, DUSK, LOW = (-.1, -.1, 1.0), (-.8, -.2, .45), (.85, -.1, .38)

EVAL = {
    "dev-1": dict(seed=101), "dev-2": dict(seed=102, camera=PinholeCamera((9, -4, 6.5), (-2, 27, 0), 66), light=[(0, .8)]),
    "test-1": dict(seed=201, camera=PinholeCamera((-12, -5, 9), (1, 28, 0), 64)),
    "test-2": dict(seed=202, camera=PinholeCamera((0, -9, 11), (0, 27, 0), 60), light=[(0, .7)], sun=OVERCAST),
    "test-3": dict(seed=203, camera=PinholeCamera((14, -3, 7), (-3, 27, 0), 66), sun=LOW),
    "test-4": dict(seed=204, camera=PinholeCamera((4, -7, 5), (0, 27, 0), 68)),
    "test-5": dict(seed=205, camera=PinholeCamera((-5, -6, 8.5), (0, 27, 0), 66), light=[(0, .28)], sun=DUSK),
    "test-6": dict(seed=206, camera=PinholeCamera((0, -12, 13), (0, 28, 0), 56)),
}
EVAL_MINUTES = 1.5
# Round 1 of the test, with clouds passing. It showed clear faults, they were fixed with these clips, and so these are tuning clips now.
CLOUDS = [(0, 1), (280, 1), (300, .62), (520, .62), (560, 1), (800, .9), (815, .5), (900, .5), (930, 1), (1200, .8)]
LONG = {
    "long-1": dict(seed=301, camera=PinholeCamera((-7, -7, 8), (1, 27, 0), 66), light=CLOUDS),
    "long-2": dict(seed=302, camera=PinholeCamera((6, -5, 10), (-1, 28, 0), 64), sun=LOW, light=CLOUDS),
    "long-3": dict(seed=303, camera=PinholeCamera((0, -8, 6.5), (0, 27, 0), 66), light=[(t, .9 * v) for t, v in CLOUDS]),
}
# Round 2: made after the fixes, scored once, and with other cameras, traffic and clouds.
HELD = {
    "held-1": dict(seed=911, camera=PinholeCamera((-10, -4, 7.5), (2, 28, 0), 66), light=[(0, .9), (140, .9), (170, .5), (420, .55), (450, 1), (700, 1), (712, .65), (790, .7), (800, 1), (1200, .9)]),
    "held-2": dict(seed=912, camera=PinholeCamera((9, -7, 9.5), (-2, 27, 0), 62), light=[(0, .6), (240, .6), (300, 1), (610, 1), (640, .7), (900, .45), (1010, .8), (1200, 1)]),
    "held-3": dict(seed=913, camera=PinholeCamera((1, -6, 8), (1, 27, 0), 68), sun=LOW, light=[(0, 1), (90, 1), (100, .6), (160, .6), (175, 1), (520, .9), (535, .55), (760, .6), (775, 1), (1200, .7)]),
}
LONG_MINUTES = 20.0


def _drawn(seed):
    """Camera, sun and clouds drawn by chance from the range the earlier rounds used, so that nobody can pick kind ones."""
    import numpy as np

    rng = np.random.default_rng(seed)
    u = lambda a, b: round(float(rng.uniform(a, b)), 2)
    camera = PinholeCamera((u(-12, 12), u(-9, -4), u(6.5, 10.5)), (u(-2, 2), u(27, 28), 0), u(62, 68))
    t, light = 0.0, [(0, u(.6, 1))]
    while t < 1200:
        t = round(t + u(60, 300), 1)
        light += [(t, light[-1][1]), (round(t + u(10, 60), 1), u(.5, 1))]
        t = light[-1][0]
    return dict(seed=seed, camera=camera, light=light, sun=[None, OVERCAST, LOW][int(rng.integers(3))])


# Round 3: two hours nobody has looked at, scored once.
ROUND3 = {f"third-{k}": _drawn(3100 + k) for k in range(1, 7)}
# Ten minutes each in which nearly everyone walks up to a propeller that is live, or was a moment ago. The first two are for tuning, the others are scored once.
PROPS = {f"props-{k}": _drawn(4100 + k) for k in range(1, 7)}
PROPS_DEV, PROPS_HELD, PROPS_MINUTES = list(PROPS)[:2], list(PROPS)[2:], 10.0
# The items of FAA AC 150/5220-24, as listed in DOT/FAA/TC-24/29, set out on an empty ramp with no one around.
TARGETS = {"targets-1": dict(seed=401), "targets-2": dict(seed=402, camera=PinholeCamera((5, -6, 6.5), (0, 27, 0), 66), sun=OVERCAST),
           "targets-3": dict(seed=921, camera=PinholeCamera((-4, -7, 8.5), (0, 27, 0), 64)), "targets-4": dict(seed=922, camera=PinholeCamera((6, -5, 7), (0, 27, 0), 66), sun=LOW),
           **{f"targets-{k}": {n: v for n, v in _drawn(5100 + k).items() if n != "light"} for k in (5, 6, 7)}}
# The same test through a camera with four times the pixels, because on a 1920 pixel picture many of the items are one or two pixels wide.
SHARP = {f"targets-{k}-4k": {n: replace(v, width=3840, height=2160) if n == "camera" else v for n, v in _drawn(5200 + k).items() if n != "light"} for k in (1, 2, 3)}
TARGETS |= SHARP
TARGETS_HELD, SHARP_HELD = ["targets-6", "targets-7"], ["targets-2-4k", "targets-3-4k"]       # scored once. The others were used for tuning
TARGET_AREA, TARGET_SECONDS, TARGET_AT = (-14.0, 12.0, 14.0, 41.0), 40.0, 12.0


def targets_world(seed, camera, sun=None, seconds=TARGET_SECONDS):
    """Every test item about six times over, at least 2.9 m apart, all appearing at once."""
    import numpy as np

    rng, (x0, y0, x1, y1) = np.random.default_rng(seed), TARGET_AREA
    spots = [(x, y) for y in np.arange(y0, y1, 3) for x in np.arange(x0, x1 + .1, 3.1)]
    items = (list(DEBRIS) * 7)[:len(spots)]
    actors = [debris(item, x + rng.uniform(-.1, .1), y + rng.uniform(-.05, .05), TARGET_AT, seconds, float(rng.uniform(0, 3))) for item, (x, y) in zip(rng.permutation(items), spots)]
    return World("targets", actors, seconds, SAMPLE_START, camera, seed=seed, **(dict(sun=sun) if sun else {}))


def eval_world(name):
    if name in TARGETS:
        w = targets_world(**{"camera": CAMERA, **TARGETS[name]})
        w.name = name
        return w
    spec = dict({**EVAL, **LONG, **HELD, **ROUND3, **PROPS}[name])
    sun, make = spec.pop("sun", None), propeller_world if name in PROPS else random_world
    w = make(minutes=EVAL_MINUTES if name in EVAL else PROPS_MINUTES if name in PROPS else LONG_MINUTES, start=SAMPLE_START, camera=spec.pop("camera", CAMERA), **spec)
    w.name = name
    if sun:
        w.sun = sun
    return w


def build(name, folder, force=False, progress=None):
    """Render one clip by name ("sample", or a key of EVAL, LONG, HELD, ROUND3, PROPS or TARGETS) unless it is already there."""
    from .scene import render

    out = Path(folder) / name
    if force or not out.with_suffix(".truth.json").exists():
        render(sample_shift(SAMPLE_START) if name == "sample" else eval_world(name), out, progress=progress)
    return out.with_suffix(".mp4")


# Six painted spots someone could tape-measure on a real ramp: lead-in bars, tie-downs and slab corners.
TAPED = [(-15.0, 20.0), (15.0, 20.0), (0.0, 20.0), (-4.5, 29.8), (19.5, 29.8), (-24.0, 42.0), (24.0, 42.0), (-6.6, 16.8)]


def tape_points(camera, seed=5, click_px=1.0, tape_m=.02):
    """What a person with a tape measure and a mouse would get: the right spots, each a little off."""
    import numpy as np

    rng, ground = np.random.default_rng(seed), np.array(TAPED)
    px = camera.project(np.column_stack([ground, np.zeros(len(ground))]))[0]
    seen = (px[:, 0] > 5) & (px[:, 0] < camera.width - 5) & (px[:, 1] > 5) & (px[:, 1] < camera.height - 5)
    return (px + rng.normal(0, click_px, px.shape))[seen], (ground + rng.normal(0, tape_m, ground.shape))[seen]


def calibrate_simulated(camera, path, seed=5):
    from ..calibration import fit

    image, ground = tape_points(camera, seed)
    cal = fit(image, ground, (camera.width, camera.height), note="Simulated tape measurements with 1 px and 2 cm of error added")
    cal.save(path)
    return cal


def ramp_camera(title, source, calibration, adsb=None, kind="clock", weather=None):
    """Site-file block for the made-up ramp, shared by the sample site and the evaluation clips."""
    from .scene import ORIGIN
    from .world import GEAR_SPOTS, SERVICE_ROAD, STANDS, TAXILANE

    zones = [dict(name=f"Stand {n}", kind="stand", polygon=[[x - 5.6, 22.5], [x + 5.6, 22.5], [x + 5.6, 37], [x - 5.6, 37]],
                  rules=[dict(who="vehicle", when="stand_empty", message="{who} crossing empty stand " + n)]) for n, (x, _) in STANDS.items()]
    zones.append(dict(name="Taxilane", kind="taxilane", polygon=[list(map(float, p)) for p in TAXILANE], rules=[dict(who="person", when="always", message="{who} on foot in the taxilane")]))
    zones.append(dict(name="Service road", kind="road", polygon=[list(map(float, p)) for p in SERVICE_ROAD]))
    zones += [dict(name=f"Gear spot {n}", kind="gear", polygon=[list(map(float, p)) for p in g]) for n, g in zip(STANDS, GEAR_SPOTS)]
    cam = dict(title=title, source=source, provenance="simulated", timebase=dict(kind=kind, start="2026-12-15T14:00:00"), calibration=calibration, watch=[[[-24, 11], [24, 11], [24, 42], [-24, 42]]], zones=zones, idle_s=45,
               targets=[dict(name="Engine off after stopping", start="stopped", end="engine_off", target=60), dict(name="Someone alongside", start="stopped", end="first_person", target=120),
                        dict(name="Whole turnaround", start="stopped", end="moved_off", target=330)])
    if adsb:
        cam["adsb"] = dict(recording=adsb, lat=ORIGIN[0], lon=ORIGIN[1], bearing=0)
    if weather:
        cam["weather"] = weather
    return cam


METARS = """# Made-up weather for the sample shift. Station XXXX does not exist.
METAR XXXX 151753Z 20008KT 10SM FEW035 26/18 A3002
METAR XXXX 151853Z 21011KT 10SM SCT035 26/19 A3001
METAR XXXX 151953Z 22013G21KT 6SM -RA BKN030 24/21 A2999
"""


def write_sample_site(root):
    """config/site.yaml, its calibration and its weather file."""
    import yaml

    root = Path(root)
    (root / "config").mkdir(exist_ok=True)
    calibrate_simulated(CAMERA, root / "config/calibration/sample-ramp.json")
    (root / "config/sample-weather.txt").write_text(METARS)
    site = dict(name="Sample Field (simulated)", zone=ZONE, retention_days=30, detector=dict(model="yolo11m.pt", size=1280, per_second=5),
                cameras={"sample-ramp": ramp_camera("Training ramp", "samples/sample.mp4", "config/calibration/sample-ramp.json", "samples/sample.adsb.jsonl", weather="config/sample-weather.txt")})
    text = "# The sample site. It is a simulation and no real airport.\n# Distances are metres on the pavement, x to the right and y away from the camera. Times are seconds.\n"
    (root / "config/site.yaml").write_text(text + yaml.safe_dump(site, sort_keys=False, width=180))


def prepare(name, root, progress=None):
    """Render a clip and run the detector over it once, so later runs only replay the boxes. Returns the clip."""
    from ..ingest.sources import FileSource
    from ..vision.detect import CachedDetector, YoloDetector

    clip = build(name, Path(root) / "samples", progress=progress)
    boxes = CachedDetector(YoloDetector(folder=Path(root) / "models"), clip, Path(root) / "data" / "detections")
    source = FileSource(clip)
    wanted = range(0, source.count, 2)
    if set(wanted) - boxes.rows.keys():
        for index, t, frame in source.frames():
            if index % 2 == 0:
                boxes(frame, t, index=index)
            if progress and index % 300 == 0:
                progress(index, source.count)
        boxes.save()
    return clip
