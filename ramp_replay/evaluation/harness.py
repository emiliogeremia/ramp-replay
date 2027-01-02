"""Marks the whole system against the truth of simulated clips.

The clips are real pictures of a made-up world: the stock detector sees them cold, and the camera is
calibrated from noisy simulated tape measurements. Scores here show whether the measuring and the
logic work. They do not show how the system would do on a real ramp, and every table says so.
"""
from __future__ import annotations

import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..core.config import _camera
from ..sim import datasets as D
from ..sim.truth import match, true_events
from ..sim.world import DEBRIS
from .stats import poisson_rate, wilson

BANDS = (("near", 0, 25), ("mid", 25, 40), ("far", 40, 95))
SIZES = (("under 40 px tall", 0, 40), ("40 to 80 px", 40, 80), ("80 px and up", 80, 4000))
CLASS = dict(aircraft="aircraft", vehicle="vehicle", fuel="vehicle", person="person")
OPERATING = .25                # boxes above this can start a track


def band(r):
    return next((n for n, a, b in BANDS if a <= r < b), "far")


def _iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def _hidden(o, others):
    """Share of a true box covered by things nearer to the camera."""
    b, grid = o["box"], np.zeros((12, 12), bool)
    gx, gy = np.meshgrid(np.linspace(b[0], b[2], 12), np.linspace(b[1], b[3], 12))
    for q in others:
        if q is not o and q["range"] < o["range"]:
            c, shrink = q["box"], .15 if q["kind"] == "aircraft" else 0      # an aircraft does not fill its box
            w = (c[2] - c[0]) * shrink
            grid |= (gx > c[0] + w) & (gx < c[2] - w) & (gy > c[1]) & (gy < c[3])
    return float(grid.mean())


def _score_boxes(rows, truth, out):
    seen = [dict(o, cls=CLASS[o["kind"]], hidden=_hidden(o, truth)) for o in truth]
    strong = rows[rows[:, 4] >= OPERATING] if len(rows) else rows
    used = set()
    from ..vision.detect import CLASSES
    for r in sorted(strong.tolist(), key=lambda r: -r[4]):
        best = max(((_iou(r, o["box"]), k) for k, o in enumerate(seen) if k not in used and CLASSES[int(r[5])] == o["cls"]), default=(0, None))
        if best[0] >= .5:
            used.add(best[1])
            continue
        # a box on something real but mostly hidden, clipped or loosely drawn is not a made-up object
        loose = any(_iou(r, o["box"]) > .1 and CLASSES[int(r[5])] == o["cls"] for o in seen)
        out["boxes"].append([CLASSES[int(r[5])], "loose" if loose else "wrong"])
    for k, o in enumerate(seen):
        if o["hidden"] < .5:
            out["objects"].append([o["cls"], round(o["box"][3] - o["box"][1]), round(o["range"], 1), int(k in used)])
        if k in used:
            out["boxes"].append([o["cls"], "right"])


def _score_tracks(run, truth, out):
    used = set()
    for o in truth:
        near = [(float(np.hypot(tr.pos[0] - o["x"], tr.pos[1] - o["y"])), tr) for tr in run.tracks if tr.pos is not None and tr.id not in used]
        near = [n for n in near if n[0] < 4]
        if not near:
            continue
        d, tr = min(near, key=lambda n: n[0])
        used.add(tr.id)
        out["places"].append([CLASS[o["kind"]], round(o["range"], 1), round(d, 3), round(float(tr.sigma), 3)])


def _score_gaps(run, world, t, out):
    """Measured clearance against true clearance, for everyone within 12 m of an aircraft."""
    from ..sim.truth import _gap, _outline
    near = lambda a, kinds: [(tr, a) for tr in run.tracks if tr.pos is not None and tr.cls in kinds and np.hypot(tr.pos[0] - a.at(t)[0], tr.pos[1] - a.at(t)[1]) < 3]
    now = world.active(t)
    for plane in (a for a in now if a.kind == "aircraft"):
        p = near(plane, ("aircraft",))
        for who in (a for a in now if a.kind in ("person", "vehicle", "fuel")):
            if np.hypot(*np.subtract(who.at(t)[:2], plane.at(t)[:2])) > 14:
                continue
            w = near(who, ("person", "vehicle", "object"))
            if p and w:
                g = run.space.gap(w[0][0], p[0][0])
                true = _gap(_outline(who.footprint(t)), _outline(plane.footprint(t)))
                x, y = who.at(t)[:2]
                out["gaps"].append([round(float(np.hypot(x - world.camera.position[0], y - world.camera.position[1])), 1), round(g.value, 2), round(true, 2), round(float(g.sigma), 2)])


def _score_heads(run, truth, out):
    areas = list(run.blur_areas())
    for o in truth:
        if o["kind"] != "person" or _hidden(o, truth) > .5:
            continue
        x0, y0, x1, y1 = o["box"]
        cx, cy, tall = (x0 + x1) / 2, y0 + .07 * (y1 - y0), y1 - y0
        out["heads"].append([round(tall), int(any(a[0] <= cx <= a[2] and a[1] <= cy <= a[3] for a in areas))])


def _true_milestones(world, a):
    """Times worked out from the true path and engine spans."""
    t = np.arange(a.start, min(a.end, world.length), .2)
    speed = np.array([a.at(v)[3] for v in t])
    stopped = next((float(v) for v, s, q in zip(t, speed, (a.at(v)[1] for v in t)) if s < .3 and q < 32), None)
    if stopped is None:
        return {}
    moved = next((float(v) for v, s in zip(t, speed) if v > stopped + 5 and s > .5), None)
    live = sorted(a.engine + a.beacon)
    off = max((e for s, e in live if s <= stopped), default=None)
    on = min((s for s, e in live if off is not None and s > off), default=None)
    return {k: v for k, v in dict(stopped=stopped, engine_off=off, engine_on=on, moved_off=moved).items() if v is not None and v < world.length - 3}


def _why_missed(store, e, t0):
    n = store.value("SELECT COUNT(DISTINCT ROUND(p.t)) FROM points p JOIN tracks k ON k.id=p.track WHERE p.t BETWEEN ? AND ? AND p.x BETWEEN ? AND ? AND p.y BETWEEN ? AND ? AND k.cls != 'aircraft'",
                    t0 + e["t0"] - 1, t0 + e["t1"] + 1, e["x"] - 4, e["x"] + 4, e["y"] - 4, e["y"] + 4)
    return "seen, but not flagged" if n else "never seen"


def run_clip(name, root, model=None, rules=None):
    """Play one clip through the real pipeline and collect raw marks. Needs the clip and its boxes on disk."""
    from ..ingest.sources import FileSource
    from ..pipeline import CameraRun
    from ..store import Store
    from ..vision.canary import blind_spot_map
    from ..vision.detect import CachedDetector, YoloDetector

    root, world, began = Path(root).resolve(), D.eval_world(name), time.time()
    clip, work = root / "samples" / f"{name}.mp4", Path(tempfile.mkdtemp(prefix="ramp-eval-"))
    cal = D.calibrate_simulated(world.camera, work / "cal.json", seed=world.seed)
    adsb = clip.with_suffix(".adsb.jsonl")
    site = dict(root=work, zone=D.ZONE)
    cam = _camera(name, D.ramp_camera(name, str(clip), "cal.json", str(adsb)), site)
    if rules:
        cam["rules"] = rules
    store, source = Store(":memory:"), FileSource(clip)
    detector = CachedDetector(YoloDetector(model or "yolo11m.pt", folder=root / "models"), clip, root / "data" / "detections")
    run = CameraRun(site, cam, store, work / "media", detector, source.size, source.fps, save_video=False)
    out = dict(name=name, seconds=world.length, calibration=cal.quality(), objects=[], boxes=[], places=[], gaps=[], heads=[], targets=[], map=None)
    points = np.array([(x, y) for x in np.arange(-25, 26, 5.0) for y in np.arange(10, 70, 5.0)])
    pixels = world.camera.project(np.column_stack([points, np.zeros(len(points))]))[0]
    inside = (pixels[:, 0] > 0) & (pixels[:, 0] < source.size[0]) & (pixels[:, 1] > 0) & (pixels[:, 1] < source.size[1])
    points, pixels = points[inside], pixels[inside] + np.random.default_rng(world.seed).normal(0, 2, (inside.sum(), 2))
    placed, r = cal.to_ground(pixels), np.hypot(*(points - world.camera.position[:2]).T)
    out["tape"] = [[round(float(a), 1), round(float(e), 3), round(float(np.sqrt(np.trace(c))), 3)] for a, e, c in zip(r, np.linalg.norm(placed - points, axis=1), cal.covariance(points))]
    try:
        for i, t, frame in source.frames():
            run.step(i, t, frame, i % 2 == 0)
            if i % 10 == 0 and name not in D.TARGETS:
                truth = [o for o in world.truth(t) if o["box"] and o["kind"] in CLASS]
                _score_boxes(detector(frame, t, index=i), truth, out)
                _score_tracks(run, truth, out)
                _score_heads(run, truth, out)
                if i % 20 == 0:
                    _score_gaps(run, world, t, out)
            if name in D.TARGETS and out["map"] is None and t >= D.TARGET_AT - 1.5:
                out["map"] = blind_spot_map(run.fod, run.pose)
    finally:
        session = run.finish()
    start = store.value("SELECT started FROM sessions")
    rows = store.incidents("i.session=?", (session,), "i.start", 10000)
    flags = [dict(kind=q["kind"], t0=q["start"] - start, t1=(q["end"] or q["key_time"]) - start, x=q["x"], y=q["y"], title=q["title"], note=q["note"]) for q in rows]
    for f in flags:
        if f["kind"] == "fod":
            f["t1"] = world.length
    if name in D.TARGETS:
        _score_targets(world, flags, out)
    else:
        events = true_events(world)
        pairs, extra, missed = match([f for f in flags if f["kind"] != "camera"], events)
        plain = [f for f in flags if f["kind"] != "camera"]
        out["events"] = [dict(kind=e["kind"], who=list(e["who"]), t0=round(e["t0"], 1), t1=round(e["t1"], 1), range=round(e["range"], 1), best=e["best"], hit=not any(e is m for m in missed),
                              why=_why_missed(store, e, start) if any(e is m for m in missed) else "") for e in events]
        out["by_middle"] = _by_the_middle(world, plain, events)
        again = [n for n, k in extra if k is not None]
        out["false"] = [plain[n] for n, k in extra if k is None] + [f for f in flags if f["kind"] == "camera"]
        out["flags"], out["repeats"] = len(flags), len(again)
        out["turns"], out["names"] = _score_turns(store, world, start), _score_names(store, world, start)
    out["capped"], out["ran_s"], out["stats"] = len(run.rules.capped), round(time.time() - began, 1), run.stats
    store.close()
    return out


def _by_the_middle(world, flags, events):
    """[found, false] when a close vehicle is placed by its middle, as rounds 1 and 2 did it. Kept so the rounds can be compared."""
    def middle(e):
        if e["kind"] != "proximity":
            return e
        actor, times = next(a for a in world.actors if a.name == e["who"][0]), np.arange(e["t0"], e["t1"] + .01, .2)
        places = np.array([actor.at(t)[:2] for t in times])
        x, y = places[np.hypot(*(places - (e["x"], e["y"])).T).argmin()]
        return {**e, "x": float(x), "y": float(y)}
    pairs, extra, _ = match(flags, [middle(e) for e in events])
    return [len(pairs), sum(k is None for _, k in extra)]


def _score_targets(world, flags, out):
    fod, used = [f for f in flags if f["kind"] == "fod"], set()
    for a in world.actors:
        x, y, *_ = a.at(a.start)
        r = float(np.hypot(x - world.camera.position[0], y - world.camera.position[1]))
        box = world.box(a, a.start)
        hit = next((k for k, f in enumerate(fod) if k not in used and np.hypot(f["x"] - x, f["y"] - y) < 1.2), None)
        if hit is not None:
            used.add(hit)
        px = world.camera.project(np.array([[x - .05, y, 0], [x + .05, y, 0]]))[0]
        out["targets"].append(dict(item=a.name, size=max(DEBRIS[a.name][0][:2]), range=round(r, 1), px=round(float(np.hypot(*(px[1] - px[0])) * 10 * max(DEBRIS[a.name][0][:2])), 1),
                                   found=hit is not None, off=None if hit is None else round(float(np.hypot(fod[hit]["x"] - x, fod[hit]["y"] - y)), 2), inside=box is not None or r > 0, x=x, y=y))
    out["events"], out["turns"], out["names"], out["repeats"], out["flags"] = [], [], [], 0, len(flags)
    out["false"] = [f for k, f in enumerate(fod) if k not in used] + [f for f in flags if f["kind"] != "fod"]


def _score_turns(store, world, start):
    out = []
    for u in store.rows("SELECT * FROM turns WHERE partial=0"):
        marks = {m["name"]: m["t"] - start for m in store.rows("SELECT name, t FROM milestones WHERE turn=?", u["id"])}
        if "stopped" not in marks:
            continue
        from ..sim.world import STANDS
        sx = STANDS[u["stand"][-2:]][0]
        plane = [a for a in world.actors if a.kind == "aircraft" and abs(a.at(marks["stopped"])[0] - sx) < 3 and abs(a.at(marks["stopped"])[1] - 29) < 5 and a.on(marks["stopped"])]
        if plane:
            true = _true_milestones(world, plane[0])
            out += [[k, round(true[k], 1), round(marks[k], 1) if k in marks else None] for k in true]
    return out


def _score_names(store, world, start):
    """Each aircraft track: what it was called, and what it really was."""
    out = []
    for k in store.rows("SELECT * FROM tracks WHERE cls='aircraft' AND last - first > 8"):
        p = store.row("SELECT t, x, y FROM points WHERE track=? AND x IS NOT NULL ORDER BY ABS(t - ?) LIMIT 1", k["id"], (k["first"] + k["last"]) / 2)
        near = [] if p is None else [(np.hypot(a.at(p["t"] - start)[0] - p["x"], a.at(p["t"] - start)[1] - p["y"]), a) for a in world.active(p["t"] - start) if a.kind == "aircraft"]
        d, a = min(near, key=lambda n: n[0], default=(99, None))
        true = None if d > 5 else a.adsb["flight"] if a.adsb and a.start >= 0 and a.running(max(a.start, .1)) else ""
        if true is not None:
            out.append([k["label"] or "", true, k["identity_confidence"]])
    return out


# ------------------------------------------------------------ adding it up
def _share(hits, n):
    low, high = wilson(hits, n)
    return dict(hits=int(hits), n=int(n), share=round(hits / n, 3) if n else None, low=round(low, 3), high=round(high, 3))


def _spread(values):
    v = np.abs(np.asarray(values, float))
    return dict(n=0) if not len(v) else dict(n=len(v), median=round(float(np.median(v)), 2), p90=round(float(np.quantile(v, .9)), 2), worst=round(float(v.max()), 2))


def add_up(clips):
    """One scorecard from the raw marks of several clips."""
    every = lambda k: [x for c in clips for x in c[k]]
    hours = sum(c["seconds"] for c in clips if c["name"] not in D.TARGETS) / 3600
    objects, boxes, events, false = every("objects"), every("boxes"), every("events"), [dict(f, clip=c["name"]) for c in clips for f in c["false"]]
    playable = [f for f in false if f["clip"] not in D.TARGETS]
    out = dict(clips=[c["name"] for c in clips], hours=round(hours, 3))
    out["detector"] = {cls: dict(
        recall=_share(sum(o[3] for o in objects if o[0] == cls), sum(o[0] == cls for o in objects)),
        precision=_share(sum(b == [cls, "right"] for b in boxes), sum(b[0] == cls and b[1] != "loose" for b in boxes)),
        by_range={n: _share(sum(o[3] for o in objects if o[0] == cls and a <= o[2] < b), sum(o[0] == cls and a <= o[2] < b for o in objects)) for n, a, b in BANDS},
        by_size={n: _share(sum(o[3] for o in objects if o[0] == cls and a <= o[1] < b), sum(o[0] == cls and a <= o[1] < b for o in objects)) for n, a, b in SIZES}) for cls in ("aircraft", "vehicle", "person")}
    kinds = sorted({e["kind"] for e in events} | {f["kind"] for f in playable})
    out["events"] = {}
    for k in ["all", *kinds]:
        e, f = [x for x in events if k in ("all", x["kind"])], [x for x in playable if k in ("all", x["kind"])]
        hits = sum(x["hit"] for x in e)
        out["events"][k] = dict(true=len(e), recall=_share(hits, len(e)), precision=_share(hits, hits + len(f)), false=len(f), false_per_hour={a: b if b is None else round(b, 2) for a, b in poisson_rate(len(f), hours).items()} if hours else None,
                                by_range={n: _share(sum(x["hit"] for x in e if band(x["range"]) == n), sum(band(x["range"]) == n for x in e)) for n, *_ in BANDS})
    out["missed"] = [dict(e, clip=c["name"]) for c in clips for e in c["events"] if not e["hit"]]
    out["false_alarms"], out["repeats"] = false, sum(c["repeats"] for c in clips)
    old = [c["by_middle"] for c in clips if "by_middle" in c]
    out["by_middle"] = dict(found=sum(a for a, _ in old), false=sum(b for _, b in old), true=len(events)) if old else None
    places, gaps, tape = every("places"), every("gaps"), every("tape")
    out["distance"] = {n: dict(point=_spread([p[1] for p in tape if a <= p[0] < b]), object=_spread([p[2] for p in places if a <= p[1] < b]), clearance=_spread([g[1] - g[2] for g in gaps if a <= g[0] < b and g[2] > .3]),      # things that touch are easy to measure, so they stay out of the headline
                               clearance_touching_too=_spread([g[1] - g[2] for g in gaps if a <= g[0] < b]),
                               within_one_sigma=_share(sum(abs(g[1] - g[2]) <= g[3] for g in gaps if a <= g[0] < b), sum(a <= g[0] < b for g in gaps)),
                               within_two_sigma=_share(sum(abs(g[1] - g[2]) <= 2 * g[3] for g in gaps if a <= g[0] < b), sum(a <= g[0] < b for g in gaps))) for n, a, b in BANDS}
    out["calibration"] = {c["name"]: dict(residual_px=round(c["calibration"]["residual_px_rms"], 2), residual_m=round(c["calibration"]["residual_m_rms"], 3), leave_one_out_m=round(c["calibration"]["leave_one_out_rms_m"], 3), points=c["calibration"]["points"]) for c in clips}
    turns = every("turns")
    out["milestones"] = {k: dict(_spread([m[2] - m[1] for m in turns if m[0] == k and m[2] is not None]), seen=_share(sum(m[2] is not None for m in turns if m[0] == k), sum(m[0] == k for m in turns))) for k in ("stopped", "engine_off", "engine_on", "moved_off")}
    names = every("names")
    out["identity"] = dict(tracks=len(names), named_right=sum(bool(a) and a == b for a, b, _ in names), named_wrong=sum(bool(a) and a != b for a, b, _ in names), left_unnamed=sum(not a and bool(b) for a, b, _ in names), no_adsb_left_unnamed=sum(not a and not b for a, b, _ in names))
    heads = every("heads")
    out["privacy"] = {n: _share(sum(h[1] for h in heads if a <= h[0] < b), sum(a <= h[0] < b for h in heads)) for n, a, b in SIZES}
    out["targets"] = _targets(clips)
    return out


def _targets(clips):
    clips = [c for c in clips if c["targets"]]
    rows = [t for c in clips for t in c["targets"]]
    if not rows:
        return None
    near = lambda t: t["range"] < 30
    items = {i: dict(size_cm=round(100 * max(DEBRIS[i][0][:2]), 1), all=_share(sum(t["found"] for t in rows if t["item"] == i), sum(t["item"] == i for t in rows)), within_30m=_share(sum(t["found"] for t in rows if t["item"] == i and near(t)), sum(t["item"] == i and near(t) for t in rows))) for i in DEBRIS}
    px = {f"{a} to {b} px": _share(sum(t["found"] for t in rows if a <= t["px"] < b), sum(a <= t["px"] < b for t in rows)) for a, b in ((0, 2), (2, 4), (4, 6), (6, 9), (9, 15), (15, 200))}
    agree = [0, 0, 0, 0]                 # map said yes / no against found yes / no
    for c in clips:
        for t in c["targets"]:
            cell = min((q for q in c["map"]["cells"] if not q["covered"]), key=lambda q: np.hypot(q["x"] - t["x"], q["y"] - t["y"]), default=None) if c["map"] else None
            if cell and np.hypot(cell["x"] - t["x"], cell["y"] - t["y"]) < 2.5:
                least = cell["found"].get("grey metal")
                agree[(0 if least is not None and least <= t["size"] else 2) + (0 if t["found"] else 1)] += 1
    off = [t["off"] for t in rows if t["off"] is not None]
    faa = [i for i in DEBRIS if i not in ("shop rag", "tow bar", "clipboard", "foam block")]
    return dict(items=items, by_pixels=px, faa_share=_share(sum(t["found"] for t in rows if t["item"] in faa), sum(t["item"] in faa for t in rows)), faa_share_within_30m=_share(sum(t["found"] for t in rows if t["item"] in faa and near(t)), sum(t["item"] in faa and near(t) for t in rows)),
                location_error_m=_spread(off), map_check=dict(said_yes_found=agree[0], said_yes_missed=agree[1], said_no_found=agree[2], said_no_missed=agree[3]), false=sum(len(c["false"]) for c in clips))


def smallest_reliable(targets, share=.9, least=6):
    """Smallest width in pixels at which at least `share` of the test items were found."""
    for name, s in targets["by_pixels"].items():
        if s["n"] >= least and s["share"] >= share:
            return name
    return None


def evaluate(names, root, workers=3, progress=None):
    root = str(root)
    with ProcessPoolExecutor(min(workers, len(names))) as pool:
        jobs = {n: pool.submit(run_clip, n, root) for n in names}
        out = []
        for n, j in jobs.items():
            out.append(j.result())
            if progress:
                progress(n, out[-1]["ran_s"])
    return out
