"""One camera from first frame to stored session. Live streams and files take the same path."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .adsb.feeds import LiveFeed, read_recording
from .adsb.fusion import Anchor, Fusion, label_of
from .calibration import Calibration
from .calibration.guard import CameraGuard, Health
from .calibration.pose import CameraPose
from .core.config import ready, resolve
from .core.geom import inside
from .core.timebase import Timebase, label
from .ingest.sources import is_stream, open_source
from .render import evidence
from .rules.engine import Incident, RuleEngine, SEVERITY
from .rules.facts import Fact, FactLog
from .rules.space import GroundSpace, PictureSpace
from .rules.turnaround import TurnaroundWatch
from .store.recorder import Recorder
from .tracking.tracker import Tracker
from .vision.canary import blind_spot_map
from .vision.detect import CachedDetector, YoloDetector
from .vision.engines import EngineWatch
from .vision.fod import FodWatch
from .vision.movers import MoverWatch
from .vision.privacy import redact, regions
from .weather import read_file, spans

BLIND_MAP_EVERY_S, GUARD_EVERY_S = 300.0, 4.0
BAD_CAMERA = {"moved": "Camera has moved, distances withdrawn", "covered": "Camera view is blocked", "frozen": "Camera picture is frozen", "dark": "Camera picture is black", "blurred": "Camera picture is out of focus"}


class CameraRun:
    """Everything that watches one camera. `frame` may be None for a simulated history without pictures."""

    def __init__(self, site, cam, store, media, detector, size=(1920, 1080), fps=10.0, timebase=None, engines=None, feed=None, save_video=True, provenance=None):
        self.site, self.cam, self.store, self.media, self.detector, self.size, self.fps = site, cam, store, Path(media), detector, size, fps
        ready(cam)
        cal = Calibration.load(resolve(site, cam["calibration"])) if cam["calibration"] else None
        self.cal, self.pose = cal, CameraPose(cal) if cal else None
        self.space = GroundSpace(cal) if cal else PictureSpace(cam["perspective"])
        self.timebase = timebase or Timebase.from_config(cam["timebase"], site["zone"])
        person = None if cal else self.space.height
        self.tracker = Tracker(cal, self.pose, person, cam["tracker"], size)
        self.rules = RuleEngine(self.space, cam["zones"], cam["rules"])
        self.turns = TurnaroundWatch(self.space, cam["zones"], cam["idle_s"])
        self.facts = FactLog(self.space, cam["zones"])
        self.engines = engines or EngineWatch(self.pose, fps)
        self.fusion, self.feed = None, feed
        if cam["adsb"] and cal:
            a = cam["adsb"]
            self.fusion = Fusion(Anchor(a["lat"], a["lon"], a.get("bearing", 0.0)), a.get("offset", 0.0))
            if feed is None:
                self.feed = iter(read_recording(resolve(site, a["recording"]))) if "recording" in a else LiveFeed(a["url"])
        self.waiting = None
        self.movers = MoverWatch(cal, self.pose, size) if cal else None
        self.fod = self._fod() if cam["watch"] else None
        self.guard, self.health, self.bad, self.last_guard, self.last_map = None, Health("ok"), None, -1e9, -1e9
        self.keep, self.fod_open, self.names, self.heard_at, self.alert_ids = {}, {}, {}, -1e9, {}
        self.stats = dict(frames=0, looked=0, detect_s=0.0, total_s=0.0, gear_kept_quiet=0, too_far_to_measure=0)
        self.save_video, self.video, self.view = save_video, None, None
        self.rec = Recorder(store, cam["key"], cam["title"], self.timebase, provenance or cam["provenance"], detector.provenance, cal is not None,
                            dict(zones=cam["zones"], rules=self.rules.rules, targets=cam["targets"], idle_s=cam["idle_s"], watch=cam["watch"], size=list(size)), cal.quality() if cal else None)
        self.folder = self.media / f"session-{self.rec.session}"
        if cam["weather"]:
            self._weather(resolve(site, cam["weather"]))
        self.tracks, self.raw, self.running, self.now, self.discs = [], np.zeros((0, 6)), {}, 0.0, []

    def _fod(self):
        px = [self.cal.to_image(p) if self.cal else np.array(p) for p in self.cam["watch"]]
        px = [np.clip(p, -8000, 8000) for p in px]
        gear = [(z["name"], z["polygon"]) for z in self.cam["zones"] if z["kind"] == "gear"]
        return FodWatch(px, self.cal, gear, self.cam["fod"], person_height=None if self.cal else self.space.height, pose=self.pose, size=self.size)

    def _weather(self, path):
        from datetime import datetime, timezone
        if self.timebase.kind != "clock":
            return
        for name, a, b, raw in spans(read_file(path, datetime.fromtimestamp(self.timebase.start, timezone.utc))):
            self.store.insert("facts", session=self.rec.session, kind="weather", zone=name, start=a, end=b, confidence=1.0, source=raw)

    # ------------------------------------------------------------ one frame
    def step(self, index, t, frame, look=True):
        began = time.perf_counter()
        self.now, self.stats["frames"] = t, self.stats["frames"] + 1
        if frame is not None:
            self.engines.look(frame, self.tracks, t)
        if look:
            self._look(index, t, frame)
        if frame is not None:
            self._picture(t, frame)
        self.stats["total_s"] += time.perf_counter() - began

    def _look(self, index, t, frame):
        a = time.perf_counter()
        rows = self.detector(frame, t, index=index) if isinstance(self.detector, CachedDetector) else self.detector(frame, t)
        self.stats["detect_s"] += time.perf_counter() - a
        self.stats["looked"] += 1
        self.raw = rows
        if self.cam["ignore"] and len(rows):
            rows = rows[[not any(inside(p, (r[0] + r[2]) / 2, (r[1] + r[3]) / 2) for p in self.cam["ignore"]) for r in rows]]
        if len(rows):
            rows = rows[[not self.tracker.merged(r) for r in rows]]
        if frame is not None and self.movers:
            still = [tr for tr in self.tracks if tr.cls == "aircraft" and tr.pos is not None and tr.hits > 15 and not tr.moving and not tr.leaving]
            discs = self.discs = [self.engines.disc(tr) for tr in still] if getattr(self.engines, "pictures", False) else []
            known = [(r[:4], r[5] == 0) for r in rows] + [(tr.box, True) for tr in self.tracks if tr.cls == "aircraft"]
            extra = self.movers(frame, known, t, still, discs, [tr.box for tr in self.tracks if tr.cls != "aircraft"])
            rows = np.concatenate([rows, extra]) if len(extra) else rows
            self.tracker.hold(self.movers.there, t)
        self.raw = rows
        self.tracks = self.tracker.update(rows, t)
        if frame is not None and t - self.last_guard >= GUARD_EVERY_S:
            self._check_camera(frame, t)
        self.running = self.engines.state(self.tracks, t)
        if self.fusion:
            self._listen(t)
        self.rec.step(self.tracks, t, self.running)
        for f in self.facts.update(self.tracks, t, self.running, self.health):
            self.rec.fact(f)
        if self.bad:
            return                          # a camera that cannot be trusted raises no ramp alerts
        opened, closed = self.rules.update(self.tracks, t, self.running, getattr(self.engines, "proof", None))
        for i in opened:
            self.rec.incident(i)
        for i in closed:
            self._close(i)
        heard = {k: n.confidence for k, n in self.names.items() if t - n.last_heard < 15}
        for turn in sum(self.turns.update(self.tracks, t, self.running, heard), []):
            self.rec.turn(turn)
        if frame is not None and self.fod:
            self._pavement(frame, t)

    def _listen(self, t):
        if t - self.heard_at < .95:
            return
        self.heard_at, now = t, self.timebase.at(t)
        if isinstance(self.feed, LiveFeed):
            try:
                self.fusion.hear(*self.feed.read())
            except (OSError, ValueError, KeyError):
                self.stats["receiver_errors"] = self.stats.get("receiver_errors", 0) + 1
        else:
            while True:
                self.waiting = self.waiting or next(self.feed, None)
                if self.waiting is None or self.waiting[0] - self.fusion.offset > now:
                    break
                self.fusion.hear(*self.waiting)
                self.waiting = None
        planes = [a for a in self.tracks if a.cls == "aircraft" and a.pos is not None]
        self.names = dict(self.fusion.update(planes, now))
        for a in planes:
            n = self.names.get(a.id)
            if n:
                a.type_code = n.type if n.confidence > .8 else a.type_code
                self.rec.track(a)
                self.rec.identity(a.id, n, label_of(a.id, self.names, now)[0])
        self.rec.adsb_only(self.fusion.unseen(), t)

    def _check_camera(self, frame, t):
        self.last_guard = t
        if self.guard is None:
            self.guard = CameraGuard(frame)
            return
        before, self.health = self.health, self.guard.check(frame, t, [tr.box for tr in self.tracks])
        if not self.health.trusted and before.state == self.health.state and not self.bad:      # twice in a row
            i = Incident("camera", BAD_CAMERA[self.health.state], "warning", t, t, [], [], note=self.health.note, key_time=t, opened=True)
            self.bad = i
            self.rec.incident(i)
            self.keep[id(i)] = (t, frame.copy())
        elif self.health.trusted and self.bad:
            self.bad.last = t
            self._close(self.bad)
            self.bad = None

    def _pavement(self, frame, t):
        new, gone = self.fod.update(frame, self.tracks, t, [r[:4] for r in self.raw if r[4] >= .25], self.discs)
        for f in new:
            if f.expected:
                self.stats["gear_kept_quiet"] += 1
                self.rec.fact(Fact("gear", None, None, f.expected, None, f.first, t))
                continue
            size = f"about {round(f.size_m * 100)} cm wide" if f.size_m else "size unknown, camera is uncalibrated"
            who = f"appeared near {f.owner_class.capitalize()} {f.owner}" if f.owner else "nobody was seen leaving it"
            sigma = float(np.sqrt(np.linalg.eigvalsh(self.cal.covariance(f.at, 2.0)[0])[-1])) if self.cal else None
            i = Incident("fod", "Possible FOD, check this", SEVERITY["fod"], f.first, t, [f.owner] if f.owner else [], [], where=f.at, sigma=sigma, value=f.size_m, key_time=t,
                         measured=self.cal is not None, boxes=[[*map(float, f.box), "find", f.id]], note=f"{size}, {who}", opened=True)
            self.fod_open[f.id] = i
            self.keep[id(i)] = (t, self._blurred(frame))
            self.rec.incident(i, *self._evidence(i))
        for f in gone:
            i = self.fod_open.pop(f.id, None)
            if i:
                i.last, i.note = f.gone, i.note + ", later picked up or gone"
                self.rec.close_incident(i)
        due = BLIND_MAP_EVERY_S if self.last_map > 0 else 45.0
        if self.pose and t - max(self.last_map, 0) >= due and self.fod.ref is not None:
            self._map(t)

    def _map(self, t):
        self.last_map = t
        result = blind_spot_map(self.fod, self.pose)
        if result:
            self.store.insert("blind_maps", session=self.rec.session, t=self.rec.at(t), result=json.dumps(result))

    # ------------------------------------------------------------ pictures
    def _picture(self, t, frame):
        """Blur first, then keep. No unblurred frame is ever written."""
        clean = None
        for i in self.rules.live.values():
            if i.key_time == t:
                clean = self._blurred(frame) if clean is None else clean
                self.keep[id(i)] = (t, clean)
        if self.save_video:
            import cv2
            from .sim.scene import VideoWriter
            clean = self._blurred(frame) if clean is None else clean
            small = cv2.resize(clean, (1280, round(1280 * frame.shape[0] / frame.shape[1] / 2) * 2), interpolation=cv2.INTER_AREA)
            if self.video is None:
                self.folder.mkdir(parents=True, exist_ok=True)
                self.video = VideoWriter(self.folder / "view.mp4", small.shape[1], small.shape[0], round(self.fps, 3), crf=25)
            self.video.write(small)
            self.view = small

    def blur_areas(self):
        """Everything that may be a person or a plate, including a tall shape nobody recognised."""
        standing = [[*b, .1, 2] for b in self.fod.standing] if self.fod else []
        return regions(self.raw if not standing else [*self.raw, *standing], self.tracks)

    def _blurred(self, frame):
        return redact(frame, self.blur_areas())

    def _evidence(self, i):
        kept = self.keep.pop(id(i), None)
        if kept is None:
            return None, None
        t, frame = kept
        links = None
        if i.links and i.boxes:
            links = self.cal.to_image(i.links) if i.measured else np.array(i.links)
        number = i.id or f"fod-{round(t * 1000)}"
        shot, crop = self.folder / f"{number}.jpg", self.folder / f"{number}-crop.jpg"
        evidence.save(shot, evidence.draw_shot(frame, i, label(self.rec.at(t), self.timebase.kind, self.timebase.zone), links))
        if i.boxes:
            evidence.save(crop, evidence.draw_crop(frame, i.boxes, pad=2.5 if i.kind == "fod" else .45))
        return tuple(str(p.relative_to(self.media)) if p.exists() else None for p in (shot, crop))

    def _close(self, i):
        self.rec.close_incident(i, *self._evidence(i))

    def finish(self):
        t = self.now
        for i in self.rules.finish() + ([self.bad] if self.bad else []):
            self._close(i)
        for turn in self.turns.finish():
            self.rec.turn(turn)
        for f in self.facts.finish(t):
            self.rec.fact(f)
        if self.fod and self.fod.ref is not None and self.pose and self.last_map < t - 30:
            self._map(t)
        if self.video:
            self.video.close()
            with self.store.write() as db:
                db.execute("UPDATE sessions SET media=? WHERE id=?", (str((self.folder / "view.mp4").relative_to(self.media)), self.rec.session))
        if isinstance(self.detector, CachedDetector):
            self.detector.save()
        self.stats["too_far_to_measure"] = len(self.rules.capped)
        self.stats["seconds"] = round(t, 1)
        self.stats = {k: round(v, 2) if isinstance(v, float) else v for k, v in self.stats.items()}
        self.rec.finish(t, self.stats)
        return self.rec.session


def time_to_split(run, t):
    """A live camera starts a new recording after two hours, once no aircraft is on a stand and no flag is open, and after twelve hours whatever happens."""
    busy = run.turns.open or run.rules.live or run.fod_open or run.bad
    return t >= 12 * 3600 or (t >= 2 * 3600 and not busy)


def make_detector(site, clip=None):
    d = site["detector"]
    yolo = YoloDetector(d["model"], d["size"], folder=site["root"] / "models")
    return CachedDetector(yolo, clip, site["root"] / "data" / "detections") if clip else yolo


def run_camera(site, key, store, media, progress=None, hub=None, stop=None, save_video=True, seconds=None):
    """Process a configured camera to the end, or until `stop` is set for a live one. Returns the session id."""
    cam = site["cameras"][key]
    source = open_source(cam["source"] if is_stream(cam["source"]) else resolve(site, cam["source"]))
    timebase = Timebase("clock", source.began, site["zone"]) if source.live else None
    run = CameraRun(site, cam, store, media, make_detector(site, None if source.live else source.path), source.size, source.fps, timebase, save_video=save_video, provenance="live" if source.live else None)
    every = max(1, round(source.fps / site["detector"]["per_second"]))
    try:
        for index, t, frame in source.frames():
            if (stop and stop.is_set()) or (seconds and t >= seconds):
                break
            if frame is None:
                continue
            if source.live and time_to_split(run, t):
                break
            run.step(index, t, frame, index % every == 0)
            if hub is not None:
                hub.push(key, run)
            if progress and index % 100 == 0:
                progress(index, getattr(source, "count", None))
    finally:
        if source.live:
            source.stop()
        session = run.finish()
    return session
