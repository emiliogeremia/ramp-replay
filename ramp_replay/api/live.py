"""What is happening right now: the newest blurred picture and the state of every running camera."""
from __future__ import annotations

import threading
import time

import cv2

from ..adsb.fusion import label_of
from ..core.timebase import label


class Hub:
    """One slot per camera. The pipeline writes, any number of browsers read."""

    def __init__(self, picture_every_s=.2):
        self.lock, self.slots, self.every = threading.Lock(), {}, picture_every_s

    def push(self, key, run):
        slot = self.slots.get(key)
        if slot and time.monotonic() - slot["wall"] < self.every:
            return
        jpeg = cv2.imencode(".jpg", run.view, [cv2.IMWRITE_JPEG_QUALITY, 78])[1].tobytes() if run.view is not None else None
        now = run.timebase.at(run.now)
        running = run.running
        tracks = [dict(number=tr.id, cls=tr.cls, box=[round(float(v) / s, 5) for v, s in zip(tr.box, run.size * 2)], x=_r(tr.pos, 0), y=_r(tr.pos, 1), sigma=None if tr.pos is None else round(float(tr.sigma), 2), heading=round(float(tr.heading), 2),
                       speed=round(tr.speed, 2) if tr.pos is not None else None, moving=bool(tr.moving), engine=running.get(tr.id), dims=[round(float(d), 1) for d in tr.dims[:2]] if tr.dims else None,
                       label=label_of(tr.id, run.names, now)[0] if tr.cls == "aircraft" and run.fusion else None, confidence=run.names[tr.id].confidence if tr.id in run.names else None) for tr in run.tracks]
        flags = [dict(id=i.id, kind=i.kind, title=i.title, severity=i.severity, tracks=i.tracks) for i in [*run.rules.live.values(), *run.fod_open.values(), *([run.bad] if run.bad else [])] if i.id]
        state = dict(camera=key, session=run.rec.session, t=run.now, at=label(now, run.timebase.kind, run.timebase.zone), timebase=run.timebase.kind, tracks=tracks, flags=flags, camera_state=run.health.state, camera_note=run.health.note,
                     adsb_only=[dict(label=h.report.flight or h.hex, duplicate=h.duplicate) for h in run.fusion.unseen()] if run.fusion else [], too_far=len(run.rules.capped), calibrated=run.cal is not None)
        with self.lock:
            self.slots[key] = dict(wall=time.monotonic(), jpeg=jpeg, state=state, version=(slot["version"] + 1 if slot else 1))

    def drop(self, key):
        with self.lock:
            self.slots.pop(key, None)

    def get(self, key):
        with self.lock:
            return self.slots.get(key)


def _r(pos, k):
    return None if pos is None else round(float(pos[k]), 2)


class Runner:
    """Runs cameras on background threads. A file is played once. A stream is kept going until it is stopped, also after it drops out."""

    def __init__(self, site, store, media, hub, after=None, again_s=15.0):
        self.again_s = again_s
        self.site, self.store, self.media, self.hub, self.after = site, store, media, hub, after
        self.jobs, self.errors, self.lock = {}, {}, threading.Lock()

    def start(self, key):
        from ..ingest.sources import is_stream
        from ..pipeline import run_camera

        if key not in self.site["cameras"]:
            raise KeyError(key)
        with self.lock:
            if key in self.jobs:
                return False
            stop = threading.Event()
            self.errors.pop(key, None)

            live = is_stream(self.site["cameras"][key]["source"])

            def work():
                try:
                    while True:
                        try:
                            session = run_camera(self.site, key, self.store, self.media, hub=self.hub, stop=stop)
                            self.errors.pop(key, None)
                            if self.after:
                                self.after(session)
                        except Exception as e:            # shown on the dashboard, and the other cameras keep running
                            self.errors[key] = f"{type(e).__name__}: {e}"
                            if live:
                                self.errors[key] += f". Trying again every {self.again_s:.0f} s"
                        self.hub.drop(key)
                        if not live or stop.wait(self.again_s if key in self.errors else 0):
                            break
                finally:
                    with self.lock:
                        self.jobs.pop(key, None)

            thread = threading.Thread(target=work, name=f"camera-{key}", daemon=True)
            self.jobs[key] = (thread, stop)
            thread.start()
        return True

    def stop(self, key, wait=20):
        job = self.jobs.get(key)
        if not job:
            return False
        job[1].set()
        job[0].join(wait)
        return True

    def stop_all(self):
        for key in list(self.jobs):
            self.jobs[key][1].set()
        for thread, _ in list(self.jobs.values()):
            thread.join(20)

    def running(self, key):
        return key in self.jobs
