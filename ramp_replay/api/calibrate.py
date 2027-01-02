"""The calibration page: click taped points on a still, see the error at once, save when it is good."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from ..calibration import Calibration, CalibrationError, fit
from ..calibration.pose import CameraPose
from ..core.config import resolve
from ..ingest.sources import is_stream, open_source


class CalibrationDesk:
    def __init__(self, site, store, media):
        self.site, self.store, self.media, self.stills = site, store, Path(media), {}

    def _file(self, cam):
        return resolve(self.site, cam["calibration"] or f"config/calibration/{cam['key']}.json")

    def still(self, cam):
        """One unblurred frame, because blurring could hide a taped point. Admins only, and never written to disk."""
        kept = self.stills.get(cam["key"])
        if kept is None or time.monotonic() - kept[0] > 600:
            source = open_source(cam["source"] if is_stream(cam["source"]) else resolve(self.site, cam["source"]))
            try:
                frame = next((f for _, _, f in source.frames()), None)
            finally:
                if source.live:
                    source.stop()
            if frame is None:
                raise CalibrationError("the camera gave no picture")
            kept = self.stills[cam["key"]] = (time.monotonic(), cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes(), (frame.shape[1], frame.shape[0]))
        return kept[1]

    def _size(self, cam):
        if cam["key"] not in self.stills and cam["calibration"] and self._file(cam).exists():
            return Calibration.load(self._file(cam)).size
        self.still(cam)
        return self.stills[cam["key"]][2]

    def current(self, cam):
        f = self._file(cam)
        if not cam["calibration"] or not f.exists():
            return dict(calibrated=False)
        return self._report(Calibration.load(f))

    def attempt(self, cam, points):
        """Fit without saving. Returns (calibration, report)."""
        try:
            image = [[float(v) for v in p["image"]] for p in points]
            ground = [[float(v) for v in p["ground"]] for p in points]
        except (KeyError, TypeError, ValueError):
            raise CalibrationError("every point needs a place in the picture and x and y in metres") from None
        if any(len(p) != 2 for p in image + ground) or not np.isfinite(image + ground).all():
            raise CalibrationError("every point needs a place in the picture and x and y in metres")
        cal = fit(image, ground, self._size(cam))
        return cal, self._report(cal)

    def _report(self, cal):
        pose = CameraPose(cal)
        residual = np.linalg.norm(cal.to_ground(cal.image) - cal.ground, axis=1)
        errors, ahead = [], pose.r[2, :2] / np.hypot(*pose.r[2, :2])
        for r in (10, 20, 30, 40, 60, 80):
            at = pose.position[:2] + r * ahead
            errors.append(dict(range=r, sigma=round(float(np.sqrt(np.linalg.eigvalsh(cal.covariance(at)[0])[-1])), 2)))
        lines = []                            # a 5 m grid to lay over the still, which shows a wrong point better than any number
        lo, hi = np.floor(cal.ground.min(0) / 5) * 5 - 5, np.ceil(cal.ground.max(0) / 5) * 5 + 5
        for k in (0, 1):
            for v in np.arange(lo[k], hi[k] + .1, 5):
                line = np.linspace(lo[1 - k], hi[1 - k], 24)
                p = np.column_stack([np.full(24, v), line] if k == 0 else [line, np.full(24, v)])
                px = cal.to_image(p)
                seen = ((cal.to_ground(px) - p) ** 2).sum(1) < 1
                lines.append(px[seen].round(1).tolist())
        q = cal.quality()
        loo = q["leave_one_out_rms_m"]
        verdict = "needs a fifth point before it can be checked" if loo is None else "good" if loo < .25 else "usable, but check the worst point" if loo < .8 else "not good enough, check the points"
        return dict(calibrated=True, quality=q, verdict=verdict, height=round(float(pose.position[2]), 2), position=[round(float(v), 2) for v in pose.position[:2]], errors=errors, grid=lines, note=cal.note, size=list(cal.size),
                    points=[dict(image=i, ground=g, off=round(float(r), 3), left_out=round(float(cal.loo_m[n]), 3) if cal.loo_m else None) for n, (i, g, r) in enumerate(zip(cal.image.tolist(), cal.ground.tolist(), residual))])

    def save(self, cam, points, note, who):
        if cam["perspective"]:
            raise CalibrationError("this camera's zones are drawn in pixels. Take the perspective line out of the site file and give the zones in metres first")
        cal, report = self.attempt(cam, points)
        cal.note = note
        f = self._file(cam)
        if f.exists():
            f.replace(f.with_suffix(f".{int(time.time())}.old.json"))
        cal.save(f)
        cam["calibration"] = str(f.relative_to(self.site["root"]) if f.is_relative_to(self.site["root"]) else f)
        self.store.audit(who, "calibration.save", cam["key"], f"{len(points)} points, leave-one-out {report['quality']['leave_one_out_rms_m']}")
        return report
