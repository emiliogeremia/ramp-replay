"""Frames from a file, a folder of pictures, or a live camera."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2


class SourceError(RuntimeError):
    pass


PICTURES = (".jpg", ".jpeg", ".png")


class FileSource:
    """A video file, or a folder of pictures taken `fps` times a second."""
    live = False

    def __init__(self, path, fps=None, start=0.0, end=None):
        self.path = Path(path)
        if not self.path.exists():
            raise SourceError(f"no video at {self.path}")
        self.files = sorted(p for p in self.path.iterdir() if p.suffix.lower() in PICTURES) if self.path.is_dir() else None
        if self.files is not None:
            if not self.files or not fps:
                raise SourceError(f"{self.path} has no pictures, or no fps was given")
            shape, self.fps, self.count = cv2.imread(str(self.files[0])).shape, float(fps), len(self.files)
            self.size = (shape[1], shape[0])
        else:
            cap = cv2.VideoCapture(str(self.path))
            if not cap.isOpened():
                raise SourceError(f"cannot read {self.path} as video")
            self.fps, self.count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            cap.release()
        self.start, self.end = start, end if end is not None else self.count / self.fps

    def frames(self):
        """Yields (index, seconds from the start of the file, picture)."""
        first, last = round(self.start * self.fps), min(round(self.end * self.fps), self.count)
        if self.files is not None:
            for i in range(first, last):
                yield i, i / self.fps, cv2.imread(str(self.files[i]))
            return
        cap = cv2.VideoCapture(str(self.path))
        if first:
            cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        for i in range(first, last):
            ok, frame = cap.read()
            if not ok:
                break
            yield i, i / self.fps, frame
        cap.release()


class LiveSource:
    """A camera stream. Always hands over the newest frame, drops the ones it is too slow for, and reconnects."""
    live = True

    def __init__(self, address, fps=10.0, patience=60.0):
        self.address, self.fps, self.patience = int(address) if str(address).isdigit() else address, fps, patience
        self.latest, self.number, self.stopped, self.error = None, 0, threading.Event(), None
        self.ready = threading.Condition()
        self.began, self.dropped = time.time(), 0
        cap = self._open()
        ok, frame = cap.read()
        if not ok:
            raise SourceError("the camera did not send a picture. Check the address and sign-in")     # the address may hold a password, so leave it out
        self.size = (frame.shape[1], frame.shape[0])
        self.latest = (time.time(), frame)
        self.thread = threading.Thread(target=self._read, args=(cap,), daemon=True)
        self.thread.start()

    def _open(self):
        if isinstance(self.address, int):
            return cv2.VideoCapture(self.address)
        return cv2.VideoCapture(self.address, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10000])

    def _read(self, cap):
        lost = None
        while not self.stopped.is_set():
            ok, frame = cap.read()
            if ok:
                lost = None
                with self.ready:
                    self.latest, self.number = (time.time(), frame), self.number + 1
                    self.ready.notify()
                continue
            lost = lost or time.time()
            if time.time() - lost > self.patience:
                self.error = f"no picture for {self.patience:.0f} s"
                self.stopped.set()
                with self.ready:
                    self.ready.notify()
                break
            cap.release()
            time.sleep(1)
            cap = self._open()
        cap.release()

    def frames(self):
        """Hands over None when no picture has come for two seconds, so the caller can still be stopped during an outage."""
        seen, i, due = -1, 0, 0.0
        while not self.stopped.is_set():
            with self.ready:
                self.ready.wait_for(lambda: self.number != seen or self.stopped.is_set(), timeout=2)
                if self.stopped.is_set():
                    break
                quiet = self.number == seen
                self.dropped += max(0, self.number - seen - 1) if seen >= 0 else 0
                seen, (at, frame) = self.number, self.latest
            if quiet:
                yield i, at - self.began, None
                continue
            if at < due:
                continue
            due = at + .8 / self.fps
            yield i, at - self.began, frame
            i += 1
        if self.error:
            raise SourceError(self.error)

    def stop(self):
        self.stopped.set()


def is_stream(name):
    return str(name).isdigit() or "://" in str(name)


def open_source(name, root=".", fps=10.0):
    text = str(name)
    if is_stream(text):
        return LiveSource(text, fps)
    p = Path(text)
    return FileSource(p if p.is_absolute() else Path(root) / p, fps=fps if (Path(root) / p).is_dir() else None)
