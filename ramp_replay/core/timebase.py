"""Real clock time and video time are different things and never mix.

A camera on the clock stores epoch seconds. A clip with an unknown speed-up stores seconds of
video. Anything that adds up durations must ask `require_clock` first.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from zoneinfo import ZoneInfo


class TimebaseError(ValueError):
    pass


@dataclass(frozen=True)
class Timebase:
    kind: str = "video"          # "clock" or "video"
    start: float = 0.0           # epoch seconds of the first frame, clock only
    zone: str = "UTC"

    def __post_init__(self):
        if self.kind not in ("clock", "video"):
            raise TimebaseError(f"timebase must be clock or video, not {self.kind!r}")
        if self.kind == "clock" and self.start <= 0:
            raise TimebaseError("a clock timebase needs the real start time of the recording")

    @classmethod
    def from_config(cls, cfg, zone="UTC"):
        kind = cfg.get("kind", "video")
        start = cfg.get("start", 0)
        if isinstance(start, datetime):
            start = start.isoformat()
        if isinstance(start, str):
            when = datetime.fromisoformat(start)
            start = (when if when.tzinfo else when.replace(tzinfo=ZoneInfo(zone))).timestamp()
        return cls(kind, float(start) if kind == "clock" else 0.0, zone)

    def at(self, seconds):
        return self.start + seconds


def require_clock(kind):
    if kind != "clock":
        raise TimebaseError("these times are seconds of video, not real time, so they cannot be used here")


def label(t, kind, zone="UTC", date=False):
    """Text for a time. Video time always says so."""
    if kind == "clock":
        when = datetime.fromtimestamp(t, timezone.utc).astimezone(ZoneInfo(zone))
        return when.strftime("%b %-d %H:%M:%S" if date else "%H:%M:%S")
    return f"{t:.1f} s of video"


def span(seconds, kind):
    if kind != "clock":
        return f"{seconds:.1f} video-seconds"
    seconds = round(seconds)
    if seconds < 90:
        return f"{seconds} s"
    return f"{seconds // 60} min {seconds % 60:02d} s" if seconds < 3600 else f"{seconds // 3600} h {seconds % 3600 // 60:02d} min"
