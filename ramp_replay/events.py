"""Turns tracks into events: proximity, wrong zone and turnaround timing."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .detect import AIRCRAFT, CLASS_NAMES, PERSON, VEHICLE
from .geometry import ground_gap, in_zone
from .track import iou

CLS = {v.lower(): k for k, v in CLASS_NAMES.items()}


@dataclass
class Incident:
    kind: str                     # proximity, zone or fod
    title: str                    # plain words, used on the banner and in the log
    start: int                    # first and last frame
    end: int
    tracks: list                  # tracks involved
    zone: str = ""
    closest: float | None = None  # person-heights
    key_frame: int = 0            # frame used for the screenshot
    note: str = ""
    region: tuple | None = None   # fixed box, for possible FOD
    number: int = 0
    extra: dict = field(default_factory=dict)

    def length_s(self, fps):
        return (self.end - self.start + 1) / fps


def debounce(active, hold, release):
    """Turn a noisy yes/no signal into clean [start, end] spans.

    A span opens after `hold` frames of yes and closes after `release` frames of no, so
    one real event is logged once.
    """
    spans, start, run, quiet = [], None, 0, 0
    for i, on in enumerate(active):
        if start is None:
            run = run + 1 if on else 0
            if run >= hold:
                start, quiet = i - run + 1, 0
        elif on:
            quiet = 0
        else:
            quiet += 1
            if quiet >= release:
                spans.append((start, i - quiet))
                start, run = None, 0
    if start is not None:
        spans.append((start, len(active) - 1 - quiet))
    return spans


def _frames(seconds, fps):
    return max(1, round(seconds * fps))


# ---------------------------------------------------------------- turnaround

@dataclass
class Turnaround:
    aircraft: object
    zone: str
    first: int                    # first and last frame at the stand
    last: int
    arrived: int | None           # None when it was already there as the video began
    stopped: int
    moved_off: int | None         # None when it is still there as the video ends
    departed: int | None
    first_vehicle: tuple | None = None
    first_person: tuple | None = None
    idle: list = field(default_factory=list)

    def stand_frames(self):
        return self.last - self.first


def _still_spans(track, threshold, need):
    return debounce(track.speed <= threshold, need, need)


def find_turnarounds(tracks, people, zones, cfg, geo, perspective, fps, moving_speed, total):
    out = []
    stands = [z for z in zones if z["kind"] == "stand"]
    for a in (t for t in tracks if t.cls == AIRCRAFT):
        for z in stands:
            inside = np.array([in_zone(b, z["polygon"]) for b in a.boxes])
            spans = [s for s in debounce(inside, _frames(cfg["enter_s"], fps), _frames(cfg["leave_s"], fps))]
            for s, e in spans:
                still = [
                    (max(s, p), min(e, q)) for p, q in _still_spans(a, moving_speed, _frames(cfg["stopped_s"], fps))
                    if min(e, q) > max(s, p)
                ]
                if not still:
                    continue      # passed through without parking
                first, last = s + a.start, e + a.start
                stop, off = still[0][0] + a.start, still[-1][1] + a.start
                t = Turnaround(
                    a, z["name"], first, last,
                    arrived=None if first <= 1 else first, stopped=stop,
                    moved_off=None if off >= total - 2 else off,
                    departed=None if last >= total - 2 else last,
                )
                _service(t, tracks, people, cfg, geo, perspective, fps, moving_speed)
                out.append(t)
    return out


def _service(t, tracks, people, cfg, geo, perspective, fps, moving_speed):
    """First vehicle and person to reach the parked aircraft, and stretches with no movement near it."""
    a, end = t.aircraft, t.moved_off or t.last
    busy = np.zeros(end - t.stopped + 1, bool)
    for o in tracks:
        if o.cls == AIRCRAFT:
            continue
        reached = None
        for f in range(max(o.start, t.stopped), min(o.end, end) + 1):
            gap, _, _ = ground_gap(o.box(f), o.cls, a.box(f), AIRCRAFT, geo, perspective)
            if gap > cfg["service_radius"]:
                continue
            reached = f if reached is None else reached
            if o.moving(f, moving_speed):
                busy[f - t.stopped] = True
        if reached is None:
            continue
        if o.cls == VEHICLE and (t.first_vehicle is None or reached < t.first_vehicle[0]):
            t.first_vehicle = (reached, o)

    # People walk too far between time-lapse frames to hold a track, so presence near the
    # aircraft comes from single-frame detections instead. It needs several frames to count.
    near = np.zeros(len(busy), bool)
    for f in range(t.stopped, end + 1):
        for box in people[f]:
            if ground_gap(box, PERSON, a.box(f), AIRCRAFT, geo, perspective)[0] > cfg["service_radius"]:
                continue
            near[f - t.stopped] = True
            still = any(o.cls == PERSON and o.has(f) and iou(o.box(f), box) > 0.4 and not o.moving(f, moving_speed) for o in tracks)
            if not still:
                busy[f - t.stopped] = True
    window = cfg["person_window"]
    for k in np.flatnonzero(near):
        if near[k:k + window[1]].sum() >= window[0]:
            t.first_person = (int(k) + t.stopped, None)
            break
    for s, e in debounce(~busy, _frames(cfg["idle_s"], fps), 2):
        t.idle.append((s + t.stopped, e + t.stopped))


# ---------------------------------------------------------------- proximity

def find_tows(tracks, turnarounds, cfg, geo, perspective, fps):
    """Vehicles hooked up to an aircraft: beside it before it moves off and still there after."""
    tows = []
    before, after = _frames(cfg["tow_before_s"], fps), _frames(cfg["tow_after_s"], fps)
    for t in turnarounds:
        if t.moved_off is None:
            continue
        for v in tracks:
            f0, f1 = t.moved_off - before, t.moved_off + after
            if v.cls != VEHICLE or not (v.has(f0) and v.has(f1) and t.aircraft.has(f1)):
                continue
            gaps = [ground_gap(v.box(f), VEHICLE, t.aircraft.box(f), AIRCRAFT, geo, perspective)[0] for f in (f0, t.moved_off, f1)]
            if max(gaps) <= cfg["tow_gap"]:
                tows.append((v, t.aircraft, f0))
    return tows


def is_towing(v, tows, f, aircraft=None):
    return any(v is t and f >= start and (aircraft is None or aircraft is a) for t, a, start in tows)


def find_proximity(tracks, tows, cfg, geo, perspective, fps, moving_speed):
    out = []
    for rule in cfg["rules"]:
        first, second = CLS[rule["pair"][0]], CLS[rule["pair"][1]]
        for i, a in enumerate(tracks):
            for j, b in enumerate(tracks):
                if a.cls != first or b.cls != second or a is b or (first == second and j <= i):
                    continue
                lo, hi = max(a.start, b.start), min(a.end, b.end)
                if hi <= lo:
                    continue
                active, gaps, open_now = [], [], False
                for f in range(lo, hi + 1):
                    gap, _, _ = ground_gap(a.box(f), a.cls, b.box(f), b.cls, geo, perspective)
                    gaps.append(gap)
                    limit = rule["max_gap"] * (cfg["release_factor"] if open_now else 1)
                    ma, mb = a.moving(f, moving_speed), b.moving(f, moving_speed)
                    motion = {"any": True, "either_moving": ma or mb, "second_moving": mb}[rule["when"]]
                    # Far from the camera a few pixels decide everything, so do not judge there.
                    size = float(perspective.height(min(a.box(f)[3], b.box(f)[3])))
                    on = gap <= limit and motion and size >= cfg["min_person_height_px"]
                    if on and b.cls == AIRCRAFT and is_towing(a, tows, f, b):
                        on = False
                    active.append(on)
                    open_now = on
                for s, e in debounce(active, _frames(cfg["hold_s"], fps), _frames(cfg["release_s"], fps)):
                    span = gaps[s:e + 1]
                    # Put the vehicle that moved first in the sentence.
                    x, y = (b, a) if first == second and b.speed[lo + s - b.start:lo + e + 1 - b.start].mean() > a.speed[lo + s - a.start:lo + e + 1 - a.start].mean() else (a, b)
                    out.append(Incident(
                        "proximity", f"{x.name} too close to {y.name}", lo + s, lo + e, [x, y],
                        closest=min(span), key_frame=lo + s + int(np.argmin(span)),
                    ))
    return _merge_pairs(out, _frames(cfg["repeat_s"], fps))


def _merge_pairs(incidents, window):
    """The same two objects meeting again within the window is the same event."""
    incidents.sort(key=lambda i: i.start)
    out = []
    for i in incidents:
        same = [o for o in out if set(map(id, o.tracks)) == set(map(id, i.tracks)) and i.start - o.end <= window]
        if same:
            o = same[-1]
            o.end = max(o.end, i.end)
            if i.closest < o.closest:
                o.closest, o.key_frame = i.closest, i.key_frame
        else:
            out.append(i)
    return out


# ---------------------------------------------------------------- zones

def find_zone_alerts(tracks, tows, zones, turnarounds, cfg, fps, moving_speed, total):
    out = []
    parked = np.zeros(total, bool)
    shifting = np.zeros(total, bool)
    for t in turnarounds:
        parked[t.first:t.last + 1] = True
        if t.arrived is not None:
            shifting[t.first:t.stopped] = True
        if t.moved_off is not None:
            shifting[t.moved_off:t.last + 1] = True
    gone = np.zeros(total, bool)
    for t in turnarounds:
        if t.departed is not None:
            gone[t.departed:] = True
    gone &= ~parked
    when = {"always": np.ones(total, bool), "stand_empty": ~parked, "aircraft_moving_on_stand": shifting, "after_departure": gone}

    for z in zones:
        for rule in z.get("rules", []):
            cls = CLS[rule["who"]]
            present = {}
            for t in tracks:
                if t.cls != cls:
                    continue
                last_inside = None
                for f in range(t.start, t.end + 1):
                    hit = in_zone(t.box(f), z["polygon"])
                    if rule.get("leaving"):   # flag it for a moment after it drives out of the zone
                        last_inside = f if hit else last_inside
                        hit = not hit and last_inside is not None and f - last_inside <= _frames(cfg["leaving_s"], fps)
                    if not hit or not when[rule["when"]][f]:
                        continue
                    if rule.get("still") and t.moving(f, moving_speed):
                        continue
                    if is_towing(t, tows, f):
                        continue
                    present.setdefault(f, []).append(t)
            active = [f in present for f in range(total)]
            hold = _frames(rule.get("hold_s", cfg["hold_s"]), fps)
            for s, e in debounce(active, hold, _frames(cfg["release_s"], fps)):
                counts = {}
                for f in range(s, e + 1):
                    for t in present.get(f, []):
                        counts[id(t)] = (counts.get(id(t), (0, t))[0] + 1, t)
                who = [t for n, t in sorted(counts.values(), key=lambda c: -c[0]) if n >= min(hold, 3)]
                if not who:
                    continue
                key = max(range(s, e + 1), key=lambda f: (len(present.get(f, [])), -abs(f - (s + e) / 2)))
                peak = len(present[key])
                # Vehicle IDs hold, so passes one after another can be counted. People lose
                # their ID too often for that, so only count those visible at once.
                number = len(who) if cls == VEHICLE else peak
                subject = who[0].name if len(who) == 1 else _count(number, cls)
                out.append(Incident(
                    "zone", rule["message"].format(who=subject, zone=z["name"].lower()), s, e, who,
                    zone=z["name"], key_frame=key, extra={"present": present, "peak": peak},
                ))
    return out


def _count(n, cls):
    words = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six"}
    noun = {PERSON: ("person", "people"), VEHICLE: ("vehicle", "vehicles"), AIRCRAFT: ("aircraft", "aircraft")}[cls]
    return f"{words.get(n, n)} {noun[n != 1]}"
