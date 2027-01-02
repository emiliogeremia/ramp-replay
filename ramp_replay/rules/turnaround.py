"""One turnaround per stand visit, as a small state machine.

States: empty, arriving, parked, leaving. Every milestone keeps its time, its source (vision, ADS-B or
a person) and a confidence. Targets are only judged on real clock time.
"""
from __future__ import annotations

from dataclasses import dataclass, field

MILESTONES = ("arrived", "stopped", "engine_off", "first_person", "first_vehicle", "last_vehicle_clear", "engine_on", "moved_off", "stand_clear")
LABELS = dict(arrived="Entered the stand", stopped="Stopped", engine_off="Engine and beacon off", first_person="First person alongside", first_vehicle="First vehicle alongside",
              last_vehicle_clear="Last vehicle clear", engine_on="Engine or beacon on again", moved_off="Moved off", stand_clear="Stand clear")
# seconds from one milestone to the next that the operator agreed to. Edit per site.
TARGETS = [dict(name="Engine off after stopping", start="stopped", end="engine_off", target=60),
           dict(name="Someone alongside", start="stopped", end="first_person", target=300),
           dict(name="Whole turnaround", start="stopped", end="moved_off", target=2700)]
IDLE_S, REACH_M, LOST_S = 180.0, 5.0, 25.0
AWAY_S = 60.0                 # after leaving a stand, the same aircraft cannot arrive there again sooner


@dataclass
class Turn:
    stand: str
    track: int
    began: float
    state: str = "arriving"
    partial: bool = False         # the aircraft was already there when recording began
    milestones: dict = field(default_factory=dict)      # name -> (time, source, confidence)
    idle: list = field(default_factory=list)            # [start, end]
    busy_at: float | None = None
    vehicles: set = field(default_factory=set)
    vehicle_seen: float | None = None
    last: float = 0.0
    ended: float | None = None
    id: int | None = None

    def mark(self, name, t, source="vision", confidence=.9, replace=False):
        if replace or name not in self.milestones:
            self.milestones[name] = (t, source, round(float(confidence), 2))
            return True
        return False


def judge(turn_milestones, now, targets, kind="clock"):
    """Each target with its state: met, late, running, at_risk or unknown, and the reason in plain words."""
    out = []
    for g in targets:
        a, b = turn_milestones.get(g["start"]), turn_milestones.get(g["end"])
        row = dict(name=g["name"], start=g["start"], end=g["end"], target=g["target"], state="unknown", used=None, reason="")
        if kind != "clock":
            row["reason"] = "not judged, because the times are seconds of video"
        elif a is None:
            row["reason"] = f"{LABELS[g['start']].lower()} was not seen"
        else:
            used = (b[0] if b else now) - a[0]
            over = used - g["target"]
            row["used"] = round(used, 1)
            if b:
                row["state"] = "late" if over > 0 else "met"
                row["reason"] = f"{round(over)} s over" if over > 0 else f"{round(-over)} s to spare"
            else:
                row["state"] = "late" if over > 0 else "at_risk" if used > .8 * g["target"] else "running"
                row["reason"] = f"{LABELS[g['end']].lower()} not seen yet, {round(abs(over))} s {'over' if over > 0 else 'left'}"
        out.append(row)
    return out


class TurnaroundWatch:
    def __init__(self, space, zones, idle_s=IDLE_S, reach=REACH_M):
        self.space, self.stands = space, [z for z in zones if z["kind"] == "stand"]
        self.idle_s, self.reach = idle_s, reach if space.measured else 2.0
        self.open, self.left, self.first_t = {}, {}, None

    def update(self, tracks, t, engines, adsb=None):
        """Returns (turns that changed, turns that ended). adsb: {track id: confidence} for aircraft being heard."""
        self.first_t = t if self.first_t is None else self.first_t
        changed, ended = [], []
        planes = [a for a in tracks if a.cls == "aircraft" and self.space.has(a)]
        for z in self.stands:
            name = z["name"]
            here = [a for a in planes if self.space.in_zone(a, z["polygon"])]
            turn = self.open.get(name)
            if turn is None and here and name in self.left:       # one that is rolling out over the line has not arrived again
                here = [a for a in here if a.id != self.left[name][0] or t - self.left[name][1] > AWAY_S]
            if turn is None:
                if here and (not here[0].moving or here[0].hits > 4):
                    a = here[0]
                    turn = self.open[name] = Turn(name, a.id, t, last=t, busy_at=t)
                    turn.partial = t - self.first_t < 6 and not a.moving
                    if not turn.partial:
                        turn.mark("arrived", t, confidence=a.conf)
                    changed.append(turn)
                continue
            a = next((x for x in here if x.id == turn.track), here[0] if here else None)
            if a is None:
                # A wing or a truck can hide the aircraft for a while. Only a departure ends the turn at once.
                if turn.state == "leaving" or t - turn.last > LOST_S:
                    turn.ended = turn.last
                    if turn.state == "leaving":
                        turn.mark("stand_clear", turn.last)
                    self._end_idle(turn, turn.last)
                    self.left[name] = (turn.track, t)
                    ended.append(self.open.pop(name))
                continue
            turn.track, turn.last = a.id, t
            if self._step(turn, a, tracks, t, engines, adsb or {}):
                changed.append(turn)
        return changed, ended

    def _step(self, turn, a, tracks, t, engines, adsb):
        before = (len(turn.milestones), turn.state, len(turn.idle))
        running, heard = a.id in engines, a.id in adsb
        source = "vision+ADS-B" if heard else "vision"
        if turn.state == "arriving" and not a.moving:
            turn.state = "parked"
            if not turn.partial:
                turn.mark("stopped", t, source, a.conf)
        elif turn.state == "parked" and a.moving:
            turn.state = "leaving"
            turn.mark("moved_off", t, source, a.conf)
            self._end_idle(turn, t)
        elif turn.state == "leaving" and not a.moving and t - turn.milestones["moved_off"][0] > 6:
            turn.state = "parked"           # a small reposition is not a departure
            del turn.milestones["moved_off"]
        if turn.state == "parked":
            if not running and not turn.partial:
                turn.mark("engine_off", t, "vision", .7)
            if running and ("engine_off" in turn.milestones or turn.partial):
                turn.mark("engine_on", t, f"vision, {engines[a.id]}", .75)
            self._service(turn, a, tracks, t)
        return (len(turn.milestones), turn.state, len(turn.idle)) != before

    def _service(self, turn, a, tracks, t):
        busy, vehicle = False, False
        for o in tracks:
            if o.cls == "aircraft" or not self.space.has(o) or self.space.gap(o, a).value > self.reach:
                continue
            if o.cls != "person" and o.moving and o.hits < 8:
                continue
            busy = True
            if o.cls == "person":
                turn.mark("first_person", t, "vision", o.conf)
            else:
                if not o.moving:
                    turn.vehicles.add(o.id)
                    turn.mark("first_vehicle", t, "vision", o.conf)
                vehicle = vehicle or o.id in turn.vehicles
        if vehicle:
            turn.vehicle_seen = t
            turn.milestones.pop("last_vehicle_clear", None)
        elif turn.vehicle_seen and t - turn.vehicle_seen > 8:
            turn.mark("last_vehicle_clear", turn.vehicle_seen, "vision", .8)
        if busy:
            self._end_idle(turn, t)
            turn.busy_at = t
        elif turn.busy_at is not None and t - turn.busy_at > self.idle_s and not (turn.idle and turn.idle[-1][1] is None):
            turn.idle.append([turn.busy_at, None])

    @staticmethod
    def _end_idle(turn, t):
        if turn.idle and turn.idle[-1][1] is None:
            turn.idle[-1][1] = t

    def finish(self):
        out, self.open = list(self.open.values()), {}
        return out
