"""Writes one camera session into the store as it happens."""
from __future__ import annotations

import json
import time

import numpy as np


class Recorder:
    """Keeps track numbers mapped to rows and batches the many small writes."""

    def __init__(self, store, camera, title, timebase, provenance, detector, calibrated, config, calibration=None, media=None, every_s=1.0):
        self.store, self.timebase, self.every = store, timebase, every_s
        self.session = store.insert("sessions", camera=camera, title=title, started=timebase.at(0), created=time.time(), timebase=timebase.kind, zone=timebase.zone, provenance=provenance,
                                    detector=detector, calibrated=int(calibrated), calibration=json.dumps(calibration) if calibration else None, config=json.dumps(config), media=media)
        self.rows, self.saved, self.points, self.facts, self.seen = {}, {}, [], [], {}
        self.beat = 0.0

    def at(self, t):
        return self.timebase.at(t)

    def track(self, tr):
        """Row id of a track, created the first time it is needed."""
        if tr.id not in self.rows:
            self.rows[tr.id] = self.store.insert("tracks", session=self.session, number=tr.id, cls=tr.cls, first=self.at(tr.first), last=self.at(tr.seen))
        return self.rows[tr.id]

    def step(self, tracks, t, engines):
        for tr in tracks:
            self.seen[tr.id] = (tr.cls, tr.seen)
            if t - self.saved.get(tr.id, -1e9) < self.every - 1e-6 or tr.seen < t - (.5 if tr.moving else 1.5):      # a guess about something that moves is not a record of it
                continue
            self.saved[tr.id] = t
            ground = tr.pos is not None
            dims = tr.dims if ground and tr.dims else (None, None)
            num = lambda v, n=2: None if v is None or not np.isfinite(v) else round(float(v), n)
            self.points.append((self.track(tr), round(self.at(t), 3), num(tr.pos[0]) if ground else None, num(tr.pos[1]) if ground else None, num(tr.sigma), num(tr.vel[0]) if ground else None,
                                num(tr.vel[1]) if ground else None, num(tr.heading) if ground else None, int(tr.moving), int(tr.id in engines), *(num(v, 1) for v in tr.box), num(dims[0]), num(dims[1])))
        if len(self.points) > 400 or t - self.beat >= 30:
            self.beat = t
            self.flush()
            with self.store.write() as db:                 # so a power cut loses half a minute and not the shift
                db.execute("UPDATE sessions SET stats=? WHERE id=?", (json.dumps(dict(seconds=round(t, 1))), self.session))

    def fact(self, f):
        self.facts.append((self.session, f.kind, self.rows.get(f.subject), f.cls, f.zone, self.rows.get(f.other), self.at(f.start), self.at(f.end), round(f.confidence, 2), f.source, f.value))

    def identity(self, number, who, note):
        if number in self.rows:
            with self.store.write() as db:
                db.execute("UPDATE tracks SET label=?, hex=?, type=?, identity_confidence=?, identity_note=? WHERE id=?", (who.label(), who.hex, who.type, who.confidence, note, self.rows[number]))

    def incident(self, i, shot=None, crop=None):
        x, y = i.where if i.where else (None, None)
        i.id = self.store.insert("incidents", session=self.session, kind=i.kind, title=i.title, severity=i.severity, start=self.at(i.start), end=None, key_time=self.at(i.key_time), zone=i.zone, x=x, y=y,
                                 measured=int(i.measured), distance=i.closest if i.measured else None, sigma=i.sigma, threshold=i.limit, value=i.value, chance=i.chance, tracks=json.dumps(i.tracks),
                                 boxes=json.dumps(i.boxes), note=i.note, shot=shot, crop=crop)
        return i.id

    def close_incident(self, i, shot=None, crop=None):
        x, y = i.where if i.where else (None, None)
        with self.store.write() as db:
            db.execute("UPDATE incidents SET end=?, key_time=?, x=?, y=?, distance=?, sigma=?, value=?, chance=?, tracks=?, boxes=?, note=?, shot=COALESCE(?,shot), crop=COALESCE(?,crop) WHERE id=?",
                       (self.at(i.last), self.at(i.key_time), x, y, i.closest if i.measured else None, i.sigma, i.value, i.chance, json.dumps(i.tracks), json.dumps(i.boxes), i.note, shot, crop, i.id))

    def turn(self, turn):
        """Insert or update a turnaround with its milestones. A person's entry is never overwritten."""
        values = (turn.stand, self.rows.get(turn.track), self.at(turn.began), None if turn.ended is None else self.at(turn.ended), turn.state, int(turn.partial),
                  json.dumps([[self.at(a), None if b is None else self.at(b)] for a, b in turn.idle]))
        with self.store.write() as db:
            if turn.id is None:
                turn.id = db.execute("INSERT INTO turns (session, stand, track, began, ended, state, partial, idle) VALUES (?,?,?,?,?,?,?,?)", (self.session, *values)).lastrowid
            else:
                db.execute("UPDATE turns SET stand=?, track=?, began=?, ended=?, state=?, partial=?, idle=? WHERE id=?", (*values, turn.id))
            names = list(turn.milestones)
            db.execute(f"DELETE FROM milestones WHERE turn=? AND source!='manual' AND name NOT IN ({','.join('?' * len(names)) or 'NULL'})", (turn.id, *names))
            for name, (t, source, conf) in turn.milestones.items():
                db.execute("INSERT INTO milestones (turn, name, t, source, confidence) VALUES (?,?,?,?,?) ON CONFLICT (turn, name) DO UPDATE SET t=excluded.t, source=excluded.source, confidence=excluded.confidence WHERE source!='manual'",
                           (turn.id, name, self.at(t), source, conf))

    def adsb_only(self, heard, t):
        with self.store.write() as db:
            for h in heard:
                note = "address used by two aircraft" if h.duplicate else "in the air" if not h.report.ground else "heard, not matched to anything in the picture"
                db.execute("INSERT INTO adsb_only (session, hex, flight, type, first, last, note) VALUES (?,?,?,?,?,?,?) ON CONFLICT (session, hex, flight) DO UPDATE SET last=excluded.last, note=excluded.note",
                           (self.session, h.hex, h.report.flight, h.report.type, h.first, self.at(t), note))             # the receiver already speaks clock time
            db.execute("DELETE FROM adsb_only WHERE session=? AND EXISTS (SELECT 1 FROM tracks k WHERE k.session=adsb_only.session AND k.hex=adsb_only.hex AND k.label=adsb_only.flight)", (self.session,))

    def flush(self):
        with self.store.write() as db:
            db.executemany("INSERT OR REPLACE INTO points VALUES (" + ",".join("?" * 16) + ")", self.points)
            db.executemany("INSERT INTO facts (session, kind, track, cls, zone, other, start, end, confidence, source, value) VALUES (?,?,?,?,?,?,?,?,?,?,?)", self.facts)
            for number, (cls, seen) in self.seen.items():
                if number in self.rows:
                    db.execute("UPDATE tracks SET cls=?, last=? WHERE id=?", (cls, self.at(seen), self.rows[number]))
        self.points, self.facts, self.seen = [], [], {}

    def finish(self, t, stats):
        self.flush()
        with self.store.write() as db:
            db.execute("UPDATE sessions SET ended=?, stats=? WHERE id=?", (self.at(t), json.dumps(stats), self.session))
