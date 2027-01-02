"""Runs a query over the recorded facts and shows its evidence and its limits."""
from __future__ import annotations

import json
import time
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo

from ..core.timebase import label, span
from .language import NotUnderstood, Query, read

NAMES = dict(fod="possible FOD", prop="person near a live propeller", speed="vehicle over the speed limit", proximity="vehicle close to an aircraft", person_moving_aircraft="person close to a moving aircraft",
             zone="wrong zone", left_behind="something left behind", camera="camera fault")
NOUN = dict(person="a person", vehicle="a vehicle", aircraft="an aircraft", object="an object")
EXAMPLES = ["Show every time a vehicle crossed the stand line while engines were running", "How many people were in the taxilane last week?", "When was the last possible FOD?", "Longest turnaround in the last 7 days",
            "How many speeding alerts while it was raining?", "Busiest hour for vehicles near aircraft", "Are wrong zone alerts getting worse?", "How many alerts were false alarms?"]


class Memory:
    def __init__(self, store, zone="UTC"):
        self.store, self.zone = store, zone

    # ------------------------------------------------------------ what exists
    def zones(self):
        out = {}
        for r in self.store.rows("SELECT DISTINCT config FROM sessions"):
            out.update({z["name"]: z["kind"] for z in json.loads(r["config"])["zones"]})
        return out

    def labels(self):
        return [r["label"] for r in self.store.rows("SELECT DISTINCT label FROM tracks WHERE label IS NOT NULL AND length(label) > 2")]

    def ask(self, question, now=None):
        """Always returns a dict. `ok` is False when the question cannot be answered from the records."""
        now = now or self.store.value("SELECT MAX(ended) FROM sessions WHERE timebase='clock'") or time.time()
        try:
            q = read(question, now, self.zone, self.zones(), self.labels())
        except NotUnderstood as e:
            return dict(ok=False, question=question, text=str(e) + ".", unknown=e.words, rows=[], examples=EXAMPLES)
        return self.run(q, question)

    # ------------------------------------------------------------ spans
    def _scope(self, q, column="start"):
        sql, args = "s.timebase='clock'", []
        if q.since is not None:
            sql, args = sql + f" AND {column} >= ? AND {column} < ?", [q.since, q.until]
        return sql, args

    def spans(self, c, q):
        """Time spans for one clause: dicts with session, start, end and what they are."""
        get = {"alert": self._alerts, "turnaround": self._turns, "idle": self._idle, "present": self._present}.get(c.what, self._facts)
        rows = get(c, q)
        if q.hours and c is q.main:
            rows = [r for r in rows if self._in_hours(r["start"], q.hours)]
        return rows

    def _in_hours(self, t, hours):
        d = datetime.fromtimestamp(t, ZoneInfo(self.zone))
        h, (a, b) = d.hour + d.minute / 60 + d.second / 3600, hours
        return a <= h < b if a <= b else h >= a or h < b

    def _zone_names(self, zone):
        if zone is None or not zone.startswith("kind:"):
            return [zone] if zone else None
        return [n for n, k in self.zones().items() if k == zone[5:]]

    def _facts(self, c, q):
        kind = {"zone": "in_zone", "moving": "moving", "near": "near", "engine": "engine", "on_stand": "on_stand", "weather": "weather", "camera": "camera"}[c.what]
        sql, args = self._scope(q, "f.start")
        # Something already going on when the window opens still counts, so widen the search for the "while" side.
        if c is not q.main and q.since is not None:
            sql, args = "s.timebase='clock' AND f.end >= ? AND f.start < ?", [q.since, q.until]
        sql, args = sql + " AND f.kind=?", [*args, kind]
        names = self._zone_names(c.condition and None or c.zone)
        if names is not None:
            sql, args = sql + f" AND f.zone IN ({','.join('?' * len(names))})", args + names
        if c.condition:
            sql, args = sql + " AND f.zone=?", [*args, c.condition]
        if c.cls and c.what != "weather":
            sql, args = sql + " AND f.cls=?", [*args, c.cls]
        if c.label:
            sql, args = sql + " AND (t.label=? OR o.label=?)", [*args, c.label, c.label]
        rows = self.store.rows(f"""SELECT f.session, f.start, f.end, f.cls, f.zone, f.source, f.confidence, f.value, t.number, t.label, o.number AS other, o.label AS other_label, s.camera, s.title AS camera_title, s.provenance
                                   FROM facts f JOIN sessions s ON s.id=f.session LEFT JOIN tracks t ON t.id=f.track LEFT JOIN tracks o ON o.id=f.other WHERE {sql} ORDER BY f.start""", *args)
        for r in rows:
            who = f"{(r['cls'] or 'object').capitalize()} {r['number']}" + (f" ({r['label']})" if r["label"] else "")
            r["what"] = {"in_zone": f"{who} in {r['zone']}", "on_stand": f"{who} on {r['zone']}", "moving": f"{who} moving", "engine": f"Engine running on {who}, from {r['source']}", "weather": (r["zone"] or "").capitalize(),
                         "camera": f"Camera {r['zone']}", "near": f"{who} near Aircraft {r['other']}" + (f", closest {r['value']:.1f} m" if r["value"] is not None else "")}[kind]
        return rows

    def _present(self, c, q):
        sql, args = self._scope(q, "t.first")
        if c.label:
            sql, args = sql + " AND t.label=?", [*args, c.label]
        rows = self.store.rows(f"SELECT t.session, t.first AS start, t.last AS end, t.cls, t.number, t.label, s.camera, s.title AS camera_title, s.provenance FROM tracks t JOIN sessions s ON s.id=t.session WHERE {sql} AND t.cls=? ORDER BY t.first", *args, c.cls)
        for r in rows:
            r["what"] = f"{r['cls'].capitalize()} {r['number']} in view" + (f" ({r['label']})" if r["label"] else "")
        return rows

    def _alerts(self, c, q):
        sql, args = self._scope(q, "i.start")
        if c.kinds:
            sql, args = sql + f" AND i.kind IN ({','.join('?' * len(c.kinds))})", args + list(c.kinds)
        if c.status:
            sql += " AND i.status!='resolved'" if c.status == "open" else " AND i.status='resolved'"
        names = self._zone_names(c.zone)
        if names is not None:
            sql, args = sql + f" AND i.zone IN ({','.join('?' * len(names))})", args + names
        rows = self.store.incidents(sql, args, "i.start", 100000)
        if c.verdict:
            rows = [r for r in rows if r["verdict"] == c.verdict]
        if c.cls:
            known = {(t["session"], t["number"]): t["cls"] for t in self.store.rows("SELECT session, number, cls FROM tracks")}
            rows = [r for r in rows if any(known.get((r["session"], n)) == c.cls for n in r["tracks"])]
        if c.label:
            named = {(t["session"], t["number"]) for t in self.store.rows("SELECT session, number FROM tracks WHERE label=?", c.label)}
            rows = [r for r in rows if any((r["session"], n) in named for n in r["tracks"])]
        return [dict(session=r["session"], start=r["start"], end=r["end"] or r["start"], what=r["title"], incident=r["id"], camera=r["camera"], camera_title=r["camera_title"], provenance=r["provenance"], verdict=r["verdict"]) for r in rows]

    def _turns(self, c, q):
        sql, args = self._scope(q, "u.began")
        names = self._zone_names(c.zone)
        if names is not None:
            sql, args = sql + f" AND u.stand IN ({','.join('?' * len(names))})", args + names
        if c.label:
            sql, args = sql + " AND t.label=?", [*args, c.label]
        rows = self.store.rows(f"""SELECT u.id AS turn, u.session, COALESCE(a.t, u.began) AS start, b.t AS end, u.stand, u.idle, t.label, s.camera, s.title AS camera_title, s.provenance FROM turns u JOIN sessions s ON s.id=u.session
                                   LEFT JOIN tracks t ON t.id=u.track JOIN milestones a ON a.turn=u.id AND a.name='stopped' JOIN milestones b ON b.turn=u.id AND b.name='moved_off' WHERE {sql} ORDER BY start""", *args)
        for r in rows:
            r["what"] = f"{r['label'] or 'Aircraft'} on {r['stand']}, {span(r['end'] - r['start'], 'clock')} from stop to moving off"
        return rows

    def _idle(self, c, q):
        sql, args = self._scope(q, "u.began")
        names = self._zone_names(c.zone)
        out = []
        for r in self.store.rows(f"SELECT u.*, s.camera, s.title AS camera_title, s.provenance, t.label FROM turns u JOIN sessions s ON s.id=u.session LEFT JOIN tracks t ON t.id=u.track WHERE {sql} ORDER BY u.began", *args):
            if names is None or r["stand"] in names:
                out += [dict(session=r["session"], start=a, end=b, what=f"Nobody near {r['label'] or 'the aircraft'} on {r['stand']} for {span(b - a, 'clock')}", turn=r["id"], camera=r["camera"], camera_title=r["camera_title"], provenance=r["provenance"])
                        for a, b in json.loads(r["idle"]) if b]
        return out

    # ------------------------------------------------------------ joining and answering
    def run(self, q: Query, question=""):
        rows = self.spans(q.main, q)
        for c in q.during:
            others = {}
            for r in self.spans(c, q):
                others.setdefault(r["session"], []).append(r)
            kept = []
            for r in rows:
                hits = [o for o in others.get(r["session"], ()) if o["start"] <= r["end"] and o["end"] >= r["start"] and not (o.get("number") is not None and o.get("number") == r.get("number") and c.what == q.main.what)]
                if bool(hits) != c.missing:
                    kept.append({**r, "because": r.get("because", []) + [h["what"] for h in hits[:2]]})
            rows = kept
        return self._say(q, rows, question)

    def reading(self, q):
        """The question as it was understood, in plain words, so a misreading is easy to spot."""
        return " ".join(filter(None, [self._describe(q.main), *(f"while {'no ' if c.missing else ''}{self._describe(c)}" for c in q.during),
                                      f"between {self._hm(q.hours[0])} and {self._hm(q.hours[1])}" if q.hours else "", q.period if q.period[:3] in ("tod", "yes", "thi") else f"on {q.period}" if q.period[-1].isdigit() else f"in {q.period}"]))

    @staticmethod
    def _hm(h):
        return f"{int(h) % 24:02d}:{round(h % 1 * 60):02d}"

    @staticmethod
    def _describe(c):
        zone = c.zone and ("any " + c.zone[5:] if c.zone.startswith("kind:") else c.zone)
        if c.what == "alert":
            kind = " or ".join(NAMES[k] for k in c.kinds)
            text = f"{kind} alerts" if kind else "alerts"
            text = f"{dict(real='confirmed', false='false', expected='expected').get(c.verdict, '')} {text}".strip() + (f" that are {c.status}" if c.status else "") + (f" about {NOUN[c.cls]}" if c.cls else "") + (f" in {zone}" if zone else "")
        else:
            who = NOUN.get(c.cls, "anything")
            text = dict(zone=f"{who} in {zone}", engine="an engine running on any aircraft in view", near=f"{'a person or vehicle' if c.cls is None else who} near an aircraft", on_stand=f"an aircraft on {zone or 'any stand'}", weather=f"{c.condition}",
                        turnaround="finished turnarounds" + (f" on {zone}" if zone else ""), idle="idle gaps" + (f" on {zone}" if zone else ""), moving=f"{who} moving", present=f"{who} in view", camera="camera faults")[c.what]
        return text + (f" for {c.label}" if c.label else "")

    def _hours_recorded(self, q):
        sql, args = "timebase='clock' AND ended IS NOT NULL", []
        rows, total = self.store.rows(f"SELECT started, ended FROM sessions WHERE {sql}", *args), 0.0
        for r in rows:
            a, b = (r["started"], r["ended"]) if q.since is None else (max(r["started"], q.since), min(r["ended"], q.until))
            total += max(0.0, b - a)
        return total / 3600

    def _say(self, q, rows, question):
        n, hours = len(rows), self._hours_recorded(q)
        length = lambda r: r["end"] - r["start"]
        reading = self.reading(q)
        when = lambda t: label(t, "clock", self.zone, date=True)
        answer = dict(ok=True, question=question, reading=reading, count=n, rows=rows, hours_recorded=round(hours, 2), do=q.do)
        if hours == 0:
            return {**answer, "ok": False, "text": f"Nothing was recorded for {q.period}, so I cannot say.", "limits": []}
        if q.do == "trend":
            from .trends import trend_of
            answer.update(trend_of(self.store, rows, self.zone))
        elif n == 0:
            answer["text"] = f"None recorded in {hours:.1f} recorded hours. That is not proof that none happened."
        elif q.do in ("longest", "last", "first"):
            r = max(rows, key=length) if q.do == "longest" else rows[-1] if q.do == "last" else rows[0]
            answer["rows"] = sorted(rows, key=length, reverse=True) if q.do == "longest" else rows[::-1] if q.do == "last" else rows
            answer["text"] = f"{r['what']}, {when(r['start'])}" + (f", lasting {span(length(r), 'clock')}" if q.do == "longest" and q.main.what not in ("turnaround", "idle") else "") + "."
        elif q.do in ("total", "average"):
            lengths = sorted(map(length, rows))
            mid = (lengths[(n - 1) // 2] + lengths[n // 2]) / 2
            answer["text"] = f"{span(sum(lengths), 'clock')} in total, in {n} {'stretch' if n == 1 else 'stretches'}." if q.do == "total" else f"Median {span(mid, 'clock')}, over {n}. Shortest {span(lengths[0], 'clock')}, longest {span(lengths[-1], 'clock')}."
        elif q.do == "busiest":
            by = Counter(datetime.fromtimestamp(r["start"], ZoneInfo(self.zone)).hour for r in rows)
            hour, top = by.most_common(1)[0]
            answer["text"], answer["by_hour"] = f"{hour:02d}:00 to {hour + 1:02d}:00, with {top} of {n}. This is a plain count and does not allow for how many hours of each were recorded.", dict(sorted(by.items()))
        else:
            answer["text"] = f"{n} {'time' if n == 1 else 'times'} in {hours:.1f} recorded hours."
        answer["limits"] = self._limits(q, rows)
        return answer

    def _limits(self, q, rows):
        out, sources = [], {r["provenance"] for r in rows}
        if "simulated" in sources:
            out.append("These rows come from simulated data, not a real ramp." if sources == {"simulated"} else "Some of these rows come from simulated data.")
        skipped = self.store.value("SELECT COUNT(*) FROM sessions WHERE timebase='video'")
        if skipped:
            out.append(f"{skipped} recording{'s' if skipped > 1 else ''} with no real clock {'were' if skipped > 1 else 'was'} left out.")
        if any(c.what == "engine" for c in [q.main, *q.during]):
            out.append("An engine counts as running from beacon flashes, propeller flicker or taxiing. It means any aircraft in view, not always the nearest one.")
        if any(c.cls == "person" for c in [q.main, *q.during]):
            out.append("One person can be counted more than once, because tracking loses people behind aircraft.")
        if any(c.what == "near" for c in [q.main, *q.during]):
            out.append("Near means within 3 m of the aircraft's outline.")
        down = self.store.value("SELECT SUM(f.end - f.start) FROM facts f JOIN sessions s ON s.id=f.session WHERE f.kind='camera' AND s.timebase='clock' AND f.start >= ? AND f.start < ?", q.since or 0, q.until or 1e12)
        if down:
            out.append(f"The camera could not be trusted for {span(down, 'clock')} of this period.")
        return out
