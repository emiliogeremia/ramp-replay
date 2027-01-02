"""The shift summary: how the turnarounds went, which targets were missed and what was going on then."""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np

from ..core.timebase import span
from ..memory.checks import estimate, false_alarms
from ..vision.canary import summary as found_share
from ..rules.turnaround import LABELS, MILESTONES, judge


def days(store, zone):
    """Calendar days that have a recording with real time, newest first."""
    found = {}
    for s in store.rows("SELECT started, ended, provenance FROM sessions WHERE timebase='clock' AND ended IS NOT NULL"):
        d = datetime.fromtimestamp(s["started"], ZoneInfo(zone)).date().isoformat()
        entry = found.setdefault(d, dict(day=d, hours=0.0, provenance=set()))
        entry["hours"] += (s["ended"] - s["started"]) / 3600
        entry["provenance"].add(s["provenance"])
    return [dict(d, hours=round(d["hours"], 2), provenance=sorted(d["provenance"])) for d in sorted(found.values(), key=lambda d: d["day"], reverse=True)]


def turns(store, where="1=1", args=(), now=None):
    """Turnarounds with their milestones in order, targets judged and idle gaps."""
    rows = store.rows(f"""SELECT u.*, s.camera, s.title AS camera_title, s.timebase, s.zone AS tz, s.provenance, s.ended AS session_end, s.config, t.number, t.label, t.identity_confidence, t.identity_note, t.type
                          FROM turns u JOIN sessions s ON s.id=u.session LEFT JOIN tracks t ON t.id=u.track WHERE {where} ORDER BY u.began""", *args)
    marks = {}
    for m in store.rows("SELECT * FROM milestones ORDER BY t"):
        marks.setdefault(m["turn"], {})[m["name"]] = m
    for u in rows:
        cfg, have = json.loads(u.pop("config")), marks.get(u["id"], {})
        end = u["ended"] or u["session_end"] or now or u["began"]
        u["idle"] = [[a, b or end, b is None] for a, b in json.loads(u["idle"])]
        u["milestones"] = [dict(name=k, label=LABELS[k], t=have[k]["t"], source=have[k]["source"], confidence=have[k]["confidence"], who=have[k]["who"]) for k in MILESTONES if k in have]
        u["until"], u["targets"] = end, judge({k: (m["t"],) for k, m in have.items()}, end, cfg["targets"], u["timebase"])
        for g in u["targets"]:
            g["cause"] = _cause(u, g, have) if g["state"] == "late" else ""
    return rows


def _cause(u, g, have):
    """What the record shows during a missed target. It states what was seen, never who is to blame."""
    a = have[g["start"]]["t"]
    b = have[g["end"]]["t"] if g["end"] in have else u["until"]
    lines = []
    gaps = [(min(q, b) - max(p, a), p) for p, q, _ in u["idle"] if min(q, b) > max(p, a)]
    if gaps:
        lines.append(f"nobody was near the aircraft for {span(sum(d for d, _ in gaps), u['timebase'])}")
    if g["end"] == "engine_off" and "engine_off" in have:
        lines.append(f"the engine or beacon stayed on for {span(b - a, u['timebase'])}")
    v, c = have.get("first_vehicle"), have.get("last_vehicle_clear")
    if v and c and a <= v["t"] < b and g["end"] not in ("first_person", "engine_off"):
        lines.append(f"a vehicle was alongside for {span(c['t'] - v['t'], u['timebase'])}")
    return ("Seen meanwhile: " + ", and ".join(lines)) if lines else "Nothing in the record explains it"


def spread(values):
    v = np.asarray(values, float)
    return dict(n=len(v), median=None, p90=None) if not len(v) else dict(n=len(v), median=round(float(np.median(v)), 1), p90=round(float(np.quantile(v, .9)), 1))


STEPS = (("Stopped to engine and beacon off", "stopped", "engine_off"), ("Stopped to first person", "stopped", "first_person"), ("Vehicle alongside", "first_vehicle", "last_vehicle_clear"), ("Stopped to moving off", "stopped", "moved_off"))


def _gaps(store, ids, down):
    """Plain sentences on what a reader must not assume: unchecked time, blind spots and a camera that was not trusted."""
    missed = estimate(store, ids)
    out = ["No flag does not mean that nothing happened.", missed["text"] if missed["checked"] else "Nobody has watched quiet minutes from this shift, so the number of missed events is not known."]
    maps = store.rows(f"SELECT result FROM blind_maps WHERE session IN ({','.join('?' * len(ids))}) ORDER BY id DESC LIMIT 1", *ids)
    if maps:
        m = json.loads(maps[0]["result"])
        size = next((s for s in m["sizes"] if s >= .1), m["sizes"][-1])
        found = min(found_share(m, k)[f"{size:.2f}"] for k in m["looks"])
        out.append(f"The last blind-spot map says an object {round(size * 100)} cm wide would be noticed on {found:.0%} of the pavement in plain view, and {sum(c['covered'] for c in m['cells'])} of {len(m['cells'])} squares were hidden behind something.")
    else:
        out.append("There is no blind-spot map for this shift, so the smallest object that could be found is not known.")
    watched = store.value(f"SELECT COUNT(*) FROM sessions WHERE media IS NOT NULL AND id IN ({','.join('?' * len(ids))})", *ids)
    out.append(f"The camera could not be trusted for {span(down, 'clock')}, because it was moved, covered, dark or frozen." if down else "The camera passed its own checks for movement, darkness and a frozen picture all shift." if watched == len(ids) else "Part of this shift was kept without video, so the camera picture cannot be looked at again.")
    return out


def summary(store, day, zone):
    """Everything for one calendar day, or None when nothing was recorded."""
    a = datetime.fromisoformat(day).replace(tzinfo=ZoneInfo(zone))
    a, b = a.timestamp(), (a + timedelta(days=1)).timestamp()
    sessions = store.rows("SELECT id, camera, title, started, ended, provenance, calibrated FROM sessions WHERE timebase='clock' AND ended IS NOT NULL AND started >= ? AND started < ? ORDER BY started", a, b)
    if not sessions:
        return None
    ids = [s["id"] for s in sessions]
    marks = ",".join("?" * len(ids))
    todays = turns(store, f"u.session IN ({marks})", ids)
    steps = []
    for name, p, q in STEPS:
        have = [{m["name"]: m["t"] for m in u["milestones"]} for u in todays]
        steps.append(dict(name=name, **spread([h[q] - h[p] for h in have if p in h and q in h])))
    breaches = [dict(turn=u["id"], stand=u["stand"], aircraft=u["label"] or "no ADS-B match", target=g["name"], over=round(g["used"] - g["target"]), at=u["began"], cause=g["cause"]) for u in todays for g in u["targets"] if g["state"] == "late"]
    incidents = store.incidents(f"i.session IN ({marks})", ids, "i.start", 10000)
    kinds = {}
    for i in incidents:
        k = kinds.setdefault(i["kind"], dict(flags=0, real=0, false=0, expected=0, unreviewed=0, open=0))
        k["flags"] += 1
        k[i["verdict"] or "unreviewed"] += 1
        k["open"] += i["status"] != "resolved"
    down = store.value(f"SELECT SUM(end - start) FROM facts WHERE kind='camera' AND session IN ({marks})", *ids) or 0
    named = store.row(f"SELECT COUNT(*) AS n, SUM(label IS NOT NULL) AS named FROM tracks WHERE cls='aircraft' AND last - first > 8 AND session IN ({marks})", *ids)
    weather = store.rows(f"SELECT zone, start, end, source FROM facts WHERE kind='weather' AND session IN ({marks}) ORDER BY start", *ids)
    return dict(day=day, zone=zone, hours=round(sum(s["ended"] - s["started"] for s in sessions) / 3600, 2), sessions=sessions, provenance=sorted({s["provenance"] for s in sessions}), turns=todays, steps=steps, breaches=breaches,
                idle=[dict(stand=u["stand"], aircraft=u["label"] or "no ADS-B match", start=p, seconds=round(q - p)) for u in todays for p, q, _ in u["idle"]], incidents=kinds, flags=len(incidents), false_alarms=false_alarms(store, ids),
                camera_down_s=round(down), gaps=_gaps(store, ids, down), aircraft=dict(seen=named["n"], named=named["named"] or 0), weather=weather)
