"""Rebuilds an incident from stored tracks and facts: who was where, in what order, with sources.

Every line is a recorded fact. Nothing is inferred about cause or blame.
"""
from __future__ import annotations

import json

import numpy as np

from ..core.timebase import label
from ..rules.turnaround import LABELS
from ..store import StoreError


def scene(store, session, start, end):
    """Tracks with their points between two times, ready to draw from above or over the video."""
    s = store.row("SELECT * FROM sessions WHERE id=?", session)
    if s is None:
        raise StoreError(f"no session {session}")
    tracks = {}
    for r in store.rows("""SELECT k.number, k.cls, k.label, k.type, k.identity_confidence, k.identity_note, p.* FROM points p JOIN tracks k ON k.id=p.track
                           WHERE k.session=? AND p.t BETWEEN ? AND ? ORDER BY p.t""", session, start, end):
        tr = tracks.setdefault(r["number"], dict(number=r["number"], cls=r["cls"], label=r["label"], type=r["type"], confidence=r["identity_confidence"], note=r["identity_note"], points=[]))
        tr["points"].append([r[k] for k in ("t", "x", "y", "sigma", "heading", "moving", "engine", "x0", "y0", "x1", "y1", "length", "width")])
    return dict(session=session, start=start, end=end, timebase=s["timebase"], zone=s["zone"], calibrated=bool(s["calibrated"]), started=s["started"], media=s["media"], provenance=s["provenance"], config=json.loads(s["config"]), tracks=list(tracks.values()))


def rebuild(store, incident, before=45.0, after=30.0):
    i = store.incident(incident)
    a, b = i["start"] - before, (i["end"] or i["key_time"]) + after
    b = min(b, i["start"] + 300)
    view = scene(store, i["session"], a, b)
    names = {t["number"]: f"{t['cls'].capitalize()} {t['number']}" + (f" ({t['label']})" if t["label"] else "") for t in view["tracks"]}
    who, lines = set(i["tracks"]), []
    add = lambda t, text, source, main=False: lines.append(dict(t=t, text=text, source=source, main=main))
    for f in store.rows("""SELECT f.*, t.number, o.number AS other_number FROM facts f LEFT JOIN tracks t ON t.id=f.track LEFT JOIN tracks o ON o.id=f.other
                           WHERE f.session=? AND f.end >= ? AND f.start <= ?""", i["session"], a, b):
        n, name = f["number"], names.get(f["number"], "")
        if f["kind"] in ("weather", "camera"):
            add(max(f["start"], a), f"{f['zone'].capitalize()}" + (" reported" if f["kind"] == "weather" else ", camera not trusted"), f["source"])
            continue
        if n not in who and f["other_number"] not in who:
            continue
        if not name:
            continue
        text = dict(in_zone=(f"{name} enters {f['zone']}", f"{name} leaves {f['zone']}"), on_stand=(f"{name} is on {f['zone']}", f"{name} leaves {f['zone']}"), engine=(f"Engine running on {name}", f"Engine no longer seen running on {name}"),
                    moving=(f"{name} starts moving", f"{name} stops"), near=(f"{name} comes within 3 m of {names.get(f['other_number'], 'an aircraft')}", f"{name} moves away from {names.get(f['other_number'], 'the aircraft')}")).get(f["kind"])
        if text:
            if f["start"] >= a:
                add(f["start"], text[0], f["source"])
            elif f["kind"] in ("on_stand", "engine", "in_zone"):
                add(a, text[0].replace("enters", "is already in") + ", from before this window", f["source"])
            if f["end"] <= b:
                add(f["end"], text[1], f["source"])
    for m in store.rows("SELECT m.*, u.stand FROM milestones m JOIN turns u ON u.id=m.turn WHERE u.session=? AND m.t BETWEEN ? AND ?", i["session"], a, b):
        add(m["t"], f"{LABELS[m['name']]} on {m['stand']}", m["source"])
    for o in store.incidents("i.session=? AND i.start BETWEEN ? AND ? AND i.id != ?", (i["session"], a, b, incident)):
        add(o["start"], f"Also flagged: {o['title']}", "rule")
    add(i["start"], i["title"], "rule", True)
    if i["distance"] is not None and i["measured"]:
        add(i["key_time"], f"Closest, {i['distance']:.1f} m ± {max(i['sigma'] or 0, .1):.1f}", "measured", True)
    elif i["kind"] == "speed":
        add(i["key_time"], f"Fastest, {i['value'] * 3.6:.0f} km/h", "measured", True)
    if i["end"]:
        add(i["end"], "Flag ends", "rule", True)
    lines.sort(key=lambda r: (r["t"], not r["main"]))
    for r in lines:
        r["at"] = label(r["t"], view["timebase"], view["zone"])
        r["offset"] = round(r["t"] - i["start"], 1)
    gaps = [names[t["number"]] for t in view["tracks"] if t["number"] in who and len(t["points"]) > 1 and max(np.diff([p[0] for p in t["points"]])) > 2.5]
    limits = ["Times are when the camera first saw each thing, give or take a second."] + [f"{g} was out of sight for part of this." for g in gaps]
    if not view["calibrated"]:
        limits.append("This camera is not calibrated, so there are no distances.")
    return dict(incident=i, lines=lines, scene=view, limits=limits)
