"""Marks the system against a person's own notes from the same hours. This is how a pilot is scored.

The observer writes down what they saw without seeing the screen: date, start, end, what, where. The
sheet is frozen, and only then compared with the flags. Anything only the observer saw is a miss.
Anything only the system saw has to be judged on its picture, and it counts as false until then.
"""
from __future__ import annotations

import csv
import hashlib
from itertools import combinations
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from ..calibration.pose import CameraPose
from ..evaluation.stats import poisson_rate, wilson
from ..rules.engine import SEVERITY
from ..rules.turnaround import MILESTONES
from ..store import StoreError

COLUMNS = ("date", "start", "end", "kind", "where", "note")
TEMPLATE = "date,start,end,kind,where,note\n2026-12-15,14:05:10,14:05:30,prop,Stand A2,example line to delete\n2026-12-15,14:03:20,,engine_off,Stand A2,example line to delete\n"
CAPTURE_S = 60.0                     # a milestone counts as captured when the system is this close to the observer


def read_sheet(path, zone):
    """Rows as epoch times. Stops with the line number when something is wrong."""
    out, tz = [], ZoneInfo(zone)
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = [c for c in COLUMNS[:4] if c not in (reader.fieldnames or [])]
        if missing:
            raise StoreError(f"{path} has no column {', '.join(missing)}")
        for n, r in enumerate(reader, 2):
            if not any((v or "").strip() for v in r.values() if isinstance(v, str)):
                continue
            kind = (r["kind"] or "").strip()
            if kind not in SEVERITY and kind not in MILESTONES:
                raise StoreError(f"{path} line {n}: kind must be one of {', '.join([*SEVERITY, *MILESTONES])}")
            try:
                a, b = (datetime.fromisoformat(f"{r['date'].strip()}T{(r[k] or r['start']).strip()}").replace(tzinfo=tz).timestamp() for k in ("start", "end"))
            except ValueError:
                raise StoreError(f"{path} line {n}: write the date as 2026-12-15 and times as 14:05:10") from None
            if b < a:
                raise StoreError(f"{path} line {n}: it ends before it starts")
            out.append(dict(kind=kind, start=a, end=b, where=(r.get("where") or "").strip(), note=(r.get("note") or "").strip(), line=n))
    return out


def _milestones(store, steps, ids, inside):
    """How many of the observer's turnaround times the system also has, and how far apart the two are."""
    if not steps:
        return {}
    left = [m for m in store.rows(f"SELECT m.name, m.t, t.stand FROM milestones m JOIN turns t ON t.id=m.turn WHERE m.source!='manual' AND t.session IN ({','.join('?' * len(ids))})", *ids) if inside(m["t"])]
    gaps = {}
    for s in steps:
        near = [m for m in left if m["name"] == s["kind"] and abs(m["t"] - s["start"]) <= CAPTURE_S and (not s["where"] or s["where"].lower() == m["stand"].lower())]
        best = min(near, key=lambda m: abs(m["t"] - s["start"]), default=None)
        if best:
            left.remove(best)
        gaps.setdefault(s["kind"], []).append(abs(best["t"] - s["start"]) if best else None)
    return {k: dict(observed=len(gaps[k]), captured=sum(g is not None for g in gaps[k]), median_s=round(float(np.median([g for g in gaps[k] if g is not None])), 1) if any(g is not None for g in gaps[k]) else None,
                    system_only=sum(m["name"] == k for m in left)) for k in MILESTONES if k in gaps}


def tape_errors(cal, rows):
    """rows: px, py, x, y of taped spots. Spots the fit already used are left out, because they flatter it."""
    used = [n for n, r in enumerate(rows, 1) if (np.hypot(*(cal.ground - r[2:]).T) < .05).any()]
    fresh, out = [r for n, r in enumerate(rows, 1) if n not in used], {}
    pose = CameraPose(cal)
    for a, b in combinations(fresh, 2):
        got, sigma = cal.distance(*cal.to_ground([a[:2], b[:2]]))
        far = max(float(np.hypot(*(np.array(p[2:]) - pose.position[:2]))) for p in (a, b))
        band = "near, under 25 m" if far < 25 else "middle, 25 to 45 m" if far < 45 else "far, over 45 m"
        out.setdefault(band, []).append((abs(got - float(np.hypot(a[2] - b[2], a[3] - b[3]))), sigma))
    return dict(spots=len(fresh), pairs=sum(map(len, out.values())), reused=used, bands={k: dict(pairs=len(v), median=round(float(np.median([e for e, _ in v])), 3), p90=round(float(np.percentile([e for e, _ in v], 90)), 3),
                inside=round(float(np.mean([e <= 2 * s for e, s in v])), 3)) for k, v in sorted(out.items(), key=lambda q: ("near", "middle", "far").index(q[0].split(",")[0]))})


def score(store, sheet, zone, slack=20.0, watched=None):
    """slack: seconds a wristwatch may be off. watched: [(start, end)], or the hours of every session the sheet touches."""
    rows = read_sheet(sheet, zone)
    sessions = store.rows("SELECT id, started, ended, provenance FROM sessions WHERE timebase='clock' AND ended IS NOT NULL")
    days = {datetime.fromtimestamp(r["start"], ZoneInfo(zone)).date() for r in rows}
    sessions = [s for s in sessions if (any(a < s["ended"] and b > s["started"] for a, b in watched) if watched else datetime.fromtimestamp(s["started"], ZoneInfo(zone)).date() in days)]
    if not sessions:
        raise StoreError("no finished recording covers those hours")
    windows = watched or [(s["started"], s["ended"]) for s in sessions]
    inside = lambda t: any(a <= t <= b for a, b in windows)
    ids = [s["id"] for s in sessions]
    flags = [i for i in store.incidents(f"i.session IN ({','.join('?' * len(ids))}) AND i.kind!='camera'", ids, "i.start", 100000) if inside(i["start"])]
    unrecorded = [r for r in rows if not any(s["started"] - slack <= r["start"] <= s["ended"] + slack for s in sessions)]
    rows = [r for r in rows if r not in unrecorded]
    steps, rows = [r for r in rows if r["kind"] in MILESTONES], [r for r in rows if r["kind"] not in MILESTONES]
    left, pairs = list(flags), []
    for r in rows:
        near = [i for i in left if i["kind"] == r["kind"] and i["start"] <= r["end"] + slack and (i["end"] or i["key_time"]) >= r["start"] - slack]
        if near:
            best = min(near, key=lambda i: abs(i["start"] - r["start"]))
            left.remove(best)
            pairs.append((r, best))
    missed = [r for r in rows if not any(r is p for p, _ in pairs)]
    extra_real = [i for i in left if i["verdict"] in ("real", "expected")]         # the observer missed these, and the picture shows it
    false = [i for i in left if i not in extra_real]
    hours, out = sum(b - a for a, b in windows) / 3600, {}
    for k in [None, *SEVERITY]:
        of = lambda items, get=lambda x: x["kind"]: sum(1 for x in items if k is None or get(x) == k)
        hit, seen_late, gone, wrong = of(pairs, lambda p: p[0]["kind"]), of(extra_real), of(missed), of(false)
        if k and not hit + seen_late + gone + wrong:
            continue
        real = hit + seen_late + gone
        out[k or "all"] = dict(observed=hit + gone, found=hit, missed=gone, observer_missed=seen_late, false=wrong, recall=round((hit + seen_late) / real, 3) if real else None, recall_range=[round(v, 3) for v in wilson(hit + seen_late, real)],
                               precision=round((hit + seen_late) / (hit + seen_late + wrong), 3) if hit + seen_late + wrong else None, precision_range=[round(v, 3) for v in wilson(hit + seen_late, hit + seen_late + wrong)], false_per_hour=poisson_rate(wrong, hours))
    return dict(sheet_sha256=hashlib.sha256(Path(sheet).read_bytes()).hexdigest(), hours=round(hours, 2), sessions=ids, provenance=sorted({s["provenance"] for s in sessions}), kinds=out, milestones=_milestones(store, steps, ids, inside), missed=missed, unrecorded=unrecorded,
                false=[dict(id=i["id"], title=i["title"], start=i["start"], judged=i["verdict"]) for i in false])
