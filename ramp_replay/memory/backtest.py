"""Try a rule on the past before switching it on.

Stored tracks are played back through the same rule code with changed settings. Playback has one
position a second instead of five, so very short events can come out differently. To show how much
that matters, every backtest also replays today's settings and compares them with what was really
flagged at the time.
"""
from __future__ import annotations

import json
import numpy as np

from ..rules.engine import DEFAULTS, RuleEngine
from ..rules.space import GroundSpace
from ..store import StoreError
from ..vision.shapes import footprint


class _Past:
    """A stored track at one moment, with the same face as a live one."""

    def __init__(self, r, hits):
        self.id, self.cls, self.hits, self.seen = r["number"], r["cls"], hits, round(r["t"])
        self.pos, self.vel = np.array([r["x"], r["y"]]), np.array([r["vx"] or 0.0, r["vy"] or 0.0])
        self.heading, self.heading_known, self.moving, self.engine = r["heading"] or 0.0, True, bool(r["moving"]), bool(r["engine"])
        self.sigma, self.cov = r["sigma"] or .5, np.eye(2) * (r["sigma"] or .5) ** 2
        self.length, self.width, self.box = r["length"], r["width"], np.array([r["x0"], r["y0"], r["x1"], r["y1"]])
        self.votes = None

    speed = property(lambda s: float(np.hypot(*s.vel)))
    nose = property(lambda s: s.pos + .41 * (s.length or 8.3) * np.array([np.cos(s.heading), np.sin(s.heading)]))

    def shape(self):
        return footprint(self.cls, self.pos, self.heading, (self.length or 5.4, self.width or 1.9))


def check_rules(changes):
    """Reject unknown rules, unknown options and impossible values before anything runs."""
    for kind, options in changes.items():
        if kind not in DEFAULTS:
            raise StoreError(f"unknown rule {kind!r}")
        for k, v in options.items():
            if k not in DEFAULTS[kind]:
                raise StoreError(f"rule {kind} has no option {k!r}")
            if k == "on":
                if not isinstance(v, bool):
                    raise StoreError("on must be true or false")
            elif isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1000:
                raise StoreError(f"{kind}.{k} must be a number from 0 to 1000")
    return changes


def replay(store, session, changes=None, kinds=None):
    """Incidents the rules would raise on a stored session. changes: {rule: {option: value}}."""
    s = store.row("SELECT * FROM sessions WHERE id=?", session)
    if not s["calibrated"]:
        return []
    cfg = json.loads(s["config"])
    rules = {k: {**cfg["rules"].get(k, {}), **((changes or {}).get(k) or {})} for k in DEFAULTS}
    for k in rules:
        rules[k]["release"] = max(rules[k].get("release", DEFAULTS[k]["release"]), 2.5)
        rules[k]["hold"] = max(0.0, rules[k].get("hold", DEFAULTS[k]["hold"]) - .8)       # one look a second already implies some holding
        if kinds and k not in kinds:
            rules[k]["on"] = False
    engine = RuleEngine(GroundSpace(None), cfg["zones"], rules)
    rows = store.rows("SELECT k.number, k.cls, p.* FROM points p JOIN tracks k ON k.id=p.track WHERE k.session=? AND p.x IS NOT NULL ORDER BY p.t", session)
    hits, now, batch, out = {}, None, {}, []

    def flush():
        if batch:
            live = list(batch.values())
            opened, _ = engine.update(live, now, {a.id: 1 for a in live if a.cls == "aircraft" and a.engine})
            out.extend(opened)

    for r in rows:
        tick = round(r["t"])
        if now is not None and tick != now:
            flush()
            batch.clear()
        now = tick
        hits[r["number"]] = hits.get(r["number"], 0) + 5
        batch[r["number"]] = _Past(r, hits[r["number"]])
    flush()
    return [dict(kind=i.kind, start=i.start, end=i.last, title=i.title, x=i.where[0], y=i.where[1], tracks=i.tracks) for i in out]


def _same(a, b, slack=4.0):
    return a["kind"] == b["kind"] and a["start"] <= (b["end"] or b["start"]) + slack and (a["end"] or a["start"]) >= b["start"] - slack


def _pair(found, past):
    left, hit = list(past), 0
    for f in found:
        m = next((p for p in left if _same(f, p)), None)
        if m is not None:
            left.remove(m)
            hit += 1
    return hit, left


def compare(store, changes, since=None, limit=60):
    """What would have changed. Returns counts per rule, rates per hour and how well playback matches history."""
    check_rules(changes)
    kinds = list(changes)
    sessions = store.rows("SELECT id, started, ended FROM sessions WHERE calibrated=1 AND timebase='clock' AND ended IS NOT NULL" + (" AND started >= ?" if since else "") + " ORDER BY started DESC LIMIT ?", *([since] if since else []), limit)
    hours = sum(s["ended"] - s["started"] for s in sessions) / 3600
    total = {k: dict(flagged=0, replayed=0, proposed=0, agree=0, real_kept=0, real_lost=0, false_kept=0, false_gone=0) for k in kinds}
    examples = []
    for s in sessions:
        past = store.incidents("i.session=?", (s["id"],), "i.start", 10000)
        today, new = replay(store, s["id"], None, kinds), replay(store, s["id"], changes, kinds)
        for k in kinds:
            p, a, b, t = [i for i in past if i["kind"] == k], [i for i in today if i["kind"] == k], [i for i in new if i["kind"] == k], total[k]
            t["flagged"] += len(p)
            t["replayed"] += len(a)
            t["proposed"] += len(b)
            t["agree"] += _pair(a, p)[0]
            for i in p:
                if i["verdict"] in ("real", "false"):
                    t[f"{i['verdict']}_{'kept' if any(_same(i, n) for n in b) else 'lost' if i['verdict'] == 'real' else 'gone'}"] += 1
            examples += [dict(n, session=s["id"]) for n in _pair(a, b)[1]][:3]
    for t in total.values():
        t["rate_now"], t["rate_proposed"] = (round(t["replayed"] / hours, 2), round(t["proposed"] / hours, 2)) if hours else (None, None)
        t["playback_match"] = round(2 * t["agree"] / (t["flagged"] + t["replayed"]), 3) if t["flagged"] + t["replayed"] else None
    return dict(sessions=len(sessions), hours=round(hours, 2), rules=total, new_examples=examples[:12])
