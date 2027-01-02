"""Is something happening more often? Rates per recorded hour, with a test that admits when it cannot tell."""
from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from ..evaluation.stats import poisson_rate, rate_change


def _week(t, zone):
    d = datetime.fromtimestamp(t, ZoneInfo(zone))
    return (d - timedelta(days=d.weekday())).date().isoformat()


def weekly(store, rows, zone, session_filter="timebase='clock' AND ended IS NOT NULL"):
    """One entry per week that has recordings: count, hours and events per hour with a 95% interval."""
    weeks = {}
    for s in store.rows(f"SELECT started, ended FROM sessions WHERE {session_filter}"):
        w = weeks.setdefault(_week(s["started"], zone), dict(hours=0.0, count=0))
        w["hours"] += (s["ended"] - s["started"]) / 3600
    for r in rows:
        w = _week(r["start"], zone)
        if w in weeks:
            weeks[w]["count"] += 1
    return [dict(week=w, **v, **{k: poisson_rate(v["count"], v["hours"])[k] for k in ("rate", "low", "high")}) for w, v in sorted(weeks.items())]


def trend_of(store, rows, zone):
    """First half of the recorded weeks against the second half."""
    weeks = weekly(store, rows, zone)
    if len(weeks) < 2:
        return dict(text="There is less than two weeks of recording, so there is no trend to report yet.", weeks=weeks)
    cut = len(weeks) // 2
    a, b = weeks[:cut], weeks[cut:]
    total = lambda part, k: sum(w[k] for w in part)
    ratio, p = rate_change(total(a, "count"), total(a, "hours"), total(b, "count"), total(b, "hours"))
    ra, rb = total(a, "count") / max(total(a, "hours"), 1e-9), total(b, "count") / max(total(b, "hours"), 1e-9)
    numbers = f"{ra:.2f} an hour in the first {cut} week{'s' if cut > 1 else ''}, {rb:.2f} in the last {len(b)}"
    if p < .05:
        text = f"Yes, {'more' if rb > ra else 'less'} often: {numbers}. A gap this big is unlikely to be chance (p = {p:.3f})."
    else:
        text = f"No clear change: {numbers}. That difference could easily be chance (p = {p:.2f})."
    return dict(text=text, weeks=weeks, p=p, ratio=ratio)


def hot_spots(store, kinds=None, cell=3.0, since=None, limit=12):
    """Where on the pavement alerts pile up. False ones are left out."""
    sql, args = "i.measured=1 AND i.x IS NOT NULL", []
    if kinds:
        sql, args = sql + f" AND i.kind IN ({','.join('?' * len(kinds))})", list(kinds)
    if since:
        sql, args = sql + " AND i.start >= ?", [*args, since]
    cells = {}
    for r in store.incidents(sql, args, limit=100000):
        if r["verdict"] != "false":
            c = cells.setdefault((r["camera"], int(r["x"] // cell), int(r["y"] // cell)), dict(count=0, kinds={}, ids=[]))
            c["count"] += 1
            c["kinds"][r["kind"]] = c["kinds"].get(r["kind"], 0) + 1
            c["ids"].append(r["id"])
    top = sorted(cells.items(), key=lambda c: -c[1]["count"])[:limit]
    return [dict(camera=k[0], x=(k[1] + .5) * cell, y=(k[2] + .5) * cell, size=cell, count=v["count"], kinds=v["kinds"], ids=v["ids"][:20]) for k, v in top]
