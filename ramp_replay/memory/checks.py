"""The miss check: how many events did the system not flag?

Counting false alarms is easy, because every alarm is on a list. Misses are on no list. So the system
draws random quiet minutes, in which it flagged nothing, and asks a person to watch them. What they
find is scaled up to the whole shift with an honest interval. Minutes with activity are drawn more
often than empty ones, and the sums allow for that.
"""
from __future__ import annotations

import numpy as np

from ..evaluation.stats import weighted_poisson, wilson
from ..store import StoreError

WINDOW_S = 30.0


def _windows(store, session):
    """All unflagged windows, split into ones with something moving and ones without."""
    s = store.row("SELECT * FROM sessions WHERE id=?", session)
    if s is None or s["ended"] is None:
        raise StoreError("that session is not finished")
    starts = np.arange(s["started"], s["ended"] - WINDOW_S + .01, WINDOW_S)
    flagged = store.rows("SELECT start, COALESCE(end, key_time) AS end FROM incidents WHERE session=? AND kind != 'camera'", session)
    moving = store.rows("SELECT start, end FROM facts WHERE session=? AND kind='moving'", session)
    touch = lambda a, spans: any(x["start"] < a + WINDOW_S and x["end"] >= a for x in spans)
    out = {"active": [], "quiet": []}
    for a in starts:
        if not touch(a, flagged):
            out["active" if touch(a, moving) else "quiet"].append(float(a))
    return s, out


def draw(store, session, n=10, seed=None, who="system"):
    """Pick windows to check. About four in five come from active minutes."""
    if not 1 <= n <= 200:
        raise StoreError("ask for 1 to 200 checks")
    s, windows = _windows(store, session)
    taken = {r["start"] for r in store.rows("SELECT start FROM checks WHERE session=?", session)}
    rng, made = np.random.default_rng(seed), []
    want = dict(active=int(np.ceil(.8 * n)))
    want["quiet"] = n - want["active"]
    with store.write() as db:
        for stratum, starts in windows.items():
            free = [a for a in starts if a not in taken]
            for a in rng.permutation(free)[:want[stratum]]:
                made.append(db.execute("INSERT INTO checks (session, start, end, stratum, population_s) VALUES (?,?,?,?,?)", (session, float(a), float(a) + WINDOW_S, stratum, len(starts) * WINDOW_S)).lastrowid)
        store.audit(who, "check.draw", session, f"{len(made)} windows")
    return made


def answer(store, check, who, result, kind=None, count=1):
    if result not in ("clear", "missed", "unsure"):
        raise StoreError("a check is clear, missed or unsure")
    if result == "missed" and not kind:
        raise StoreError("say what was missed")
    with store.write() as db:
        if not db.execute("UPDATE checks SET result=?, missed_kind=?, missed_count=?, who=?, at=strftime('%s','now') WHERE id=?",
                          (result, kind if result == "missed" else None, int(count) if result == "missed" else 0, who, check)).rowcount:
            raise StoreError(f"no check {check}")
        store.audit(who, "check.answer", check, result)


def estimate(store, sessions=None):
    """Estimated misses and recall over the sessions that were checked."""
    where, args = "c.result IN ('clear','missed') AND s.timebase='clock'", []
    if sessions:
        where, args = where + f" AND c.session IN ({','.join('?' * len(sessions))})", list(sessions)
    rows = store.rows(f"SELECT c.* FROM checks c JOIN sessions s ON s.id=c.session WHERE {where}", *args)
    if not rows:
        return dict(checked=0, text="No quiet minutes have been checked yet, so nothing is known about misses.")
    groups = {}
    for r in rows:
        g = groups.setdefault((r["session"], r["stratum"]), dict(n=0, missed=0, population=r["population_s"] / WINDOW_S))
        g["n"] += 1
        g["missed"] += r["missed_count"] or 0
    pooled = {}                               # pool sessions so a stratum with one check in it does not blow up
    for (_, stratum), g in groups.items():
        p = pooled.setdefault(stratum, dict(n=0, missed=0, population=0))
        for k in p:
            p[k] += g[k]
    total, low, high = weighted_poisson([g["missed"] for g in pooled.values()], [g["population"] / g["n"] for g in pooled.values()])
    ids = {s for s, _ in groups}
    marks = ",".join("?" * len(ids))
    hours = store.value(f"SELECT SUM(ended - started) FROM sessions WHERE id IN ({marks})", *ids) / 3600
    real = sum(1 for i in store.incidents(f"i.session IN ({marks})", tuple(ids), limit=100000) if i["verdict"] in ("real", "expected"))
    out = dict(checked=len(rows), found=sum(g["missed"] for g in pooled.values()), strata=pooled, sessions=len(ids), hours=round(hours, 2), missed=round(total, 1), missed_low=round(low, 1), missed_high=round(high, 1),
               missed_per_hour=round(total / hours, 2), missed_per_hour_high=round(high / hours, 2), flagged_real=real)
    if real:
        out["recall"], out["recall_low"], out["recall_high"] = (round(real / (real + v), 3) for v in (total, high, low))
    out["text"] = f"{out['found']} missed in {len(rows)} checked windows. Scaled up, about {total:.0f} missed in {hours:.1f} hours, and likely between {low:.0f} and {high:.0f}."
    return out


def false_alarms(store, sessions=None):
    """Precision and false alarms per hour, from verdicts. Unreviewed flags are reported, never assumed real."""
    where, args = "s.timebase='clock' AND i.kind != 'camera'", []
    if sessions:
        where, args = where + f" AND i.session IN ({','.join('?' * len(sessions))})", list(sessions)
    rows, out = store.incidents(where, args, limit=100000), {}
    for k in [None, *sorted({r["kind"] for r in rows})]:
        part = [r for r in rows if k is None or r["kind"] == k]
        n = {v: sum(1 for r in part if r["verdict"] == v) for v in ("real", "false", "expected", None)}
        judged = n["real"] + n["false"] + n["expected"]
        low, high = wilson(n["real"] + n["expected"], judged)
        out[k or "all"] = dict(flags=len(part), real=n["real"], expected=n["expected"], false=n["false"], unreviewed=n[None], precision=round((n["real"] + n["expected"]) / judged, 3) if judged else None, low=round(low, 3), high=round(high, 3))
    hours = store.value("SELECT SUM(ended - started) FROM sessions s WHERE timebase='clock' AND ended IS NOT NULL" + (f" AND id IN ({','.join('?' * len(sessions))})" if sessions else ""), *(sessions or [])) or 0
    from ..evaluation.stats import poisson_rate
    every = out["all"]
    judged = every["flags"] - every["unreviewed"]
    rate = poisson_rate(every["false"], hours / 3600 if judged or not every["flags"] else 0)      # no verdict at all means not known, and not zero
    if rate["rate"] is not None:             # what it would be if every flag nobody judged turned out false
        rate["if_unjudged_false"] = round((every["false"] + every["unreviewed"]) / (hours / 3600), 2)
    return dict(hours=round(hours / 3600, 2), kinds=out, false_per_hour=rate)
