"""Learns from verdicts which flags tend to be real, and uses that only to order the queue.

A plain logistic regression. It never hides or closes anything. It is switched off until there are
enough verdicts, and stays off if it cannot beat a simple guess on verdicts it has not seen.
"""
from __future__ import annotations


import numpy as np

KINDS = ("prop", "fod", "proximity", "person_moving_aircraft", "zone", "speed", "left_behind")
MIN_VERDICTS = 40


def features(i):
    length = (i["end"] or i["key_time"]) - i["start"]
    near = (i["distance"] or 0) / i["threshold"] if i["threshold"] and i["distance"] is not None else 0
    tall = max((b[3] - b[1] for b in i["boxes"]), default=0)
    return [float(i["kind"] == k) for k in KINDS] + [np.log1p(max(length, 0)) / 3, min(i["sigma"] or 0, 3), near, (i["chance"] if i["chance"] is not None else .5), np.log1p(tall) / 5, min((i["value"] or 0) / 10, 3), len(i["tracks"]) / 3]


def _fit(x, y, ridge=1.0, steps=40):
    x = np.column_stack([np.ones(len(x)), x])
    w = np.zeros(x.shape[1])
    r = np.eye(len(w)) * ridge
    r[0, 0] = 1e-6
    for _ in range(steps):
        p = 1 / (1 + np.exp(-x @ w))
        step = np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + r, x.T @ (y - p) - r @ w)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return w


def _guess(w, x):
    return 1 / (1 + np.exp(-(np.column_stack([np.ones(len(x)), x]) @ w)))


def train(store, seed=0):
    """Fit on all verdicts and test by leaving whole sessions out. Saves the result and returns its report."""
    rows = [i for i in store.incidents("1=1", (), "i.id", 100000) if i["verdict"] in ("real", "false")]
    report = dict(verdicts=len(rows), used=False, needed=MIN_VERDICTS)
    y = np.array([i["verdict"] == "real" for i in rows], float)
    if len(rows) < MIN_VERDICTS or min(y.sum(), len(y) - y.sum()) < 8:
        report["why"] = f"needs at least {MIN_VERDICTS} verdicts with 8 of each kind"
    else:
        x, groups = np.array([features(i) for i in rows]), np.array([i["session"] for i in rows])
        ids = np.random.default_rng(seed).permutation(np.unique(groups))
        folds = [np.isin(groups, f) for f in np.array_split(ids, min(5, len(ids)))]
        if len(ids) < 2:
            folds = [np.arange(len(rows)) % 5 == k for k in range(5)]
        p, base = np.zeros(len(y)), np.zeros(len(y))
        for test in folds:
            p[test], base[test] = _guess(_fit(x[~test], y[~test]), x[test]), y[~test].mean()
        order = p[y == 1][:, None] - p[y == 0][None]
        report.update(brier=round(float(((p - y) ** 2).mean()), 4), brier_guess=round(float(((base - y) ** 2).mean()), 4), auc=round(float((order > 0).mean() + .5 * (order == 0).mean()), 3))
        report["used"] = bool(report["brier"] < .97 * report["brier_guess"])
        report["why"] = "beats a simple guess on sessions it was not trained on" if report["used"] else "no better than a simple guess yet, so the queue stays in time order"
        if report["used"]:
            report["weights"] = _fit(x, y).tolist()
    store.set_setting("priority", report)
    apply(store)
    return report


def apply(store, session=None):
    """Write the chance of being real on incidents. Clears it when the model is off."""
    m = store.setting("priority") or {}
    rows = store.incidents("i.session=?" if session else "1=1", (session,) if session else (), "i.id", 100000)
    values = _guess(np.array(m["weights"]), np.array([features(i) for i in rows])) if m.get("used") and rows else [None] * len(rows)
    with store.write() as db:
        db.executemany("UPDATE incidents SET priority=? WHERE id=?", [(None if v is None else float(v), i["id"]) for v, i in zip(values, rows)])
