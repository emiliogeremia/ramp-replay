"""Simulated past shifts, so the memory has weeks to search before any real camera is connected.

There are no pictures here. Boxes come from the simulated world with misses and jitter added, and then
run through the same tracking, rules, turnarounds, facts and storage as a real camera. Every session is
stored as `simulated`, and reviews are signed "simulated reviewer".
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np

from ..store import Store
from ..core.timebase import Timebase
from ..pipeline import CameraRun
from ..vision.detect import SimulatedDetector
from .datasets import ZONE
from .truth import match, true_events
from .world import random_world


class SimulatedEngines:
    """Stands in for the beacon and propeller clues, late by a few seconds and wrong now and then."""

    def __init__(self, world, seed):
        self.world, self.rng, self.wrong = world, np.random.default_rng(seed), {}

    def look(self, *_):
        pass

    def state(self, tracks, t):
        planes, out = [(a, a.at(t)) for a in self.world.active(t) if a.kind == "aircraft"], {}
        for tr in tracks:
            if tr.cls != "aircraft" or tr.pos is None or not planes:
                continue
            a, s = min(planes, key=lambda p: np.hypot(p[1][0] - tr.pos[0], p[1][1] - tr.pos[1]))
            if tr.id not in self.wrong:
                self.wrong[tr.id] = self.rng.random() < .03
            live = a.running(t - 3) or any(x <= t - 3 < y for x, y in a.beacon)
            if np.hypot(s[0] - tr.pos[0], s[1] - tr.pos[1]) < 5 and live != self.wrong[tr.id]:
                out[tr.id] = "simulated engine clue"
        return out


def simulated_metars(start, hours, rng):
    """A few made-up hours of weather, sometimes wet."""
    lines, wet = ["# made up"], rng.random() < .35
    first = datetime.fromtimestamp(start, ZoneInfo("UTC")).replace(minute=53) - timedelta(hours=1)
    for h in range(int(hours) + 2):
        t, rain = first + timedelta(hours=h), wet and rng.random() < .6
        gust = f"G{rng.integers(20, 29)}" if rng.random() < .2 else ""
        lines.append(f"METAR XXXX {t:%d%H%M}Z {int(rng.integers(0, 36)) * 10:03d}{int(rng.integers(3, 17)):02d}{gust}KT {'4SM -RA BKN025' if rain else '10SM SCT040'} 25/19 A3001")
    return "\n".join(lines) + "\n"


def run_shift(site, cam, store, media, seed, start, hours=2.0, rate=2.5, review=.85, work=None):
    """One simulated shift. Returns (session id, flags, true events)."""
    world = random_world(seed, hours * 60, start, with_debris=False)
    rng = np.random.default_rng(seed + 9000)
    targets = [{**g, "target": 900} if g["end"] == "moved_off" else g for g in cam["targets"]]     # the sample is squeezed into eight minutes, these shifts are not
    cam = {**cam, "watch": [], "adsb": None, "weather": None, "targets": targets}
    if work:
        path = work / f"metar-{seed}.txt"
        path.write_text(simulated_metars(start, hours, rng))
        cam["weather"] = str(path)
    run = CameraRun(site, cam, store, media, SimulatedDetector(world, seed), timebase=Timebase("clock", start, site["zone"]), engines=SimulatedEngines(world, seed), save_video=False, provenance="simulated")
    for i, t in enumerate(np.arange(0, world.length, 1 / rate)):
        run.step(i, float(t), None)
    session = run.finish()
    _name_aircraft(store, session, world, start)
    truth = true_events(world, step=.4)
    rows = store.incidents("i.session=?", (session,), "i.start", 10000)
    flags = [dict(kind=r["kind"], t0=r["start"] - start, t1=(r["end"] or r["key_time"]) - start, x=r["x"], y=r["y"]) for r in rows]
    pairs, extra, missed = match(flags, truth)
    real = {n for n, _ in pairs} | {n for n, k in extra if k is not None}
    with store.write():
        for n, r in enumerate(rows):
            if rng.random() < review:
                store.verdict(r["id"], "simulated reviewer", "real" if n in real else "false", "checked against the simulated world")
                store.act(r["id"], "simulated reviewer", "resolve")
    return session, flags, truth, missed


def _name_aircraft(store, session, world, start):
    """Labels for aircraft that carry ADS-B in the simulated world, matched by true position."""
    with store.write() as db:
        for r in store.rows("SELECT id, first, last FROM tracks WHERE session=? AND cls='aircraft'", session):
            mid = store.row("SELECT t, x, y FROM points WHERE track=? AND x IS NOT NULL ORDER BY ABS(t-?) LIMIT 1", r["id"], (r["first"] + r["last"]) / 2)
            if not mid:
                continue
            for a in world.active(mid["t"] - start):
                s = a.at(mid["t"] - start)
                if a.adsb and a.kind == "aircraft" and np.hypot(s[0] - mid["x"], s[1] - mid["y"]) < 4:
                    db.execute("UPDATE tracks SET label=?, hex=?, type=?, identity_confidence=.9, identity_note='simulated ADS-B' WHERE id=?", (a.name, a.adsb["hex"], a.adsb["type"], r["id"]))


def _one(job):
    site, key, path, media, seed, start, hours, work = job
    store = Store(path)
    try:
        return run_shift(site, site["cameras"][key], store, media, seed, start, hours, work=work)
    finally:
        store.close()


def build_history(site, key, store, media, last_day, days=14, hours=2.0, progress=None, work=None, workers=3):
    """One shift a day for `days` days before `last_day` (a datetime). Returns what was flagged and what was true."""
    jobs, out = [], []
    for n in range(days):
        day = last_day - timedelta(days=days - n)
        start = day.replace(hour=int([8, 13, 10, 15][n % 4]), minute=0, second=0, microsecond=0, tzinfo=ZoneInfo(ZONE)).timestamp()
        jobs.append((site, key, store.path, media, 500 + n, start, hours, work))
    with ProcessPoolExecutor(min(workers, days)) as pool:
        for n, done in enumerate(pool.map(_one, jobs), 1):
            out.append(done)
            if progress:
                progress(n, days)
    return out
