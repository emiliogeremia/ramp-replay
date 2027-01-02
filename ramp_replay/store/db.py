"""SQLite storage. One file, survives restarts, and every change by a person goes in a chained audit log."""
from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from .schema import MIGRATIONS


class StoreError(ValueError):
    pass


def _audit_hash(previous, at, who, action, target, detail):
    return hashlib.sha256(json.dumps([previous, round(at, 6), who, action, target, detail]).encode()).hexdigest()


class Store:
    def __init__(self, path):
        self.path, self._local = str(path), threading.local()
        if self.path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._shared = self._connect() if self.path == ":memory:" else None
        self._lock = threading.RLock()
        self.migrate()

    def _connect(self):
        c = sqlite3.connect(self.path, timeout=20, check_same_thread=False, isolation_level=None)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys=ON")
        if self.path != ":memory:":
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=NORMAL")
        return c

    @property
    def db(self):
        if self._shared:
            return self._shared
        if not hasattr(self._local, "c"):
            self._local.c = self._connect()
        return self._local.c

    def close(self):
        c = self._shared or getattr(self._local, "c", None)
        if c:
            c.close()
            self._local = threading.local()

    def migrate(self):
        have = self.db.execute("PRAGMA user_version").fetchone()[0]
        if have > len(MIGRATIONS):
            raise StoreError(f"this database was written by a newer version (layout {have}, this program knows {len(MIGRATIONS)})")
        for n in range(have, len(MIGRATIONS)):
            self.db.executescript(f"BEGIN; {MIGRATIONS[n]} PRAGMA user_version={n + 1}; COMMIT;")

    @contextmanager
    def write(self):
        """One transaction. Nested use joins the outer one."""
        with self._lock:
            if self.db.in_transaction:
                yield self.db
                return
            self.db.execute("BEGIN IMMEDIATE")
            try:
                yield self.db
            except BaseException:
                self.db.execute("ROLLBACK")
                raise
            self.db.execute("COMMIT")

    def rows(self, sql, *args):
        return [dict(r) for r in self.db.execute(sql, args)]

    def row(self, sql, *args):
        r = self.db.execute(sql, args).fetchone()
        return dict(r) if r else None

    def value(self, sql, *args):
        r = self.db.execute(sql, args).fetchone()
        return r[0] if r else None

    def insert(self, table, **values):
        cols = ",".join(values)
        with self.write() as db:
            return db.execute(f"INSERT INTO {table} ({cols}) VALUES ({','.join('?' * len(values))})", tuple(values.values())).lastrowid

    # ------------------------------------------------------------ audit
    def audit(self, who, action, target="", detail=""):
        with self.write() as db:
            last = db.execute("SELECT hash FROM audit ORDER BY id DESC LIMIT 1").fetchone()
            previous, at = last[0] if last else "start", time.time()
            detail = detail if isinstance(detail, str) else json.dumps(detail, sort_keys=True)
            db.execute("INSERT INTO audit (at, who, action, target, detail, previous, hash) VALUES (?,?,?,?,?,?,?)",
                       (at, who, action, str(target), detail, previous, _audit_hash(previous, at, who, action, str(target), detail)))

    def verify_audit(self):
        """(ok, entries checked, message). Shows an edited, removed or reordered entry, but not one cut from the very end."""
        previous, n = "start", 0
        for r in self.db.execute("SELECT * FROM audit ORDER BY id"):
            n += 1
            if r["previous"] != previous or r["hash"] != _audit_hash(previous, r["at"], r["who"], r["action"], r["target"], r["detail"]):
                return False, n, f"entry {r['id']} does not fit the one before it"
            previous = r["hash"]
        return True, n, "every entry fits the one before it"

    # ------------------------------------------------------------ incidents
    def act(self, incident, who, action, detail=""):
        """Acknowledge, assign, resolve, reopen or note. Everything is logged."""
        moves = dict(acknowledge="acknowledged", assign="assigned", resolve="resolved", reopen="new")
        if action not in (*moves, "note"):
            raise StoreError(f"unknown action {action!r}")
        detail = (detail or "").strip()
        if action in ("assign", "note") and not detail:
            raise StoreError("say who it is assigned to" if action == "assign" else "the note is empty")
        with self.write() as db:
            if not db.execute("SELECT 1 FROM incidents WHERE id=?", (incident,)).fetchone():
                raise StoreError(f"no incident {incident}")
            if action in moves:
                db.execute("UPDATE incidents SET status=?, assignee=CASE WHEN ?='assign' THEN ? WHEN ?='reopen' THEN NULL ELSE assignee END WHERE id=?", (moves[action], action, detail, action, incident))
            db.execute("INSERT INTO incident_log (incident, at, who, action, detail) VALUES (?,?,?,?,?)", (incident, time.time(), who, action, detail))
            self.audit(who, f"incident.{action}", incident, detail)

    def verdict(self, incident, who, verdict, reason=""):
        if verdict not in ("real", "false", "expected"):
            raise StoreError("a verdict is real, false or expected")
        with self.write() as db:
            if not db.execute("SELECT 1 FROM incidents WHERE id=?", (incident,)).fetchone():
                raise StoreError(f"no incident {incident}")
            db.execute("INSERT INTO verdicts (incident, verdict, reason, who, at) VALUES (?,?,?,?,?)", (incident, verdict, reason.strip(), who, time.time()))
            db.execute("INSERT INTO incident_log (incident, at, who, action, detail) VALUES (?,?,?,?,?)", (incident, time.time(), who, f"verdict: {verdict}", reason.strip()))
            self.audit(who, "incident.verdict", incident, verdict)

    LATEST = "(SELECT v.verdict FROM verdicts v WHERE v.incident=i.id ORDER BY v.id DESC LIMIT 1)"

    def incidents(self, where="1=1", args=(), order="i.start DESC", limit=200, offset=0):
        rows = self.rows(f"""SELECT i.*, {self.LATEST} AS verdict, s.camera, s.title AS camera_title, s.timebase, s.zone AS tz, s.provenance, s.calibrated, s.started AS session_start
                             FROM incidents i JOIN sessions s ON s.id=i.session WHERE {where} ORDER BY {order} LIMIT ? OFFSET ?""", *args, limit, offset)
        for r in rows:
            r["tracks"], r["boxes"] = json.loads(r["tracks"]), json.loads(r["boxes"])
        return rows

    def incident(self, incident):
        found = self.incidents("i.id=?", (incident,))
        if not found:
            raise StoreError(f"no incident {incident}")
        one = found[0]
        one["log"] = self.rows("SELECT at, who, action, detail FROM incident_log WHERE incident=? ORDER BY id", incident)
        one["verdicts"] = self.rows("SELECT verdict, reason, who, at FROM verdicts WHERE incident=? ORDER BY id", incident)
        marks = ",".join("?" * len(one["tracks"])) or "NULL"
        one["objects"] = self.rows(f"SELECT * FROM tracks WHERE session=? AND number IN ({marks})", one["session"], *one["tracks"])
        return one

    # ------------------------------------------------------------ settings and retention
    def setting(self, key, default=None):
        v = self.value("SELECT value FROM settings WHERE key=?", key)
        return default if v is None else json.loads(v)

    def set_setting(self, key, value, who="system"):
        with self.write() as db:
            db.execute("INSERT INTO settings (key, value) VALUES (?,?) ON CONFLICT (key) DO UPDATE SET value=excluded.value", (key, json.dumps(value)))
            self.audit(who, "setting", key, value)

    def close_cut_off(self, now=None):
        """Live recordings that a crash or a power cut left open end at their last sign of life. One that is still being written stays open."""
        out = []
        for s in self.rows("SELECT id, started, stats FROM sessions WHERE provenance='live' AND ended IS NULL"):
            last = s["started"] + json.loads(s["stats"] or "{}").get("seconds", 0)
            if last < (now or time.time()) - 180:
                with self.write() as db:
                    db.execute("UPDATE sessions SET ended=?, stats=? WHERE id=?", (last, json.dumps(dict(seconds=last - s["started"], cut_off=True)), s["id"]))
                    self.audit("system", "session.cut_off", str(s["id"]))
                out.append(s["id"])
        return out

    def purge(self, days, media_root, who="system", now=None, dry_run=False):
        """Delete sessions recorded more than `days` ago, with their pictures. Judged by when they were stored."""
        if days < 1:
            raise StoreError("keep at least 1 day")
        old = self.rows("SELECT id, camera, started, media FROM sessions s WHERE created < ? AND (ended IS NOT NULL OR EXISTS (SELECT 1 FROM sessions n WHERE n.camera=s.camera AND n.id > s.id))", (now or time.time()) - days * 86400)
        if dry_run or not old:
            return [s["id"] for s in old]
        root, files = Path(media_root).resolve(), []
        for s in old:
            files += [f for r in self.rows("SELECT shot, crop FROM incidents WHERE session=?", s["id"]) for f in (r["shot"], r["crop"]) if f] + ([s["media"]] if s["media"] else [])
        with self.write() as db:
            db.executemany("DELETE FROM sessions WHERE id=?", [(s["id"],) for s in old])
            self.audit(who, "retention.purge", ",".join(str(s["id"]) for s in old), f"older than {days} days, {len(files)} files")
        for f in files:                       # only ever inside the media folder
            path = (root / f).resolve()
            if path.is_relative_to(root) and path.is_file():
                path.unlink()
        for s in old:                         # and whatever a crash left behind that no row mentions
            shutil.rmtree(root / f"session-{int(s['id'])}", ignore_errors=True)
        return [s["id"] for s in old]
