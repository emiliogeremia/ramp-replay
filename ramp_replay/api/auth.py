"""Sign-in, roles and protection of changing requests. Everything stays in the local database.

Roles build on each other. A viewer reads, an operator also works the queue and gives verdicts, and
an admin also changes settings, users and calibration.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
import time

from ..store import StoreError

ROLES = ("viewer", "operator", "admin")
SESSION_S, LINK_S, TRIES, TRY_WINDOW_S = 12 * 3600, 900, 5, 300
COOKIE = "ramp_session"


def _hash(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)


def _digest(token):
    """Only a digest of a session token is stored, so a copy of the database does not sign anyone in."""
    return hashlib.sha256(token.encode()).hexdigest()


class Auth:
    def __init__(self, store):
        self.store, self.failed, self.links = store, {}, {}

    # ------------------------------------------------------------ people
    def add(self, name, password, role, who="system"):
        name = (name or "").strip()
        if not name or len(name) > 60 or not name.isprintable():
            raise StoreError("a name needs 1 to 60 plain characters")
        if role not in ROLES:
            raise StoreError(f"a role is one of {', '.join(ROLES)}")
        self._check_password(password)
        if self.store.row("SELECT 1 AS x FROM users WHERE name=?", name):
            raise StoreError(f"{name} already exists")
        salt = secrets.token_bytes(16)
        with self.store.write():
            self.store.insert("users", name=name, role=role, salt=salt, hash=_hash(password, salt), created=time.time())
            self.store.audit(who, "user.add", name, role)

    @staticmethod
    def _check_password(password):
        if not isinstance(password, str) or not 10 <= len(password) <= 200:
            raise StoreError("a password needs at least 10 characters")

    def set_password(self, name, password, who):
        self._check_password(password)
        salt = secrets.token_bytes(16)
        with self.store.write() as db:
            if not db.execute("UPDATE users SET salt=?, hash=? WHERE name=?", (salt, _hash(password, salt), name)).rowcount:
                raise StoreError(f"no user {name}")
            db.execute("DELETE FROM logins WHERE name=?", (name,))
            self.store.audit(who, "user.password", name)

    def change(self, name, who, role=None, disabled=None):
        with self.store.write() as db:
            u = self.store.row("SELECT * FROM users WHERE name=?", name)
            if not u:
                raise StoreError(f"no user {name}")
            role, disabled = role or u["role"], u["disabled"] if disabled is None else int(disabled)
            if role not in ROLES:
                raise StoreError(f"a role is one of {', '.join(ROLES)}")
            others = self.store.value("SELECT COUNT(*) FROM users WHERE role='admin' AND disabled=0 AND name!=?", name)
            if u["role"] == "admin" and not u["disabled"] and (role != "admin" or disabled) and not others:
                raise StoreError("this is the only admin, so it has to stay one")
            db.execute("UPDATE users SET role=?, disabled=? WHERE name=?", (role, disabled, name))
            if disabled:
                db.execute("DELETE FROM logins WHERE name=?", (name,))
            self.store.audit(who, "user.change", name, f"{role}{', disabled' if disabled else ''}")

    def people(self):
        return self.store.rows("SELECT name, role, created, disabled FROM users ORDER BY name")

    # ------------------------------------------------------------ signing in
    def login(self, name, password, now=None):
        now, key = now or time.time(), (name or "").strip().lower()
        recent = [t for t in self.failed.get(key, []) if now - t < TRY_WINDOW_S]
        if len(recent) >= TRIES:
            raise StoreError(f"too many tries. Wait {int((TRY_WINDOW_S - now + recent[0]) / 60) + 1} minutes")
        u = self.store.row("SELECT * FROM users WHERE name=? AND disabled=0", (name or "").strip())
        good = hmac.compare_digest(_hash(password or "", u["salt"] if u else b"no such user...."), u["hash"] if u else bytes(32))
        if not (u and good):
            self.failed[key] = recent + [now]
            self.store.audit("system", "login.failed", key[:60])
            raise StoreError("wrong name or password")
        self.failed.pop(key, None)
        return self._open(u["name"], now)

    def _open(self, name, now):
        token = secrets.token_urlsafe(32)
        with self.store.write() as db:
            db.execute("DELETE FROM logins WHERE expires < ?", (now,))
            self.store.insert("logins", token=_digest(token), name=name, expires=now + SESSION_S)
            self.store.audit(name, "login")
        return token

    def link(self, name="admin"):
        """A one-time sign-in key for the person who started the program on this computer."""
        if not self.store.row("SELECT 1 AS x FROM users WHERE name=?", name):
            self.add(name, secrets.token_urlsafe(24), "admin")
        key = secrets.token_urlsafe(18)
        self.links[_digest(key)] = (name, time.time() + LINK_S)
        return key

    def use_link(self, key):
        name, until = self.links.pop(_digest(key or ""), (None, 0))
        if not name or time.time() > until:
            raise StoreError("that sign-in link was already used or is too old. Start the program again for a new one")
        return self._open(name, time.time())

    def who(self, token):
        if not token:
            return None
        return self.store.row("SELECT u.name, u.role FROM logins l JOIN users u ON u.name=l.name WHERE l.token=? AND l.expires > ? AND u.disabled=0", _digest(token), time.time())

    def logout(self, token):
        with self.store.write() as db:
            db.execute("DELETE FROM logins WHERE token=?", (_digest(token or ""),))


def allowed(role, needed):
    return role in ROLES and ROLES.index(role) >= ROLES.index(needed)
