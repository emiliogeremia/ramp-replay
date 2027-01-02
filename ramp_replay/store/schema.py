"""The database layout. Each entry in MIGRATIONS is applied once, in order, and never edited afterwards.

Times are REAL. In a session whose timebase is "clock" they are epoch seconds. In a "video" session
they are seconds of video, and nothing may compare them with the clock.
"""
MIGRATIONS = [
    """
CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE sessions (
  id INTEGER PRIMARY KEY, camera TEXT NOT NULL, title TEXT NOT NULL, started REAL NOT NULL, ended REAL, created REAL NOT NULL,
  timebase TEXT NOT NULL CHECK (timebase IN ('clock','video')), zone TEXT NOT NULL DEFAULT 'UTC',
  provenance TEXT NOT NULL CHECK (provenance IN ('live','recorded','simulated')), detector TEXT NOT NULL,
  calibrated INTEGER NOT NULL, calibration TEXT, config TEXT NOT NULL, media TEXT, stats TEXT);
CREATE INDEX sessions_time ON sessions (camera, started);
CREATE TABLE tracks (
  id INTEGER PRIMARY KEY, session INTEGER NOT NULL REFERENCES sessions ON DELETE CASCADE, number INTEGER NOT NULL, cls TEXT NOT NULL,
  first REAL NOT NULL, last REAL NOT NULL, label TEXT, hex TEXT, type TEXT, identity_confidence REAL, identity_note TEXT, UNIQUE (session, number));
CREATE TABLE points (
  track INTEGER NOT NULL REFERENCES tracks ON DELETE CASCADE, t REAL NOT NULL, x REAL, y REAL, sigma REAL, vx REAL, vy REAL, heading REAL, moving INTEGER NOT NULL,
  engine INTEGER NOT NULL DEFAULT 0, x0 REAL, y0 REAL, x1 REAL, y1 REAL, length REAL, width REAL, PRIMARY KEY (track, t)) WITHOUT ROWID;
CREATE TABLE facts (
  id INTEGER PRIMARY KEY, session INTEGER NOT NULL REFERENCES sessions ON DELETE CASCADE, kind TEXT NOT NULL, track INTEGER REFERENCES tracks ON DELETE CASCADE,
  cls TEXT, zone TEXT, other INTEGER REFERENCES tracks ON DELETE CASCADE, start REAL NOT NULL, end REAL NOT NULL, confidence REAL, source TEXT, value REAL);
CREATE INDEX facts_kind ON facts (session, kind, start);
CREATE INDEX facts_time ON facts (kind, start, end);
CREATE TABLE incidents (
  id INTEGER PRIMARY KEY, session INTEGER NOT NULL REFERENCES sessions ON DELETE CASCADE, kind TEXT NOT NULL, title TEXT NOT NULL, severity TEXT NOT NULL,
  start REAL NOT NULL, end REAL, key_time REAL NOT NULL, zone TEXT, x REAL, y REAL, measured INTEGER NOT NULL, distance REAL, sigma REAL, threshold REAL, value REAL, chance REAL,
  tracks TEXT NOT NULL, boxes TEXT NOT NULL, note TEXT, shot TEXT, crop TEXT, status TEXT NOT NULL DEFAULT 'new' CHECK (status IN ('new','acknowledged','assigned','resolved')),
  assignee TEXT, priority REAL);
CREATE INDEX incidents_time ON incidents (session, start);
CREATE INDEX incidents_status ON incidents (status, start);
CREATE TABLE verdicts (
  id INTEGER PRIMARY KEY, incident INTEGER NOT NULL REFERENCES incidents ON DELETE CASCADE, verdict TEXT NOT NULL CHECK (verdict IN ('real','false','expected')),
  reason TEXT, who TEXT NOT NULL, at REAL NOT NULL);
CREATE TABLE incident_log (id INTEGER PRIMARY KEY, incident INTEGER NOT NULL REFERENCES incidents ON DELETE CASCADE, at REAL NOT NULL, who TEXT NOT NULL, action TEXT NOT NULL, detail TEXT);
CREATE TABLE turns (
  id INTEGER PRIMARY KEY, session INTEGER NOT NULL REFERENCES sessions ON DELETE CASCADE, stand TEXT NOT NULL, track INTEGER REFERENCES tracks ON DELETE SET NULL,
  began REAL NOT NULL, ended REAL, state TEXT NOT NULL, partial INTEGER NOT NULL, idle TEXT NOT NULL DEFAULT '[]');
CREATE TABLE milestones (
  turn INTEGER NOT NULL REFERENCES turns ON DELETE CASCADE, name TEXT NOT NULL, t REAL NOT NULL, source TEXT NOT NULL, confidence REAL NOT NULL, who TEXT, PRIMARY KEY (turn, name));
CREATE TABLE adsb_only (
  id INTEGER PRIMARY KEY, session INTEGER NOT NULL REFERENCES sessions ON DELETE CASCADE, hex TEXT NOT NULL, flight TEXT, type TEXT, first REAL NOT NULL, last REAL NOT NULL, note TEXT, UNIQUE (session, hex, flight));
CREATE TABLE users (name TEXT PRIMARY KEY, role TEXT NOT NULL CHECK (role IN ('viewer','operator','admin')), salt BLOB NOT NULL, hash BLOB NOT NULL, created REAL NOT NULL, disabled INTEGER NOT NULL DEFAULT 0);
CREATE TABLE logins (token TEXT PRIMARY KEY, name TEXT NOT NULL REFERENCES users ON DELETE CASCADE, expires REAL NOT NULL);
CREATE TABLE audit (id INTEGER PRIMARY KEY, at REAL NOT NULL, who TEXT NOT NULL, action TEXT NOT NULL, target TEXT, detail TEXT, previous TEXT NOT NULL, hash TEXT NOT NULL);
""",
    """
CREATE TABLE checks (
  id INTEGER PRIMARY KEY, session INTEGER NOT NULL REFERENCES sessions ON DELETE CASCADE, start REAL NOT NULL, end REAL NOT NULL, stratum TEXT NOT NULL, population_s REAL NOT NULL,
  result TEXT CHECK (result IN ('clear','missed','unsure')), missed_kind TEXT, missed_count INTEGER, who TEXT, at REAL);
CREATE TABLE blind_maps (id INTEGER PRIMARY KEY, session INTEGER NOT NULL REFERENCES sessions ON DELETE CASCADE, t REAL NOT NULL, result TEXT NOT NULL);
CREATE TABLE exports (id INTEGER PRIMARY KEY, at REAL NOT NULL, who TEXT NOT NULL, kind TEXT NOT NULL, path TEXT NOT NULL);
""",
]
