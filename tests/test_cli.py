"""Every command the README shows, run as a person would type it."""
import csv
import re
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def test_ask_answers_or_refuses(ramp):
    assert "Read as" in ramp("ask", "How many wrong zone alerts?")
    assert "cannot" in ramp("ask", "Who was driving the truck?", code=2).lower()


def test_reports_and_exports(ramp, tmp_path):
    assert "aircraft" in ramp("report").lower()
    ramp("report", "--html", tmp_path / "r.html")
    assert "Shadow mode" in (tmp_path / "r.html").read_text()
    ramp("export", "flags", tmp_path / "f.csv")
    assert len(list(csv.DictReader(open(tmp_path / "f.csv")))) > 1
    ramp("export", "labels", tmp_path / "l.zip")
    assert zipfile.is_zipfile(tmp_path / "l.zip")


def test_backtest_and_checks(ramp):
    assert "prop" in ramp("backtest", "prop.limit=5")
    ramp("backtest", "prop.colour=5", code=2)
    assert "window" in ramp("check", "--draw", 3).lower()


def test_pilot_sheet(ramp, tmp_path):
    ramp("pilot", "--template", tmp_path / "s.csv")
    assert (tmp_path / "s.csv").read_text().startswith("date,start,end,kind")
    ramp("pilot", tmp_path / "s.csv", code=2)                       # that day was not recorded, and it says so


def test_people_and_audit(ramp):
    ramp("user", "add", "lee", "--role", "operator", "--password-stdin", text="a long password\n")
    assert "lee" in ramp("user", "list") and "operator" in ramp("user", "list")
    ramp("user", "add", "kim", "--password-stdin", text="short\n", code=2)
    out = ramp("audit")
    assert "Intact" in out and "user" in out


def test_purge_only_deletes_when_told(ramp):
    assert "would be deleted" in ramp("purge", "--days", 1)


def test_calibrate_from_a_point_list(ramp, tmp_path):
    import json
    p = json.loads((ROOT / "config/calibration/sample-ramp.json").read_text())
    (tmp_path / "p.csv").write_text("px,py,x,y\n" + "\n".join(f"{q['image'][0]},{q['image'][1]},{q['ground'][0]},{q['ground'][1]}" for q in p["points"]))
    out = ramp("calibrate", "sample-ramp", "--points", tmp_path / "p.csv", "--dry-run")
    assert re.search(r"\d\.\d+ m", out)


def test_refuses_to_open_to_the_network_without_encryption(ramp):
    assert "HTTPS" in ramp("serve", "--host", "0.0.0.0", code=2)


def test_doctor(ramp):
    assert "ok" in ramp("doctor").lower()


def test_an_edited_audit_log_is_noticed(ramp):
    import sqlite3
    db = sqlite3.connect(ramp.data / "ramp.db")
    for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name='audit'").fetchall():
        db.execute(f"DROP TRIGGER {name}")
    db.execute("UPDATE audit SET detail='nothing to see' WHERE id=(SELECT MIN(id) FROM audit)")
    db.commit()
    assert "BROKEN" in ramp("audit", code=1) and "FIX" in ramp("doctor", code=1)
