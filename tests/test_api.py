"""The web service as the dashboard uses it, over a real recorded shift."""
import csv
import json
import time
import zipfile
from io import BytesIO

import pytest
from fastapi.testclient import TestClient

from ramp_replay.api.app import create_app

HEAD = {"X-Ramp-Replay": "1"}
PASSWORD = "correct horse battery"


@pytest.fixture
def app(filled):
    site, store, tmp = filled
    store.db.execute("UPDATE sessions SET created=?", (time.time(),))
    a = create_app(site, store, tmp / "media", tmp / "labels")
    for name in ("viewer", "operator", "admin"):
        a.state.auth.add(f"{name}-1", PASSWORD, name)
    return a


@pytest.fixture
def sign_in(app):
    def go(role):
        c = TestClient(app, headers=HEAD)
        assert c.post("/api/login", json=dict(name=f"{role}-1", password=PASSWORD)).status_code == 200
        return c
    return go


def first(client, **query):
    return client.get("/api/incidents", params=query).json()["rows"][0]


# ---- who may do what
def test_nothing_is_readable_without_signing_in(app):
    c, open_to_all = TestClient(app, headers=HEAD), {"/api/me", "/api/health", "/api/login", "/api/logout"}
    for r in app.openapi()["paths"].items():
        path, methods = r
        for m in methods:
            if path not in open_to_all:
                url = path.replace("{day}", "2026-12-01").replace("{path}", "x").replace("{key}", "sample-ramp").replace("{name}", "x")
                for p in ("session", "incident", "turn", "check"):
                    url = url.replace("{" + p + "}", "1")
                assert c.request(m, url, json={}).status_code == 401, (m, path)


def test_roles(sign_in):
    viewer, operator, admin = sign_in("viewer"), sign_in("operator"), sign_in("admin")
    i = first(viewer)["id"]
    assert viewer.post(f"/api/incidents/{i}/action", json=dict(action="acknowledge")).status_code == 403
    assert operator.post(f"/api/incidents/{i}/action", json=dict(action="acknowledge")).status_code == 200
    for c, code in ((viewer, 403), (operator, 403), (admin, 200)):
        assert c.put("/api/settings/retention", json=dict(days=30)).status_code == code
        assert c.get("/api/users").status_code == code and c.get("/api/audit").status_code == code


def test_another_website_cannot_make_changes(app, sign_in):
    c = sign_in("operator")
    del c.headers["X-Ramp-Replay"]
    assert c.post("/api/incidents/1/action", json=dict(action="resolve")).status_code == 403


def test_password_guessing_is_slowed_down(app):
    c = TestClient(app, headers=HEAD)
    for _ in range(5):
        assert c.post("/api/login", json=dict(name="admin-1", password="wrong password")).status_code == 400
    r = c.post("/api/login", json=dict(name="admin-1", password=PASSWORD))
    assert r.status_code == 400 and "wait" in r.json()["error"].lower()


def test_the_printed_link_works_once(app):
    key = app.state.auth.link()
    c = TestClient(app, headers=HEAD)
    assert c.post("/api/login", json=dict(key=key)).json()["role"] == "admin"
    assert c.post("/api/login", json=dict(key=key)).status_code == 400


def test_a_copied_database_holds_no_usable_session(app, sign_in):
    c = sign_in("admin")
    token = c.cookies["ramp_session"]
    assert token not in json.dumps(app.state.store.rows("SELECT token FROM logins"))


def test_last_admin_cannot_be_shut_out(sign_in):
    c = sign_in("admin")
    c.patch("/api/users/admin", json=dict(disabled=True))
    assert c.patch("/api/users/admin-1", json=dict(role="viewer")).status_code == 400


# ---- the queue
def test_work_a_flag_from_start_to_finish(sign_in, app):
    c = sign_in("operator")
    i = first(c)["id"]
    c.post(f"/api/incidents/{i}/action", json=dict(action="reopen"))
    for body, status in ((dict(action="acknowledge"), "acknowledged"), (dict(action="assign", detail="Lee"), "assigned"), (dict(action="resolve"), "resolved")):
        assert c.post(f"/api/incidents/{i}/action", json=body).json()["status"] == status
    before = len(app.state.store.rows("SELECT 1 FROM verdicts"))
    assert c.post(f"/api/incidents/{i}/verdict", json=dict(verdict="false", reason="shadow")).json()["verdict"] == "false"
    assert len(app.state.store.rows("SELECT 1 FROM verdicts")) == before + 1
    log = app.state.store.rows("SELECT who, action FROM audit ORDER BY id DESC LIMIT 4")
    assert dict(who="operator-1", action="incident.verdict") in log and app.state.store.verify_audit()[0]


def test_a_verdict_changes_the_false_alarm_rate(sign_in):
    c = sign_in("operator")
    i = next(r for r in c.get("/api/incidents", params=dict(verdict="real")).json()["rows"])["id"]
    before = c.get("/api/accuracy").json()["false_alarms"]
    c.post(f"/api/incidents/{i}/verdict", json=dict(verdict="false"))
    after = c.get("/api/accuracy").json()["false_alarms"]
    assert after["kinds"]["all"]["false"] == before["kinds"]["all"]["false"] + 1 and after["false_per_hour"]["rate"] > before["false_per_hour"]["rate"]


@pytest.mark.parametrize("url,body", [("/api/incidents/1/action", dict(action="explode")), ("/api/incidents/1/verdict", dict(verdict="maybe"))])
def test_bad_input_is_refused(sign_in, url, body):
    assert sign_in("operator").post(url, json=body).status_code == 422


def test_missing_things_are_404(sign_in):
    c = sign_in("viewer")
    for url in ("/api/incidents/99999", "/api/sessions/99999", "/api/shift/2001-01-01", "/media/../ramp.db", "/media/%2e%2e/ramp.db", "/api/calibration/nope"):
        assert c.get(url).status_code == 404, url


def test_csv_cannot_run_formulas(sign_in, app):
    c = sign_in("operator")
    i = first(c)["id"]
    with app.state.store.write() as db:
        db.execute("UPDATE incidents SET title='=HYPERLINK(1)' WHERE id=?", (i,))
    text = c.get("/api/incidents.csv").text
    row = next(csv.DictReader(text.splitlines()))
    assert row["notice"].startswith("Shadow mode") and "'" not in row["assignee"] + row["verdict"]
    assert "'=HYPERLINK(1)" in text and "\n=HYPER" not in text and ",=HYPER" not in text


def test_labels_export_without_pictures_is_an_empty_but_valid_zip(sign_in):
    r = sign_in("operator").post("/api/labels.zip")
    assert r.status_code == 200 and zipfile.ZipFile(BytesIO(r.content)).testzip() is None


# ---- turnarounds, memory, rules
def test_shift_and_manual_milestone(sign_in, app):
    c = sign_in("operator")
    day = c.get("/api/days").json()[-1]["day"]
    s = c.get(f"/api/shift/{day}").json()
    assert s["hours"] > 0 and "false_per_hour" in s["false_alarms"]
    u = app.state.store.row("SELECT u.*, s.started, s.ended AS e FROM turns u JOIN sessions s ON s.id=u.session LIMIT 1")
    r = c.post(f"/api/turns/{u['id']}/milestones", json=dict(name="first_vehicle", at=u["began"] + 5)).json()
    m = next(m for m in r["milestones"] if m["name"] == "first_vehicle")
    assert m["source"] == "manual" and m["who"] == "operator-1"
    assert c.post(f"/api/turns/{u['id']}/milestones", json=dict(name="first_vehicle", at=u["e"] + 999)).status_code == 400
    page = c.get(f"/api/shift/{day}/report.html").text
    assert "Shadow mode" in page and "<script" not in page
    assert "No flag does not mean that nothing happened" in page and len(s["gaps"]) == 4


def test_ask_backtest_scene_and_trends(sign_in):
    c = sign_in("operator")
    assert c.get("/api/ask", params=dict(q="How many wrong zone alerts?")).json()["ok"]
    assert not c.get("/api/ask", params=dict(q="Who is the driver?")).json()["ok"]
    assert "zone" in c.post("/api/backtest", json={"zone": {"hold": 5}}).json()["rules"]
    assert c.post("/api/backtest", json={"zone": {"colour": 5}}).status_code == 400
    s = c.get("/api/sessions").json()[0]
    scene = c.get(f"/api/sessions/{s['id']}/scene", params=dict(start=s["started"], end=s["started"] + 300)).json()
    assert all(isinstance(i["tracks"], list) for i in c.get(f"/api/sessions/{s['id']}").json()["incidents"])        # replay turns these red
    assert scene["tracks"] and c.get(f"/api/sessions/{s['id']}/scene", params=dict(start=0, end=99999)).status_code == 400
    assert c.get("/api/trends").status_code == 200 and isinstance(c.get("/api/hot-spots").json(), list)


def test_quiet_minute_checks(sign_in):
    c = sign_in("operator")
    s = c.get("/api/sessions").json()[0]["id"]
    made = c.post("/api/checks/draw", json=dict(session=s, n=4)).json()["made"]
    assert c.post(f"/api/checks/{made[0]}", json=dict(result="missed", kind="speed")).json()["found"] == 1


def test_calibration_desk(sign_in, filled):
    c, site = sign_in("admin"), filled[0]
    now = c.get("/api/calibration/sample-ramp").json()
    points = [dict(image=p["image"], ground=p["ground"]) for p in now["points"]]
    good = c.post("/api/calibration/sample-ramp/try", json=dict(points=points)).json()
    points[2]["ground"][0] += 3                                        # a typing mistake
    bad = c.post("/api/calibration/sample-ramp/try", json=dict(points=points)).json()
    assert bad["quality"]["leave_one_out_rms_m"] > 5 * good["quality"]["leave_one_out_rms_m"] and good["verdict"] != bad["verdict"]
    assert c.post("/api/calibration/sample-ramp/try", json=dict(points=points[:3])).status_code == 400


def test_old_recordings_are_deleted_by_the_retention_setting(sign_in, app):
    c = sign_in("admin")
    app.state.store.db.execute("UPDATE sessions SET created=created-10*86400 WHERE id=1")
    assert c.put("/api/settings/retention", json=dict(days=5)).json()["would_delete"] == 1
    assert c.post("/api/settings/purge").json()["deleted"] == 1 and len(c.get("/api/sessions").json()) == 1


def test_the_dashboard_is_served_with_a_strict_policy(app):
    r = TestClient(app).get("/")
    assert r.status_code == 200 and "default-src 'self'" in r.headers["content-security-policy"] and "http" not in r.text.split("</head>")[0].replace("http-equiv", "")


def test_a_missed_target_comes_with_what_the_record_shows(sign_in, app):
    """Once crashed the shift page: only a late turnaround reached the code that looks for a cause."""
    c, db = sign_in("operator"), app.state.store.db
    u = app.state.store.row("SELECT u.id, u.session FROM turns u JOIN milestones m ON m.turn=u.id WHERE m.name='stopped' LIMIT 1")
    cfg = json.loads(app.state.store.value("SELECT config FROM sessions WHERE id=?", u["session"]))
    cfg["targets"] = [dict(name="Stopped to first person", start="stopped", end="first_person", target=0)]
    db.execute("UPDATE sessions SET config=? WHERE id=?", (json.dumps(cfg), u["session"]))
    late = [g for t in c.get("/api/turns", params=dict(session=u["session"])).json() for g in t["targets"] if g["state"] == "late"]
    assert late and all(g["cause"] for g in late)
    found = [b for d in c.get("/api/days").json() for b in c.get(f"/api/shift/{d['day']}").json()["breaches"]]
    assert found and all(b["cause"] for b in found)
