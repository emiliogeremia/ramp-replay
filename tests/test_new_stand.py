"""The first-day runbook, step by step, on the template site file."""
import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ramp_replay.api.app import create_app
from ramp_replay.cli import main
from ramp_replay.core.config import ConfigError, load_site
from ramp_replay.store import Store

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def fresh(tmp_path):
    """A project folder with the template and no calibration yet."""
    (tmp_path / "config").mkdir()
    (tmp_path / "samples").symlink_to(ROOT / "samples")
    shutil.copy(ROOT / "config/new-stand.yaml", tmp_path / "config/my-site.yaml")
    return tmp_path


def points():
    return json.loads((ROOT / "config/calibration/sample-ramp.json").read_text())["points"]


def test_a_new_camera_waits_for_its_points_and_then_runs(fresh):
    path = fresh / "config/my-site.yaml"
    site, store = load_site(path), Store(fresh / "ramp.db")
    app = create_app(site, store, fresh / "media", fresh / "labels", fresh, ())
    web = TestClient(app, headers={"X-Ramp-Replay": "1"})
    assert web.post("/api/login", json={"key": app.state.auth.link()}).status_code == 200
    assert web.get("/api/overview").json()["cameras"][0]["ready"] is False
    refused = web.post("/api/cameras/stand-1/run")
    assert refused.status_code == 400 and "calibrate" in refused.text
    saved = web.put("/api/calibration/stand-1", json={"points": points(), "note": "taped"})
    assert saved.status_code == 200 and saved.json()["verdict"] == "good"
    assert web.get("/api/overview").json()["cameras"][0]["ready"] is True
    assert load_site(path)["cameras"]["stand-1"]["calibration"] == "config/calibration/stand-1.json"      # and after a restart


def test_the_same_from_the_command_line(fresh, capsys):
    site = ["--site", str(fresh / "config/my-site.yaml"), "--data", str(fresh / "data")]
    assert main([*site, "calibrate", "stand-1", "--still", str(fresh / "still.png")]) in (0, None) and (fresh / "still.png").exists()
    row = lambda p: ",".join(map(str, [*p["image"], *p["ground"]]))
    (fresh / "points.csv").write_text("px,py,x,y\n" + "\n".join(map(row, points()[:6])))
    (fresh / "test.csv").write_text("px,py,x,y\n" + "\n".join(map(row, points()[5:])))
    assert main([*site, "calibrate", "stand-1", "--points", str(fresh / "points.csv")]) in (0, None)
    assert main([*site, "calibrate", "stand-1", "--test", str(fresh / "test.csv")]) in (0, None)
    out = capsys.readouterr().out
    assert "Leaving each point out" in out and "middle error" in out and "used for the fit" in out


def test_pixel_zones_are_never_read_as_metres(fresh):
    p = fresh / "config/my-site.yaml"
    p.write_text(p.read_text().replace("    zones:\n", "    perspective: [[700, 42], [900, 98]]\n    zones:\n", 1))
    (fresh / "config/calibration").mkdir()
    shutil.copy(ROOT / "config/calibration/sample-ramp.json", fresh / "config/calibration/stand-1.json")
    assert load_site(p)["cameras"]["stand-1"]["calibration"] is None


def test_adsb_without_a_place_is_refused(fresh):
    p = fresh / "config/my-site.yaml"
    p.write_text(p.read_text().replace("    # adsb: {url: 'http://192.168.1.30/data/aircraft.json', lat: 28.0, lon: -80.0, bearing: 90}", "    adsb: {url: 'http://192.168.1.30/x'}"))
    with pytest.raises(ConfigError, match="lat and lon"):
        load_site(p)
