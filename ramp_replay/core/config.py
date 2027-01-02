"""Reads and checks the site file. A mistake stops the start with a sentence, not a stack trace."""
from __future__ import annotations

from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml

from ..rules.engine import DEFAULTS
from ..rules.turnaround import IDLE_S, MILESTONES, TARGETS
from ..tracking.tracker import CONFIG as TRACKER
from ..vision.fod import CONFIG as FOD

KINDS = ("stand", "taxilane", "road", "gear", "restricted")
WHEN = ("always", "stand_empty")


class ConfigError(ValueError):
    pass


def _need(ok, where, text):
    if not ok:
        raise ConfigError(f"{where}: {text}")


def _polygon(p, where):
    _need(isinstance(p, list) and len(p) >= 3 and all(isinstance(q, (list, tuple)) and len(q) == 2 and all(isinstance(v, (int, float)) for v in q) for q in p), where, "a polygon needs at least three [x, y] corners")
    return [[float(a), float(b)] for a, b in p]


def load_site(path):
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"no site file at {path}")
    try:
        raw = yaml.safe_load(path.read_text())
    except yaml.YAMLError as e:
        raise ConfigError(f"{path.name} is not valid YAML: {e}") from e
    _need(isinstance(raw, dict), path.name, "the file is empty")
    site = dict(name=str(raw.get("name") or "Unnamed site"), zone=raw.get("zone", "UTC"), root=path.resolve().parent.parent)
    try:
        ZoneInfo(site["zone"])
    except (ZoneInfoNotFoundError, ValueError) as e:
        raise ConfigError(f"zone: unknown time zone {site['zone']!r}") from e
    site["retention_days"] = int(raw.get("retention_days", 30))
    _need(site["retention_days"] >= 1, "retention_days", "keep at least 1 day")
    site["detector"] = {"model": "yolo11m.pt", "size": 1280, "per_second": 5, **(raw.get("detector") or {})}
    cameras = raw.get("cameras") or {}
    _need(cameras, "cameras", "add at least one camera")
    site["cameras"] = {k: _camera(k, v, site) for k, v in cameras.items()}
    return site


def _camera(key, cam, site):
    _need(isinstance(cam, dict) and cam.get("source") is not None, key, "needs a source, either a video file or a stream address")
    out = dict(key=key, title=str(cam.get("title", key)), source=str(cam["source"]), provenance=cam.get("provenance", "recorded"), timebase=cam.get("timebase") or {"kind": "video"})
    _need(out["provenance"] in ("live", "recorded", "simulated"), key, "provenance must be live, recorded or simulated")
    cal, usual = cam.get("calibration"), f"config/calibration/{key}.json"
    if not cal and not cam.get("perspective") and (site["root"] / usual).exists():
        cal = usual                         # saved from the calibration page
    out["calibration"] = str(cal) if cal else None
    if cal:
        _need((site["root"] / cal).exists(), key, f"calibration file {cal} is missing. Run: ./ramp calibrate {key}")
    out["perspective"] = cam.get("perspective")
    out["zones"] = []
    for n, z in enumerate(cam.get("zones") or []):
        where = f"{key} zone {z.get('name', n + 1)}"
        _need(z.get("kind") in KINDS, where, f"kind must be one of {', '.join(KINDS)}")
        rules = z.get("rules") or []
        for r in rules:
            _need(r.get("who") in ("person", "vehicle"), where, "a rule's who must be person or vehicle")
            _need(r.setdefault("when", "always") in WHEN, where, f"a rule's when must be one of {', '.join(WHEN)}")
            _need("{who}" in r.setdefault("message", "{who} in " + str(z["name"])), where, "the message needs {who} in it")
        out["zones"].append(dict(name=str(z["name"]), kind=z["kind"], polygon=_polygon(z.get("polygon"), where), rules=rules))
    names = [z["name"] for z in out["zones"]]
    _need(len(set(names)) == len(names), key, "two zones have the same name")
    out["watch"] = [_polygon(p, f"{key} watch area") for p in cam.get("watch") or []]
    out["ignore"] = [_polygon(p, f"{key} ignore area") for p in cam.get("ignore") or []]
    out["rules"] = cam.get("rules") or {}
    for name, values in out["rules"].items():
        _need(name in DEFAULTS, key, f"unknown rule {name!r}. Known rules: {', '.join(DEFAULTS)}")
        for option in values:
            _need(option in DEFAULTS[name], key, f"rule {name} has no option {option!r}")
    out["fod"] = cam.get("fod") or {}
    for option in out["fod"]:
        _need(option in FOD, key, f"fod has no option {option!r}")
    out["tracker"] = cam.get("tracker") or {}
    for option in out["tracker"]:
        _need(option in TRACKER, key, f"tracker has no option {option!r}")
    out["targets"] = cam.get("targets") or TARGETS
    for g in out["targets"]:
        _need(g.get("start") in MILESTONES and g.get("end") in MILESTONES and g.get("target", 0) > 0, key, f"target {g.get('name')!r} needs a start and end milestone and a time in seconds")
    out["idle_s"] = float(cam.get("idle_s", IDLE_S))
    out["adsb"], out["weather"] = cam.get("adsb"), cam.get("weather")
    if out["adsb"]:
        _need(("recording" in out["adsb"]) != ("url" in out["adsb"]), key, "adsb needs either a recording or the url of your own receiver")
        _need(all(k in out["adsb"] for k in ("lat", "lon")) and not out["perspective"], key, "adsb needs a calibrated camera and the lat and lon of pavement point 0, 0")
    return out


def ready(cam):
    """A camera waits here until its taped points are in. It is never run on a guess."""
    _need(cam["calibration"] or cam["perspective"], cam["key"], "calibrate this camera first, on the Calibration page or with ./ramp calibrate")


def resolve(site, name):
    """A path in the site file is relative to the project folder."""
    p = Path(name)
    return p if p.is_absolute() else site["root"] / p
