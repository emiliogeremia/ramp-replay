"""Runs detection, tracking and every rule for one camera."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from .detect import PERSON, detect, video_info
from .events import find_proximity, find_tows, find_turnarounds, find_zone_alerts
from .fod import find_fod
from .track import Perspective, build_tracks


@dataclass
class Analysis:
    key: str
    camera: dict
    info: dict
    tracks: list
    turnarounds: list
    incidents: list
    perspective: Perspective
    tows: list

    @property
    def fps(self):
        return self.info["fps"]


def load_config(path):
    return yaml.safe_load(Path(path).read_text())


def analyse(key, cfg, root):
    cam = cfg["cameras"][key]
    video = Path(root) / cam["video"]
    info = video_info(video)
    fps, total = info["fps"], info["frames"]
    raw = detect(video, cfg["detection"], root)
    persp = Perspective(cam["perspective"])
    tcfg = cfg["tracking"]
    tracks = build_tracks(raw, tcfg, cam.get("ignore", []), persp, fps, (info["height"], info["width"]))
    moving = tcfg["moving_speed"]
    geo = cfg["geometry"]
    sure = cfg["turnaround"]["person_confidence"]
    people = [[r[:4] for r in rows if r[5] == PERSON and r[4] >= sure] for rows in raw]
    turns = find_turnarounds(tracks, people, cam["zones"], cfg["turnaround"], geo, persp, fps, moving, total)
    tows = find_tows(tracks, turns, cfg["turnaround"], geo, persp, fps)
    incidents = find_proximity(tracks, tows, cfg["proximity"], geo, persp, fps, moving)
    incidents += find_zone_alerts(tracks, tows, cam["zones"], turns, cfg["zones"], fps, moving, total)
    incidents += find_fod(video, raw, tracks, cam.get("fod_areas", []), cfg["fod"], persp, fps)
    incidents.sort(key=lambda i: (i.start, i.kind))
    return Analysis(key, cam, info, tracks, turns, incidents, persp, tows)
