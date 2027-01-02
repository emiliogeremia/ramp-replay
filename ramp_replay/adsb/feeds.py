"""Reads ADS-B from a receiver the operator controls. Two common formats, no web services.

* readsb or dump1090 `aircraft.json`, one object per line when recorded, or polled live
* SBS-1 "BaseStation" text lines

Live polling only accepts an address on the local network. Flight-tracking sites are refused.
"""
from __future__ import annotations

import ipaddress
import json
import socket
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

STALE_S = 10.0


class FeedError(ValueError):
    pass


@dataclass
class Report:
    t: float                      # when the position was true, epoch seconds
    hex: str
    lat: float
    lon: float
    flight: str = ""
    reg: str = ""
    type: str = ""
    ground: bool = False
    altitude: float | None = None
    speed: float | None = None    # metres a second
    track: float | None = None    # degrees true
    nac_p: int | None = None
    anonymous: bool = False       # TIS-B, ADS-R or a made-up address


def from_json(obj):
    """Reports in one aircraft.json snapshot. Aircraft without a position are left out."""
    out, now = [], float(obj["now"])
    for a in obj.get("aircraft", []):
        if "lat" not in a or "lon" not in a or not a.get("hex"):
            continue
        address, alt = a["hex"].strip().upper(), a.get("alt_baro")
        gs = a.get("gs")
        out.append(Report(now - float(a.get("seen_pos", a.get("seen", 0))), address.lstrip("~"), float(a["lat"]), float(a["lon"]), (a.get("flight") or "").strip(), (a.get("r") or "").strip(),
                          (a.get("t") or "").strip(), alt == "ground", float(alt) if isinstance(alt, (int, float)) else None, gs * .514444 if isinstance(gs, (int, float)) else None,
                          a.get("track", a.get("true_heading")), a.get("nac_p"), address.startswith("~") or str(a.get("type", "")).startswith(("tisb", "adsr"))))
    return now, out


class SbsReader:
    """BaseStation lines spread one aircraft's facts over several messages, so keep the latest of each."""

    def __init__(self):
        self.known = {}

    def line(self, text):
        f = text.strip().split(",")
        if len(f) < 22 or f[0] != "MSG":
            return None
        k = self.known.setdefault(f[4].upper(), {})
        for name, i, cast in (("flight", 10, str.strip), ("altitude", 11, float), ("gs", 12, float), ("track", 13, float), ("ground", 21, lambda v: v.strip() in ("-1", "1"))):
            if f[i].strip():
                k[name] = cast(f[i])
        if not (f[14].strip() and f[15].strip()):
            return None
        t = datetime.strptime(f"{f[6]} {f[7][:12]}", "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp()
        return Report(t, f[4].upper(), float(f[14]), float(f[15]), k.get("flight", ""), ground=bool(k.get("ground")), altitude=k.get("altitude"), speed=k["gs"] * .514444 if "gs" in k else None, track=k.get("track"))


def read_recording(path):
    """All snapshots in a recording as [(time, [Report, ...]), ...], in time order."""
    path, out = Path(path), []
    with open(path) as f:
        first = f.readline()
        f.seek(0)
        if first.lstrip().startswith("{"):
            for n, line in enumerate(f, 1):
                if line.strip():
                    try:
                        out.append(from_json(json.loads(line)))
                    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
                        raise FeedError(f"{path.name} line {n} is not an aircraft.json snapshot: {e}") from e
        elif first.startswith(("MSG", "SEL", "AIR", "ID", "STA", "CLK")):
            sbs, groups = SbsReader(), {}
            for line in f:
                r = sbs.line(line)
                if r:
                    groups.setdefault(int(r.t), []).append(r)
            out = [(float(k + 1), v) for k, v in groups.items()]
        else:
            raise FeedError(f"{path.name}: expected aircraft.json lines or SBS-1 text")
    return sorted(out, key=lambda s: s[0])


class LiveFeed:
    def __init__(self, url, timeout=1.5):
        host = urlparse(url).hostname
        if urlparse(url).scheme not in ("http", "https") or not host:
            raise FeedError("the receiver address must be a web address such as http://192.168.1.20/data/aircraft.json")
        try:
            addresses = {ipaddress.ip_address(i[4][0].split("%")[0]) for i in socket.getaddrinfo(host, None)}
        except socket.gaierror as e:
            raise FeedError(f"cannot find the receiver {host}") from e
        if not all(a.is_private or a.is_loopback or a.is_link_local for a in addresses):
            raise FeedError("only a receiver on your own network is allowed, not a public website")
        self.url, self.timeout = url, timeout

    def read(self):
        with urllib.request.urlopen(self.url, timeout=self.timeout) as r:
            return from_json(json.load(r))
