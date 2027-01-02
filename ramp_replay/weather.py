"""Decodes METAR text into facts the memory can use, such as "it was raining from 14:53 to 15:53".

Reads a plain file of METARs the operator saved. It never fetches anything.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

WX = {"DZ": "drizzle", "RA": "rain", "SN": "snow", "SG": "snow grains", "PL": "ice pellets", "GR": "hail", "GS": "small hail", "UP": "unknown precipitation", "BR": "mist", "FG": "fog", "FU": "smoke",
      "HZ": "haze", "DU": "dust", "SA": "sand", "SQ": "squall", "FC": "funnel cloud", "VA": "volcanic ash"}
WET = {"drizzle", "rain", "snow", "snow grains", "ice pellets", "hail", "small hail", "unknown precipitation"}


@dataclass
class Metar:
    station: str
    time: float
    raw: str
    wind_dir: int | None = None
    wind_kt: int = 0
    gust_kt: int | None = None
    visibility_sm: float | None = None
    weather: list = field(default_factory=list)
    thunder: bool = False
    nearby_thunder: bool = False
    ceiling_ft: int | None = None
    temp_c: float | None = None
    dew_c: float | None = None
    altimeter: float | None = None

    def conditions(self):
        """Names the memory can search for."""
        out = set()
        if any(w in WET for w in self.weather):
            out.add("rain" if {"rain", "drizzle"} & set(self.weather) else "frozen precipitation")
        if self.thunder or self.nearby_thunder:
            out.add("thunderstorm")
        if max(self.gust_kt or 0, self.wind_kt) >= 20:
            out.add("strong wind")
        if (self.visibility_sm is not None and self.visibility_sm < 3) or (self.ceiling_ft is not None and self.ceiling_ft < 1000):
            out.add("low visibility")
        return out


def _visibility(text):
    less, text = text.startswith("M"), text.lstrip("MP")
    total = sum(float(p.split("/")[0]) / float(p.split("/")[1]) if "/" in p else float(p) for p in text.split())
    return total * (.99 if less else 1)


def parse(raw, near):
    """near: a datetime close to the report, needed because a METAR only gives the day of the month."""
    text = raw.strip().rstrip("=")
    body = re.split(r"\sRMK\b", text)[0]
    head = re.match(r"(?:(?:METAR|SPECI)\s+)?([A-Z][A-Z0-9]{3})\s+(\d{2})(\d{2})(\d{2})Z\s*", body)
    if not head:
        raise ValueError(f"not a METAR: {raw[:60]!r}")
    near, day = near.astimezone(timezone.utc), int(head[2])
    options = []
    for shift in (-1, 0, 1):
        month = (near.replace(day=15) + timedelta(days=30 * shift))
        try:
            options.append(datetime(month.year, month.month, day, int(head[3]), int(head[4]), tzinfo=timezone.utc))
        except ValueError:
            continue
    when = min(options, key=lambda d: abs(d - near))
    m, rest = Metar(head[1], when.timestamp(), text), body[head.end():]
    wind = re.search(r"\b(\d{3}|VRB)(\d{2,3})(?:G(\d{2,3}))?(KT|MPS)\b", rest)
    if wind:
        k = 1.94384 if wind[4] == "MPS" else 1
        m.wind_dir = None if wind[1] == "VRB" else int(wind[1])
        m.wind_kt, m.gust_kt = round(int(wind[2]) * k), round(int(wind[3]) * k) if wind[3] else None
    vis = re.search(r"(?<!\S)([MP]?\d+(?:\s\d/\d+)?|[MP]?\d/\d+)SM\b", rest)
    if vis:
        m.visibility_sm = round(_visibility(vis[1]), 2)
    elif re.search(r"(?<!\S)CAVOK(?!\S)", rest):
        m.visibility_sm = 6.2
    else:
        metres = re.search(r"(?<!\S)(\d{4})(?!\S)", rest)
        m.visibility_sm = round(int(metres[1]) / 1609.34, 2) if metres else None
    for token in rest.split():
        g = re.fullmatch(r"(\+|-|VC)?(MI|PR|BC|DR|BL|SH|TS|FZ)?((?:DZ|RA|SN|SG|PL|GR|GS|UP|BR|FG|FU|HZ|DU|SA|SQ|FC|VA)*)", token)
        if not g or not (g[2] or g[3]) or token in ("SH",):
            continue
        if g[2] == "TS":
            m.thunder, m.nearby_thunder = m.thunder or g[1] != "VC", m.nearby_thunder or g[1] == "VC"
        if g[1] != "VC":
            m.weather += [WX[g[3][i:i + 2]] for i in range(0, len(g[3]), 2)]
    ceilings = [int(h) * 100 for h in re.findall(r"\b(?:BKN|OVC|VV)(\d{3})", rest)]
    m.ceiling_ft = min(ceilings) if ceilings else None
    temp = re.search(r"(?<!\S)(M?\d{2})/(M?\d{2})?(?!\S)", rest)
    if temp:
        value = lambda s: float(s.replace("M", "-")) if s else None
        m.temp_c, m.dew_c = value(temp[1]), value(temp[2])
    alt = re.search(r"\b(A|Q)(\d{4})\b", rest)
    if alt:
        m.altimeter = int(alt[2]) / 100 if alt[1] == "A" else round(int(alt[2]) * .02953, 2)
    return m


def read_file(path, near):
    """Every METAR in a text file, in time order. Lines starting with # are skipped."""
    rows = [parse(line, near) for line in Path(path).read_text().splitlines() if line.strip() and not line.startswith("#")]
    return sorted(rows, key=lambda m: m.time)


def spans(metars, hold_s=3900):
    """[(condition, start, end, raw)]. A report holds until the next one, or just over an hour."""
    out, live = [], {}
    for m, after in zip(metars, metars[1:] + [None]):
        end = min(after.time if after else m.time + hold_s, m.time + hold_s)
        now = m.conditions()
        for c in now:
            if c in live and live[c][1] >= m.time - 1:
                live[c][1] = end
            else:
                live[c] = [m.time, end, m.raw]
                out.append((c, live[c]))
    return [(c, *v) for c, v in out]
