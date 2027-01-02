"""Turns a plain question into a query, or says which part it did not understand.

This is a small fixed grammar, not a language model. Every meaningful word in the question has to be
used by some part of the query. One leftover word and the question is refused, because an answer to
a different question is worse than no answer.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo


class NotUnderstood(ValueError):
    def __init__(self, text, words=()):
        super().__init__(text)
        self.words = list(words)


@dataclass
class Clause:
    """One set of time spans."""
    what: str                     # alert, zone, engine, near, on_stand, weather, turnaround, idle, camera, moving
    cls: str | None = None        # person, vehicle, aircraft
    zone: str | None = None       # a zone name, or "kind:stand"
    kinds: tuple = ()             # alert kinds
    condition: str | None = None
    verdict: str | None = None
    status: str | None = None
    label: str | None = None
    words: str = ""
    missing: bool = False         # "while no ..."


@dataclass
class Query:
    do: str                       # list, count, longest, total, average, busiest, last, first, trend
    main: Clause
    during: list = field(default_factory=list)
    since: float | None = None
    until: float | None = None
    hours: tuple | None = None    # (from, to) local time of day, in hours
    period: str = "all recorded time"


NEVER = {
    "why": "the records say what happened and when, not why", "who": "people are never identified, only counted as people in view", "whose": "people are never identified",
    "driver": "people are never identified", "name": "people are never identified", "injured": "injuries are not something the camera can record", "injury": "injuries are not something the camera can record",
    "fuel": "the amount or type of fuel is not recorded", "gallons": "the amount of fuel is not recorded", "passengers": "passengers are not told apart from crew", "pilot": "pilots are not told apart from other people",
    "student": "students are not told apart from other people", "tomorrow": "only the past is recorded", "will": "only the past is recorded", "should": "the records cannot give advice", "safe": "the records cannot judge what is safe",
    "fault": "the records cannot judge fault", "blame": "the records cannot judge fault", "runway": "the camera only watches the ramp", "cost": "costs are not recorded",
}
FILLER = set("""a an the of to in on at for from by with and or is are was were be been being did do does done has have had there any all every each time times that which what show me list find give tell please
we us our i it its this these those while when during as then than happen happened happening occur occurred see saw seen get got came come ever much many how long s moment moments case cases event events record recorded
ramp camera times took take place still ones one some within across""".split())
ALERTS = [
    (r"(?:possible )?fod|debris|foreign objects?", ("fod",)), (r"(?:(?:live|turning|running|spinning) )?prop(?:eller)?s?(?: (?:hazards?|strikes?|alerts?))?", ("prop",)), (r"speeding|speeders?|over the (?:ramp )?speed limit|too fast|speed", ("speed",)),
    (r"too close|close calls?|proximity|near misses", ("proximity", "person_moving_aircraft")), (r"wrong[- ]zones?|zone (?:alerts?|violations?)", ("zone",)), (r"left behind|abandoned", ("left_behind",)), (r"camera (?:faults?|problems?|moved|blocked)", ("camera",)),
]
CLASSES = [("vehicle", r"vehicles?|trucks?|cars?|pickups?|carts?|tugs?"), ("person", r"persons?|people|someone|anyone|somebody|crew|pedestrians?|workers?"), ("aircraft", r"aircraft|airplanes?|planes?|airframes?")]
WEATHER = [("rain", r"rain(?:ing|ed|y)?|wet"), ("thunderstorm", r"thunder(?:storms?)?|lightning|storms?"), ("strong wind", r"windy|strong winds?|gust(?:s|y|ing)?|wind"), ("low visibility", r"fog(?:gy)?|low visibility|low ceilings?")]
DAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()


class Reader:
    """Consumes a question piece by piece. Whatever is left at the end was not understood."""

    def __init__(self, text):
        self.text = " " + re.sub(r"[?!.,;\"]+(?=\s|$)", " ", text.lower().replace("’", "'")).strip() + " "

    def take(self, pattern):
        m = re.search(rf"(?<![\w]){'(?:' + pattern + ')'}(?![\w])", self.text)
        if m:
            self.text = self.text[:m.start()] + " ¦ " + self.text[m.end():]
        return m

    def rest(self):
        return [w for w in re.findall(r"[\w:'-]+", self.text) if w not in FILLER]


def _clock(text):
    text = text.strip()
    if text in ("noon", "midday"):
        return 12.0
    if text == "midnight":
        return 0.0
    m = re.fullmatch(r"(\d{1,2})(?::?(\d{2}))?\s*(am|pm|z)?", text)
    if not m:
        raise NotUnderstood(f"I could not read the time {text!r}", [text])
    h, mi = int(m[1]), int(m[2] or 0)
    h = h % 12 + (12 if m[3] == "pm" else 0) if m[3] in ("am", "pm") else h
    if h > 24 or mi > 59:
        raise NotUnderstood(f"{text!r} is not a time of day", [text])
    return h + mi / 60


def _when(r, q, now, zone):
    tz = ZoneInfo(zone)
    local = datetime.fromtimestamp(now, tz)
    midnight = local.replace(hour=0, minute=0, second=0, microsecond=0)
    stamp = lambda d: d.timestamp()
    clock = r"\d{1,2}(?::?\d{2})?\s*(?:am|pm)?|noon|midday|midnight"
    number = dict(one=1, two=2, three=3, four=4, five=5, six=6, seven=7, ten=10, a=1, an=1)
    m = r.take(rf"between ({clock}) and ({clock})|from ({clock}) to ({clock})")
    if m:
        q.hours = (_clock(m[1] or m[3]), _clock(m[2] or m[4]))
    elif m := r.take(rf"(after|before|since) ({clock})"):
        q.hours = (_clock(m[2]), 24.0) if m[1] != "before" else (0.0, _clock(m[2]))
    elif m := r.take(r"(?:in the |this )?(mornings?|afternoons?|evenings?)|(?:at |after )?(night|dark)|overnight"):
        word = (m[1] or m[2] or "night").rstrip("s")
        q.hours = dict(morning=(5.0, 12.0), afternoon=(12.0, 17.0), evening=(17.0, 21.0)).get(word, (19.0, 6.0))
    if m := r.take(r"(?:in the |over the |during the )?(?:last|past|previous) (\d+|one|two|three|four|five|six|seven|ten) (hours?|days?|weeks?|months?)"):
        n = int(m[1]) if m[1].isdigit() else number[m[1]]
        unit = m[2].rstrip("s")
        q.since, q.until, q.period = now - n * dict(hour=3600, day=86400, week=604800, month=2592000)[unit], now, f"the last {n} {unit}{'s' if n > 1 else ''}"
    elif r.take(r"today|so far today"):
        q.since, q.until, q.period = stamp(midnight), now, "today"
    elif r.take(r"yesterday"):
        q.since, q.until, q.period = stamp(midnight - timedelta(days=1)), stamp(midnight), "yesterday"
    elif m := r.take(r"(?:in the |over the )?(this|last|past) (week|month)"):
        days = 7 if m[2] == "week" else 30
        if m[1] == "this" and m[2] == "week":
            start = midnight - timedelta(days=midnight.weekday())
            q.since, q.until, q.period = stamp(start), now, "this week, from Monday"
        elif m[1] == "this":
            q.since, q.until, q.period = stamp(midnight.replace(day=1)), now, "this month"
        else:
            q.since, q.until, q.period = now - days * 86400, now, f"the last {days} days"
    elif m := r.take(rf"(?:on |last )?({'|'.join(DAYS)})"):
        back = (midnight.weekday() - DAYS.index(m[1])) % 7 or 7
        day = midnight - timedelta(days=back)
        q.since, q.until, q.period = stamp(day), stamp(day + timedelta(days=1)), day.strftime("%A %b %-d")
    elif m := r.take(rf"(?:on )?({'|'.join(MONTHS)})[a-z]* (\d{{1,2}})(?:st|nd|rd|th)?"):
        try:
            day = midnight.replace(month=MONTHS.index(m[1]) + 1, day=int(m[2]))
        except ValueError as e:
            raise NotUnderstood(f"{m[0]!r} is not a date", [m[0]]) from e
        day = day if day <= midnight else day.replace(year=day.year - 1)
        q.since, q.until, q.period = stamp(day), stamp(day + timedelta(days=1)), day.strftime("%b %-d, %Y")


def _zone(r, zones):
    for name in sorted(zones, key=len, reverse=True):
        if r.take(re.escape(name.lower())):
            return name
    for name in (z for z, kind in zones.items() if kind == "stand"):       # a bare "A2" means the stand, never the gear spot in front of it
        short = re.sub(r"^stand ", "", name.lower())
        if len(short) < 4 and r.take(rf"(?:gate |spot )?{re.escape(short)}"):
            return name
    for kind, pattern in (("stand", r"(?:an? |the |any |empty )*(?:stands?|gates?|parking spots?)(?: lines?)?"), ("taxilane", r"taxi ?lanes?|taxi ?ways?"), ("road", r"(?:service )?roads?"), ("restricted", r"restricted areas?")):
        if kind in zones.values() and r.take(pattern):
            return f"kind:{kind}"
    return None


def _clause(text, zones, labels):
    """Read one side of a 'while'. Returns (Clause, words nobody used)."""
    r = Reader(text)
    missing = bool(r.take(r"no one|nobody|not|no|without|never"))
    if missing and re.search(r"no one|nobody", text):
        r.text += " person "
    label = next((l for l in labels if r.take(re.escape(l.lower()))), None)
    verdict = "false" if r.take(r"false(?: alarms?| positives?)?|wrong(?:ly flagged)?(?= alerts?| flags?)") else "real" if r.take(r"real|confirmed|true") else "expected" if r.take(r"expected") else None
    status = "open" if r.take(r"open|unresolved|outstanding") else "resolved" if r.take(r"resolved|closed") else None
    done = lambda c: (c, r.rest())
    c = Clause("", label=label, verdict=verdict, status=status, missing=missing, words=text.strip())
    for name, pattern in WEATHER:
        if r.take(rf"(?:it )?(?:{pattern})"):
            c.what, c.condition = "weather", name
            return done(c)
    if r.take(r"(?:an? |the )?(?:engines?|motors?)(?: (?:running|on|turning|started|going|live))*|beacons?(?: (?:on|flashing))?|prop(?:eller)?s? (?:was |were |is |are )?(?:running|turning|spinning)"):
        c.what, c.cls = "engine", "aircraft"
        r.take(r"running|on|turning|aircraft")
        return done(c)
    if r.take(r"idle(?: gaps?| time)?|unattended|nobody working|waiting"):
        c.what, c.zone = "idle", _zone(r, zones)
        r.take(r"aircraft|stands?")
        return done(c)
    if r.take(r"turn ?arounds?|turns?"):
        c.what, c.zone = "turnaround", _zone(r, zones)
        return done(c)
    kinds = ()
    for pattern, k in ALERTS:
        if r.take(pattern):
            kinds += k
    alert = r.take(r"alerts?|flags?|flagged|incidents?|alarms?|warnings?")
    c.cls = next((name for name, pattern in CLASSES if r.take(pattern)), None)
    near = r.take(r"near(?:by)?|close to|next to|beside|alongside|around") and not kinds
    if near:
        r.take(CLASSES[2][1])
        if c.cls in (None, "aircraft"):
            c.cls = None
        c.what = "near"
        return done(c)
    c.zone = _zone(r, zones)
    if kinds or alert or ((verdict or status) and not c.zone):
        c.what, c.kinds = "alert", kinds
        r.take(r"raised|fired|crossing|walking")
        return done(c)
    r.take(r"cross(?:ed|ing|es)?|enter(?:ed|ing|s)?|drove|driven|driving|walk(?:ed|ing|s)?|stopp?ed|parked|present|sat|sitting|went|go|going|into|through|onto|over|inside|arriv(?:e|ed|als?)|visits?|visited|occupied|on foot|used|empty")
    r.take(r"into|through|onto|over|inside|on foot|parked")
    if c.cls == "aircraft" and (c.zone is None or c.zone == "kind:stand" or zones.get(c.zone) == "stand"):
        c.what, c.zone = "on_stand", c.zone
    elif c.zone and zones.get(c.zone) == "stand" and c.cls is None:
        c.what, c.cls = "on_stand", "aircraft"
    elif c.zone:
        c.what = "zone"
    elif c.cls:
        c.what = "moving" if re.search(r"mov|driv|walk", text) else "present"
        r.take(r"mov(?:ing|ed|es?)|driving|walking")
    elif label:
        c.what, c.cls = "on_stand", "aircraft"
    else:
        raise NotUnderstood("I could not find something to look for. Ask about alerts, people, vehicles, aircraft, engines, turnarounds, idle gaps, zones or weather", r.rest())
    return done(c)


def read(question, now, zone="UTC", zones=None, labels=()):
    """question -> Query. Raises NotUnderstood with a reason a person can use. zones: {name: kind}."""
    if not question.strip():
        raise NotUnderstood("Ask something first")
    if len(question) > 300:
        raise NotUnderstood("That is too long. Ask one thing at a time")
    words = re.findall(r"[a-z']+", question.lower())
    for w in words:
        if w in NEVER:
            raise NotUnderstood(f"I cannot answer that from the records: {NEVER[w]}", [w])
    r, q = Reader(question), Query("list", None)
    _when(r, q, now, zone)
    for do, pattern in (("busiest", r"busiest (?:hours?|time(?: of day)?)|(?:what|which) (?:hour|time of day)|peak hours?"), ("trend", r"trends?(?: in| for| of)?|(?:getting|become|becoming) (?:worse|better|more common)|going (?:up|down)|increas(?:ing|ed)|decreas(?:ing|ed)"),
                        ("longest", r"longest|slowest"), ("average", r"average|typical(?:ly)?|median|usual(?:ly)?"), ("total", r"total(?: time)?|how long|how much time"), ("count", r"how many(?: times)?|how often|number of|count"),
                        ("last", r"(?:most )?(?:recent|latest)|last(?: time)?"), ("first", r"first(?: time)?")):
        if r.take(pattern):
            q.do = do
            break
    parts = re.split(r"\b(?:while|whilst|during|when|with|without)\b", r.text)
    joins = re.findall(r"\b(?:while|whilst|during|when|with|without)\b", r.text)
    parts, kept, lead = [p for p in parts], [], []
    for n, p in enumerate(parts):
        if Reader(p).rest() or (n and re.search(r"no one|nobody|it was", p)):
            kept.append((joins[n - 1] if n else "", p))
    if not kept:
        raise NotUnderstood("I could not find something to look for. Ask about alerts, people, vehicles, aircraft, engines, turnarounds, idle gaps, zones or weather")
    for join, p in kept:
        c, unused = _clause(p, zones or {}, labels)
        c.missing = c.missing or join == "without"
        lead += unused
        if q.main is None:
            q.main = c
        else:
            q.during.append(c)
    if lead:
        raise NotUnderstood("I did not understand " + ", ".join(f'"{w}"' for w in dict.fromkeys(lead)) + ", so I have not guessed", lead)
    if q.main.missing:
        raise NotUnderstood("I can look for things that happened, and filter by things that did not. Start with something that happened")
    return q
