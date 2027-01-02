"""Things that leave the program as files: the incident list, the shift report and the labelled dataset."""
from __future__ import annotations

import csv
import html
import io
import json
import shutil
import zipfile
from pathlib import Path

from .. import SHADOW_NOTICE
from ..core.timebase import label, span
from ..memory.answer import NAMES


def _safe(v):
    """A spreadsheet must not run a cell as a formula."""
    return "'" + v if isinstance(v, str) and v[:1] and v[0] in "=+-@\t\r" else v


def incidents_csv(store, where="1=1", args=()):
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["id", "camera", "data", "started", "ended", "time_kind", "what", "title", "severity", "distance_m", "distance_error_m", "zone", "status", "assignee", "verdict", "note", "notice"])
    for i in store.incidents(where, args, "i.start", 100000):
        t = lambda v: "" if v is None else label(v, i["timebase"], i["tz"], date=True)
        w.writerow([_safe(v) for v in (i["id"], i["camera_title"], i["provenance"], t(i["start"]), t(i["end"]), i["timebase"], NAMES.get(i["kind"], i["kind"]), i["title"], i["severity"],
                    "" if i["distance"] is None else round(i["distance"], 2), "" if i["distance"] is None or i["sigma"] is None else round(i["sigma"], 2), i["zone"] or "", i["status"], i["assignee"] or "", i["verdict"] or "", i["note"] or "", SHADOW_NOTICE)])
    return out.getvalue()


class LabelledSet:
    """Every verdict becomes a labelled example: the blurred picture, the boxes and what a person said it was."""

    def __init__(self, store, media, folder):
        self.store, self.media, self.folder = store, Path(media), Path(folder)

    def add(self, incident):
        """Write or replace one example. Returns its entry, or None when there is no verdict."""
        i = self.store.incident(incident)
        if not i["verdict"]:
            return None
        pictures = self.folder / "images"
        pictures.mkdir(parents=True, exist_ok=True)
        picture = None
        if i["shot"] and (self.media / i["shot"]).is_file():
            picture = f"images/{incident}.jpg"
            shutil.copyfile(self.media / i["shot"], self.folder / picture)
        last = i["verdicts"][-1]
        entry = dict(id=incident, kind=i["kind"], verdict=i["verdict"], reason=last["reason"], by=last["who"], at=last["at"], picture=picture, boxes=[dict(box=b[:4], what=b[4]) for b in i["boxes"]], x=i["x"], y=i["y"],
                     distance=i["distance"], sigma=i["sigma"], camera=i["camera"], data=i["provenance"], time_kind=i["timebase"], t=i["key_time"])
        rows = {r["id"]: r for r in self.entries()}
        rows[incident] = entry
        part = self.folder / "labels.jsonl.part"
        part.write_text("".join(json.dumps(r) + "\n" for _, r in sorted(rows.items())))
        part.replace(self.folder / "labels.jsonl")
        return entry

    def entries(self):
        f = self.folder / "labels.jsonl"
        return [json.loads(line) for line in f.read_text().splitlines() if line] if f.exists() else []

    def drop_missing(self):
        """Forget examples whose incident was deleted by the retention rule, pictures included."""
        kept, gone = [], []
        for r in self.entries():
            (kept if self.store.value("SELECT 1 FROM incidents WHERE id=?", r["id"]) else gone).append(r)
        for r in gone:
            if r["picture"]:
                (self.folder / r["picture"]).unlink(missing_ok=True)
        if gone:
            (self.folder / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kept))
        return len(gone)

    def zip(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for r in self.entries():
                if r["picture"]:
                    z.write(self.folder / r["picture"], r["picture"])
            z.writestr("labels.jsonl", "".join(json.dumps(r) + "\n" for r in self.entries()))
            z.writestr("README.txt", SHADOW_NOTICE + "\n\nEach line of labels.jsonl is one flag and what a person said it was. Boxes are x0, y0, x1, y1 in picture pixels.\nHeads and number plates are blurred where the detector saw them. Look through the pictures before sharing them.\n")
        return path


def shift_html(s, style=""):
    """One printable page for a shift, with no outside files."""
    e, when = html.escape, lambda t: label(t, "clock", s["zone"])[:5]
    cell = lambda v: "" if v is None else span(v, "clock")
    rows = lambda items: "".join("<tr>" + "".join(f"<td>{e(str(c))}</td>" for c in r) + "</tr>" for r in items)
    table = lambda head, items, none: f"<table><tr>{''.join(f'<th>{e(h)}</th>' for h in head)}</tr>{rows(items)}</table>" if items else f"<p>{e(none)}</p>"
    f = s["false_alarms"]
    rate = f["false_per_hour"]
    parts = [f"<h1>Shift summary, {e(s['day'])}</h1><p class=note>{e(SHADOW_NOTICE)}</p>"]
    if "simulated" in s["provenance"]:
        parts.append("<p class=note><b>These numbers come from simulated data, not from a real ramp.</b></p>")
    parts.append(f"<p>{span(s['hours'] * 3600, 'clock')} recorded. {len(s['turns'])} aircraft on stands. {s['flags']} flags. " + (f"{f['kinds']['all']['false']} judged false, {rate['rate']:.1f} an hour. " if rate["rate"] is not None else "")
                 + f"{f['kinds']['all']['unreviewed']} not judged yet" + (f", and {rate['if_unjudged_false']:.1f} an hour if all of those are false" if rate["rate"] is not None and f["kinds"]["all"]["unreviewed"] else "") + ".</p>")
    parts.append("<h2>Turnaround times</h2>" + table(["Step", "Turnarounds", "Median", "9 in 10 under"], [[x["name"], x["n"], cell(x["median"]), cell(x["p90"])] for x in s["steps"] if x["n"]], "No step was seen from start to end."))
    parts.append("<h2>Missed targets</h2>" + table(["Time", "Stand", "Aircraft", "Target", "Over by", "Record shows"], [[when(b["at"]), b["stand"], b["aircraft"], b["target"], span(b["over"], "clock"), b["cause"]] for b in s["breaches"]], "None seen."))
    parts.append("<h2>Flags</h2>" + table(["What", "Flags", "Real", "Expected", "False", "Not reviewed"], [[NAMES.get(k, k), v["flags"], v["real"], v["expected"], v["false"], v["unreviewed"]] for k, v in s["incidents"].items()], "None raised. That is not proof that nothing happened."))
    parts.append("<h2>Each turnaround</h2>" + table(["Stand", "Aircraft", "Milestones, with where each came from"], [[u["stand"], u["label"] or "no ADS-B match", "; ".join(f"{when(m['t'])} {m['label'].lower()} ({m['source']})" for m in u["milestones"]) or "already parked"] for u in s["turns"]], "None seen."))
    parts.append("<h2>What this page may be missing</h2><ul>" + "".join(f"<li>{e(t)}</li>" for t in s["gaps"]) + "</ul>")
    css = "body{font:14px/1.5 system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem;color:#111}table{border-collapse:collapse;width:100%;margin:.5rem 0 1.5rem}td,th{border-bottom:1px solid #ccc;text-align:left;padding:.35rem .6rem .35rem 0;vertical-align:top}.note{color:#555}" + style
    return f"<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width'><title>Shift summary {e(s['day'])}</title><style>{css}</style><body>{''.join(parts)}</body></html>"
