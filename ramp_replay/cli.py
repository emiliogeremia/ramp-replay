"""Everything the dashboard does, and the jobs around it, from the command line."""
from __future__ import annotations

import argparse
import getpass
import json
import subprocess
import sys
import time
import webbrowser
from datetime import datetime
from pathlib import Path

from . import SHADOW_NOTICE, __version__
from .core.config import ConfigError, load_site
from .core.timebase import label, span
from .store import Store, StoreError

ROOT = Path(__file__).resolve().parent.parent


class Stop(Exception):
    """A plain message for the person at the keyboard."""


def paths(a):
    data = Path(a.data)
    return data / "ramp.db", data / "media", data / "labels"


def opened(a):
    site = load_site(a.site)
    db, media, labels = paths(a)
    return site, Store(db), media, labels


def bar(what):
    def show(i, n=None):
        if sys.stdout.isatty():
            print(f"\r{what} {100 * i / n:.0f}%   " if n else f"\r{what} {i}   ", end="", flush=True)
    return show


def done(text):
    print(("\r" if sys.stdout.isatty() else "") + text)


def who(a):
    return a.by or getpass.getuser()


def pick(site, key):
    if key is None and len(site["cameras"]) == 1:
        return next(iter(site["cameras"]))
    if key not in site["cameras"]:
        raise Stop(f"Say which camera: {', '.join(site['cameras'])}")
    return key


# ------------------------------------------------------------ making and playing data
def sample(a):
    from .sim.datasets import build, write_sample_site

    began = time.time()
    if not (ROOT / "config/calibration/sample-ramp.json").exists() or a.reset_site:
        write_sample_site(ROOT)
    clip = build("sample", ROOT / "samples", a.force, bar("Rendering the sample shift"))
    done(f"Sample ready: {clip.relative_to(ROOT)}, {time.time() - began:.0f} s")


def run(a):
    from .pipeline import run_camera

    site, store, media, _ = opened(a)
    key, began = pick(site, a.camera), time.time()
    print(f"{site['cameras'][key]['title']}. {SHADOW_NOTICE}")
    session = run_camera(site, key, store, media, bar("Watching"), save_video=not a.no_video, seconds=a.seconds)
    s = store.row("SELECT * FROM sessions WHERE id=?", session)
    done(f"Recording {session}: {span(s['ended'] - s['started'], s['timebase'])} in {time.time() - began:.0f} s")
    for i in store.incidents("i.session=?", (session,), "i.start"):
        far = f", {i['distance']:.1f} ± {max(i['sigma'] or 0, .1):.1f} m" if i["measured"] and i["distance"] is not None else ""
        print(f"  {label(i['start'], s['timebase'], s['zone'])}  {i['severity']:8}  {i['title']}{far}")


def history(a):
    from .memory import checks, priority
    from .sim.history import build_history

    site, store, media, _ = opened(a)
    key = pick(site, a.camera)
    if site["cameras"][key]["provenance"] != "simulated":
        raise Stop("Simulated past shifts can only be added to a simulated camera, so they never mix with real ones.")
    if store.value("SELECT COUNT(*) FROM sessions WHERE detector LIKE 'simulated boxes%'") and not a.again:
        done("Simulated past shifts are already there.")
        return
    began, work = time.time(), Path(a.data) / "weather"
    work.mkdir(parents=True, exist_ok=True)
    out = build_history(site, key, store, media, datetime(2026, 12, 15), a.days, a.hours, bar("Simulating past shifts"), work, a.workers)
    report = priority.train(store)
    done(f"{len(out)} simulated shifts of {a.hours:g} h, {sum(len(o[1]) for o in out)} flags, {sum(len(o[2]) for o in out)} true events, {time.time() - began:.0f} s. Queue order: {report.get('why', 'on')}.")
    if a.check:
        answer_checks(store, out, checks)


def answer_checks(store, shifts, checks):
    """The simulated reviewer also watches quiet minutes, with the simulated truth in hand."""
    for session, _, _, missed in shifts:
        start = store.value("SELECT started FROM sessions WHERE id=?", session)
        for c in checks.draw(store, session, 12, seed=session, who="simulated reviewer"):
            w = store.row("SELECT start, end FROM checks WHERE id=?", c)
            inside = [e for e in missed if w["start"] <= start + e["t0"] < w["end"]]
            checks.answer(store, c, "simulated reviewer", "missed" if inside else "clear", inside[0]["kind"] if inside else None, max(1, len(inside)))


def serve(a, autostart=()):
    import uvicorn

    from .api.app import create_app

    site, store, media, labels = opened(a)
    if a.host not in ("127.0.0.1", "localhost", "::1") and not a.https:
        raise Stop("Refusing to open this to the network without encryption. Put it behind an HTTPS proxy and add --https, or leave --host alone.")
    app = create_app(site, store, media, labels, ROOT / "scorecard", autostart, secure_cookie=a.https)
    link = f"http://127.0.0.1:{a.port}/?key={app.state.auth.link()}"
    print(f"\n{SHADOW_NOTICE}\n\nDashboard: {link}\nThe link signs you in once, within 15 minutes. Press Ctrl+C to stop.\n", flush=True)
    if a.open:
        import threading
        threading.Timer(1.0, webbrowser.open, [link]).start()
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


def demo(a):
    a.reset_site, a.force, a.camera, a.again, a.days, a.hours, a.check, a.workers = False, False, None, False, 14, 2.0, True, 3
    if Path(a.site).resolve() != (ROOT / "config/site.yaml").resolve():
        raise Stop("The demo uses the sample site. For your own site run: ./ramp serve")
    sample(a)
    if a.prepare and not a.quick:
        history(a)
    _, store, _, _ = opened(a)
    seen = store.value("SELECT COUNT(*) FROM sessions WHERE media IS NOT NULL")
    if a.prepare:
        done("Ready. Start it with ./run.sh")
        return
    past = None
    if not a.quick and not store.value("SELECT COUNT(*) FROM sessions WHERE detector LIKE 'simulated boxes%'"):
        # The dashboard opens at once, and the made-up past fills in behind it.
        print("Simulated past shifts are being added in the background. They appear as they finish, over several minutes.")
        past = subprocess.Popen([sys.executable, "-m", "ramp_replay", "--data", a.data, "--site", a.site, "history", "--days", str(a.days), "--hours", str(a.hours), "--check", "--workers", "2"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        serve(a, () if seen else ("sample-ramp",))
    finally:
        if past and past.poll() is None:
            past.terminate()


# ------------------------------------------------------------ calibration
def spots(path):
    import csv
    with open(path, newline="", encoding="utf-8-sig") as f:
        try:
            return [[float(r[k]) for k in ("px", "py", "x", "y")] for r in csv.DictReader(f)]
        except (KeyError, TypeError, ValueError):
            raise Stop("Every line needs four numbers under the columns px,py,x,y.") from None


def tape_test(a, path):
    """Distance error on spots that were not used for the fit: every pair, system against tape."""
    from .calibration.homography import Calibration
    from .reports.pilot import tape_errors

    rows = spots(a.test)
    if len(rows) < 2:
        raise Stop("Give at least two taped spots that were not used for the fit.")
    r = tape_errors(Calibration.load(path), rows)
    print(f"{r['spots']} spots, {r['pairs']} pairs")
    for band, b in r["bands"].items():
        print(f"  {band:22} {b['pairs']:3} pairs  middle error {b['median']:.2f} m  9 in 10 under {b['p90']:.2f} m  inside two error bars {b['inside']:.0%}")
    for n in r["reused"]:
        print(f"Spot {n} was used for the fit, so it proves nothing. Left out.")


def calibrate(a):
    from .calibration import fit
    from .calibration.pose import CameraPose
    from .core.config import resolve
    from .ingest.sources import is_stream, open_source

    import yaml
    raw = yaml.safe_load(Path(a.site).read_text())          # read loosely, because the camera may not have a calibration yet
    if a.camera not in raw.get("cameras", {}):
        raise Stop(f"Say which camera: {', '.join(raw.get('cameras', {}))}")
    site = dict(root=Path(a.site).resolve().parent.parent)
    name = raw["cameras"][a.camera].get("calibration") or f"config/calibration/{a.camera}.json"
    if a.still:
        import cv2
        place = str(raw["cameras"][a.camera]["source"])
        source = open_source(place if is_stream(place) else resolve(site, place))
        frame = next((f for _, _, f in source.frames()), None)
        if source.live:
            source.stop()
        if frame is None or not cv2.imwrite(a.still, frame):
            raise Stop("No picture came from the camera.")
        print(f"Saved {a.still}. It is not blurred, so delete it when you are done.\nRead the pixel of each taped spot in any image viewer and write a CSV with the columns px,py,x,y.")
        return
    if a.test:
        return tape_test(a, site["root"] / name)
    if not a.points:
        raise Stop("Give --points file.csv with the columns px,py,x,y. To get a picture to read pixels from, use --still picture.png")
    rows = spots(a.points)
    cal = fit([r[:2] for r in rows], [r[2:] for r in rows], tuple(a.size), note=a.note or "")
    pose, q = CameraPose(cal), cal.quality()
    print(f"{q['points']} points. Residual {q['residual_px_rms']:.2f} px, {q['residual_m_rms'] * 100:.1f} cm. Camera height {pose.position[2]:.1f} m, check it against the mast.")
    if q["leave_one_out_m"]:
        worst = max(range(len(q["leave_one_out_m"])), key=lambda k: q["leave_one_out_m"][k])
        print(f"Leaving each point out in turn: {q['leave_one_out_rms_m'] * 100:.0f} cm. Worst is point {worst + 1}, {q['leave_one_out_m'][worst] * 100:.0f} cm.")
    else:
        print("Four points always fit perfectly, so there is no check. Add a fifth.")
    for r in (15, 25, 40, 60):
        ahead = pose.r[2, :2] / (pose.r[2, :2] ** 2).sum() ** .5
        s = cal.covariance(pose.position[:2] + r * ahead)[0]
        print(f"  at {r} m from the camera: ± {max(s[0, 0], s[1, 1]) ** .5:.2f} m")
    if a.dry_run:
        return
    cal.save(site["root"] / name)
    print(f"Saved {name}." + ("" if raw["cameras"][a.camera].get("calibration") else f" Add this line under {a.camera} in {a.site}:  calibration: {name}"))


# ------------------------------------------------------------ memory and reports
def ask(a):
    from .memory.answer import Memory

    site, store, _, _ = opened(a)
    r = Memory(store, site["zone"]).ask(" ".join(a.question))
    print(r["text"])
    if r.get("reading"):
        print(f"Read as: {r['reading']}.")
    for row in r["rows"][:a.show]:
        print(f"  {label(row['start'], 'clock', site['zone'], date=True)}  {row['what']}  [{row['provenance']}]" + (f"  while {'; '.join(row['because'])}" if row.get("because") else ""))
    if len(r["rows"]) > a.show:
        print(f"  and {len(r['rows']) - a.show} more")
    for line in r.get("limits", []):
        print(f"Limit: {line}")
    return 0 if r["ok"] else 2


def report(a):
    from .reports.export import shift_html
    from .reports.shift import days, summary

    site, store, _, _ = opened(a)
    have = days(store, site["zone"])
    if not have:
        raise Stop("No finished recording with real clock time yet.")
    s = summary(store, a.day or have[0]["day"], site["zone"])
    if s is None:
        raise Stop(f"Nothing was recorded that day. Days with recordings: {', '.join(d['day'] for d in have[:10])}")
    if a.html:
        Path(a.html).write_text(shift_html(s))
        print(f"Saved {a.html}")
        return
    f = s["false_alarms"]
    print(f"{s['day']}: {s['hours']} h recorded ({', '.join(s['provenance'])}), {len(s['turns'])} aircraft on stands, {s['flags']} flags, {f['kinds']['all']['false']} judged false, {f['kinds']['all']['unreviewed']} not judged")
    for x in s["steps"]:
        if x["n"]:
            print(f"  {x['name']}: median {span(x['median'], 'clock')}, 9 in 10 under {span(x['p90'], 'clock')}, {x['n']} seen")
    for b in s["breaches"]:
        print(f"  Missed: {b['target']}, {b['aircraft']} on {b['stand']}, {span(b['over'], 'clock')} over. {b['cause']}.")
    print("What this may be missing:")
    for t in s["gaps"]:
        print(f"  {t}")


def export(a):
    from .reports.export import LabelledSet, incidents_csv

    _, store, media, labels = opened(a)
    if a.what == "flags":
        Path(a.to).write_text(incidents_csv(store))
    else:
        LabelledSet(store, media, labels).zip(a.to)
    store.audit(who(a), f"export.{a.what}", a.to)
    print(f"Saved {a.to}")


def backtest(a):
    from .memory.backtest import compare

    _, store, _, _ = opened(a)
    changes = {}
    for c in a.change:
        try:
            name, value = c.split("=")
            rule, option = name.split(".")
            changes.setdefault(rule, {})[option] = float(value)
        except ValueError:
            raise Stop(f"Write a change like prop.limit=4, not {c!r}") from None
    r = compare(store, changes)
    print(f"Over {r['sessions']} recordings, {r['hours']} h:")
    for k, t in r["rules"].items():
        match = "" if t["playback_match"] is None else f" Playback repeats {t['playback_match']:.0%} of history."
        print(f"  {k}: {t['rate_now']} an hour now, {t['rate_proposed']} with the change. Real flags kept {t['real_kept']}, lost {t['real_lost']}. False flags gone {t['false_gone']} of {t['false_gone'] + t['false_kept']}.{match}")


def blind(a):
    from .vision.canary import summary

    _, store, _, _ = opened(a)
    r = store.row("SELECT b.t, b.result, s.timebase, s.zone, s.title FROM blind_maps b JOIN sessions s ON s.id=b.session ORDER BY b.id DESC LIMIT 1")
    if not r:
        raise Stop("No blind-spot map yet. One is made during every recording with a calibrated camera.")
    m = json.loads(r["result"])
    print(f"{r['title']}, {label(r['t'], r['timebase'], r['zone'], date=True)}. Share of watched pavement in plain view where an object that wide would be noticed:")
    print("  width      " + "  ".join(f"{round(s * 100):>3} cm" for s in m["sizes"]))
    for look in m["looks"]:
        print(f"  {look:10} " + "  ".join(f"{v:>5.0%} " for v in summary(m, look).values()))
    print(f"{sum(c['covered'] for c in m['cells'])} of {len(m['cells'])} squares were covered by something.")


def check(a):
    from .memory import checks

    site, store, _, _ = opened(a)
    if a.draw:
        session = a.session or store.value("SELECT id FROM sessions WHERE timebase='clock' AND ended IS NOT NULL ORDER BY started DESC LIMIT 1")
        made = checks.draw(store, session, a.draw, who=who(a))
        print(f"{len(made)} windows drawn from recording {session}. Watch them on the dashboard under Accuracy.")
    print(checks.estimate(store)["text"])


def pilot(a):
    from .reports.pilot import TEMPLATE, score

    if a.template:
        Path(a.template).write_text(TEMPLATE)
        print(f"Saved {a.template}")
        return
    if not a.sheet:
        raise Stop("Give the observer's sheet, or --template sheet.csv to make an empty one")
    site, store, _, _ = opened(a)
    r = score(store, a.sheet, site["zone"], a.slack)
    print(f"{r['hours']} h ({', '.join(r['provenance'])}). Sheet fingerprint {r['sheet_sha256'][:16]}")
    for k, v in r["kinds"].items():
        rate, show = v["false_per_hour"], lambda x, lo: "no cases" if x is None else f"{x:.0%} ({lo[0]:.0%} to {lo[1]:.0%})"
        print(f"  {k:22} observed {v['observed']:3}  found {v['found']:3}  missed {v['missed']:3}  recall {show(v['recall'], v['recall_range'])}  precision {show(v['precision'], v['precision_range'])}  false an hour {rate['rate']:.2f}")
    for k, v in r["milestones"].items():
        print(f"  {k:22} written down {v['observed']:3}  captured {v['captured']:3}  middle difference {'none' if v['median_s'] is None else str(v['median_s']) + ' s'}  system only {v['system_only']}")
    if r["unrecorded"]:
        print(f"{len(r['unrecorded'])} lines fall outside every recording and were not scored.")
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=1))


# ------------------------------------------------------------ measuring
def evaluate(a):
    from .evaluation import harness
    from .sim import datasets as D

    if a.what == "real":
        from .evaluation.real import evaluate as real
        site = load_site(ROOT / "config/real-clips.yaml")
        (ROOT / "scorecard/real.json").write_text(json.dumps(real(ROOT, site), indent=1))
        print("Saved scorecard/real.json")
        return
    names = a.clips or {"quick": ["dev-1", "dev-2"], "round-1": [*[n for n in D.EVAL if n.startswith("test")], *D.LONG, "targets-1", "targets-2"], "round-2": [*D.HELD, "targets-3", "targets-4"],
                         "full": [*D.ROUND3, *D.TARGETS_HELD], "propellers": D.PROPS_HELD, "sharp": D.SHARP_HELD}[a.what]
    for n in names:
        D.prepare(n, ROOT, bar(f"Preparing {n}"))
    out = harness.evaluate(names, ROOT, a.workers, lambda n, s: done(f"{n}: {s} s"))
    card = harness.add_up(out)
    target = Path(a.to) if a.to else ROOT / "scorecard" / dict(full="simulated.json", propellers="propellers.json", sharp="sharp.json")[a.what] if a.what in ("full", "propellers", "sharp") and not a.clips else Path(a.data) / f"scorecard-{a.what}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(card, indent=1))
    e, t = card["events"]["all"], card["targets"]
    show = lambda s: "no cases" if not s["n"] else f"{s['share']:.0%} of {s['n']} ({s['low']:.0%} to {s['high']:.0%})"
    print(f"Simulated video, {card['hours'] * 60:.0f} min. Events found: {show(e['recall'])}. Flags that were right: {show(e['precision'])}. False an hour: {e['false_per_hour']['rate']} ({e['false_per_hour']['low']} to {e['false_per_hour']['high']})")
    if t:
        print(f"FAA AC 150/5220-24 items found: {show(t['faa_share'])}, within 30 m {show(t['faa_share_within_30m'])}. The circular asks for 90%.")
    print(f"Saved {target}")


def bench(a):
    from .evaluation.bench import detector_speed, machine, pipeline_speed

    m = machine()
    print(f"{m['chip']}, {m['device']}, {m['system']}, Python {m['python']}")
    rows, rest = detector_speed(ROOT, a.models, a.sizes, ("auto", "cpu") if a.cpu else ("auto",)), None
    for r in rows:
        print(f"  {r['model']:12} {r['size']} px  {r['device']:4}  {r['ms']:7.1f} ms a look  {r['looks_per_second']:5.1f} a second  {r['cameras_at_5']:.2f} cameras at 5 looks a second")
    if not a.detector_only:
        rest = pipeline_speed(ROOT)
        print(f"Everything except the detector: {rest['ms_per_frame']} ms a frame")
    if a.to:
        Path(a.to).write_text(json.dumps(dict(machine=m, detector=rows, rest=rest), indent=1) + "\n")


# ------------------------------------------------------------ housekeeping
def user(a):
    from .api.auth import Auth

    _, store, _, _ = opened(a)
    auth = Auth(store)
    if a.action == "list":
        for u in auth.people():
            print(f"{u['name']:20} {u['role']}{'  shut out' if u['disabled'] else ''}")
        return
    if not a.name:
        raise Stop("Give a name")
    if a.action in ("add", "password"):
        secret = sys.stdin.readline().rstrip("\n") if a.password_stdin else getpass.getpass("Password, 10 or more characters: ")
        auth.add(a.name, secret, a.role, who(a)) if a.action == "add" else auth.set_password(a.name, secret, who(a))
    else:
        auth.change(a.name, who(a), disabled=a.action == "disable")
    print("Done")


def audit(a):
    _, store, _, _ = opened(a)
    ok, n, text = store.verify_audit()
    for r in reversed(store.rows("SELECT * FROM audit ORDER BY id DESC LIMIT ?", a.show)):
        print(f"{datetime.fromtimestamp(r['at']):%Y-%m-%d %H:%M:%S}  {r['who']:20} {r['action']:20} {r['target']}  {r['detail']}")
    print(f"{n} entries. {'Intact' if ok else 'BROKEN'}: {text}.")
    return 0 if ok else 1


def purge(a):
    from .reports.export import LabelledSet

    site, store, media, labels = opened(a)
    days = a.days or store.setting("retention_days", site["retention_days"])
    gone = store.purge(days, media, who(a), dry_run=not a.yes)
    if a.yes:
        LabelledSet(store, media, labels).drop_missing()
    print(f"{len(gone)} recordings older than {days} days {'deleted' if a.yes else 'would be deleted. Add --yes to do it'}.")


def doctor(a):
    """Check everything a run needs, and say how to fix what is missing."""
    import shutil

    from .ingest.sources import is_stream
    bad = 0

    def line(ok, text, fix=""):
        nonlocal bad
        bad += not ok
        print(f"{'ok  ' if ok else 'FIX '} {text}" + (f". {fix}" if not ok and fix else ""))

    line(bool(shutil.which("ffmpeg")), "ffmpeg", "Install it with your package manager")
    try:
        import torch
        from ultralytics import __version__ as u
        line(True, f"torch {torch.__version__}, ultralytics {u}, " + ("Apple GPU" if torch.backends.mps.is_available() else "NVIDIA GPU" if torch.cuda.is_available() else "no GPU, so expect less than real time"))
    except ImportError as e:
        line(False, str(e), "Run ./run.sh again")
    try:
        site = load_site(a.site)
        line(True, f"{a.site}: {len(site['cameras'])} camera{'s' if len(site['cameras']) > 1 else ''}")
        for k, c in site["cameras"].items():
            if not is_stream(c["source"]):
                line((site["root"] / c["source"]).exists(), f"{k}: {c['source']}", "Run ./ramp sample" if c["provenance"] == "simulated" else "The file is not there")
            line(True, f"{k}: " + ("calibrated" if c["calibration"] else "not calibrated, so it will give no distances"))
        here = (ROOT / "models" / site["detector"]["model"]).exists()
        line(True, f"weights {site['detector']['model']}" + ("" if here else ", not here yet. They are downloaded at the first run"))
    except ConfigError as e:
        line(False, str(e))
    try:
        ok, n, text = Store(paths(a)[0]).verify_audit()
        line(ok, f"database, audit log with {n} entries: {text}")
    except StoreError as e:
        line(False, str(e))
    free = shutil.disk_usage(Path(a.data).parent if Path(a.data).parent.exists() else ".").free / 1e9
    line(free > 5, f"{free:.0f} GB free", "A camera needs about 1.5 GB for every recorded hour")
    return 1 if bad else 0


def parser():
    p = argparse.ArgumentParser(prog="ramp", description=f"Ramp Replay {__version__}. {SHADOW_NOTICE}")
    p.add_argument("--site", default=str(ROOT / "config/site.yaml"), help="site file")
    p.add_argument("--data", default=str(ROOT / "data"), help="folder for the database, pictures and labels")
    p.add_argument("--by", help="name for the audit log, your login name if left out")
    sub = p.add_subparsers(dest="command", required=True, metavar="command")

    def add(name, work, text, *options):
        q = sub.add_parser(name, help=text, description=text)
        for o in options:
            q.add_argument(*o[0], **o[1])
        q.set_defaults(work=work)

    o = lambda *n, **k: (n, k)
    web = [o("--port", type=int, default=8765), o("--host", default="127.0.0.1"), o("--https", action="store_true", help="it sits behind an HTTPS proxy"), o("--open", action="store_true", help="open the browser")]
    add("demo", demo, "make the sample, fill the memory with simulated shifts and open the dashboard", *web, o("--quick", action="store_true", help="skip the simulated past shifts"), o("--prepare", action="store_true", help="make the sample and the past shifts, then stop"))
    add("serve", serve, "open the dashboard for your own site", *web)
    add("doctor", doctor, "check that everything needed is there")
    add("sample", sample, "render the simulated sample shift", o("--force", action="store_true"), o("--reset-site", action="store_true", help="write the sample site file again"))
    add("history", history, "add simulated past shifts to the memory", o("camera", nargs="?"), o("--days", type=int, default=14), o("--hours", type=float, default=2.0), o("--again", action="store_true"), o("--workers", type=int, default=3), o("--check", action="store_true", help="also answer simulated quiet-minute checks"))
    add("run", run, "watch one camera to the end of its video, or until Ctrl+C", o("camera", nargs="?"), o("--seconds", type=float), o("--no-video", action="store_true", help="keep stills only"))
    add("calibrate", calibrate, "fit a camera to taped points", o("camera"), o("--points", help="CSV with px,py,x,y"), o("--still", help="save one picture to read pixels from"), o("--test", help="CSV of taped spots not used for the fit, to measure the distance error"), o("--size", type=int, nargs=2, default=(1920, 1080), metavar=("W", "H")), o("--note"), o("--dry-run", action="store_true"))
    add("ask", ask, "ask the record a question", o("question", nargs="+"), o("--show", type=int, default=8))
    add("report", report, "shift summary", o("day", nargs="?"), o("--html", help="save a printable page"))
    add("export", export, "save the flags as CSV or the labelled set as zip", o("what", choices=["flags", "labels"]), o("to"))
    add("backtest", backtest, "try changed limits on every recorded shift", o("change", nargs="+", help="like prop.limit=4"))
    add("blind", blind, "show the latest blind-spot map as numbers")
    add("check", check, "draw quiet minutes to watch, and estimate misses", o("--draw", type=int, default=0), o("--session", type=int))
    add("pilot", pilot, "score the system against an observer's sheet", o("sheet", nargs="?"), o("--template"), o("--slack", type=float, default=20.0, help="seconds a wristwatch may be off"), o("--json"))
    add("evaluate", evaluate, "mark the system against simulated truth or labelled real clips", o("what", choices=["quick", "full", "propellers", "sharp", "round-1", "round-2", "real"]), o("--clips", nargs="+"), o("--workers", type=int, default=2), o("--to"))
    add("bench", bench, "time this computer", o("--models", nargs="+", default=["yolo11n.pt", "yolo11s.pt", "yolo11m.pt"]), o("--sizes", type=int, nargs="+", default=[960, 1280]), o("--cpu", action="store_true", help="also time the processor alone"), o("--detector-only", action="store_true"), o("--to", help="save the numbers in a file"))
    add("user", user, "manage people", o("action", choices=["add", "password", "disable", "enable", "list"]), o("name", nargs="?"), o("--role", choices=["viewer", "operator", "admin"], default="viewer"), o("--password-stdin", action="store_true"))
    add("audit", audit, "show and verify the audit log", o("--show", type=int, default=20))
    add("purge", purge, "delete recordings past the retention time", o("--days", type=int), o("--yes", action="store_true"))
    return p


def main(argv=None):
    from .calibration import CalibrationError
    from .ingest.sources import SourceError

    a = parser().parse_args(argv)
    try:
        return a.work(a) or 0
    except (Stop, ConfigError, StoreError, CalibrationError, SourceError, FileNotFoundError) as e:
        print(f"\n{e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nStopped.")
        return 130
