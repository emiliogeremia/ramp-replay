"""Puts the measured numbers into README.md, between its markers. Every number comes from a file in scorecard/ or from the demo's own record.

    ./ramp bench --to scorecard/bench.json
    .venv/bin/python tools/readme.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from ramp_replay.evaluation.harness import smallest_reliable  # noqa: E402
from scorecard import RANGE, pct, prop_story, share, table  # noqa: E402

QUESTIONS = ["Show every time a person was near a live propeller while it was raining", "How many people were in the taxilane last week?", "Longest turnaround in the last 7 days", "How many vehicles came close to an aircraft yesterday?", "Who was driving the truck?", "Is the ramp safe?"]


def numbers(sim, real, past, props, sharp):
    e, d, t = sim["events"]["all"], sim["distance"], sim["targets"]
    flags, right = (sum(c[k] for c in real["clips"]) for k in ("flags", "real"))
    return "\n".join([
        f"On {sim['hours'] * 60:.0f} minutes of simulated video that was never used for tuning:\n",
        table(["", "Result", "In words"], [
            ["Events found", f"**{pct(e['recall']['share'])}**", f"{e['recall']['hits']} of {e['recall']['n']}. The true figure is likely {pct(e['recall']['low'])} to {pct(e['recall']['high'])}"],
            ["Flags that were right", f"**{pct(e['precision']['share'])}**", f"{e['precision']['hits']} of {e['precision']['n']}, likely {pct(e['precision']['low'])} to {pct(e['precision']['high'])}"],
            ["False alarms an hour", f"**{e['false_per_hour']['rate']:.1f}**", f"{e['false']} in {sim['hours']:.2f} h of busy, staged traffic, likely {e['false_per_hour']['low']:.1f} to {e['false_per_hour']['high']:.1f}"],
            ["FAA test items found", f"**{pct(t['faa_share']['share'])}**", f"{t['faa_share']['hits']} of {t['faa_share']['n']}. The FAA asks a runway system for 90%. With a 4K camera, {share(sharp['targets']['faa_share'])}"],
            ["People near a live propeller found", f"**{pct(props['events']['prop']['recall']['share'])}**", f"{props['events']['prop']['recall']['hits']} of {props['events']['prop']['recall']['n']}, in a separate test made for this rule"],
            ["Flags right on real clips", f"**{pct(right / flags)}**", f"{right} of {flags}, provisional labels that nobody has independently checked. These clips were not held out"],
        ]),
        f"**The propeller rule.** {prop_story(past, sim, props)}\n",
        "This is the third round. " + " ".join(f"Round {n}, on other video, found {pct(q['recall']['share'])}, had {pct(q['precision']['share'])} of its flags right and raised {q['false_per_hour']['rate']:.0f} false alarms an hour." for n, q in enumerate((x["events"]["all"] for x in past), 1)) + " After each round the faults were fixed, and then new video was made and scored once.\n",
        "**How good are the distances?** Error in the gap between two things, in metres, with a camera calibrated from taped points:\n",
        table(["Distance from the camera", "Middle error", "9 in 10 under", "True gap inside two error bars"],
              [[RANGE[k], d[k]["clearance"]["median"], d[k]["clearance"]["p90"], share(d[k]["within_two_sigma"], False)] for k in RANGE]),
        "Where the error bar is wider than a rule allows, there is no distance and no distance alert.\n",
        "**What is the smallest thing it reliably sees?** " + smallest(t) + " Dark things are easy and pavement-coloured things are hard."])


def smallest(t):
    wrench = next(v for k, v in t["items"].items() if "wrench" in k)["all"]
    if any(s["n"] and s["share"] >= .9 for s in t["by_pixels"].values()):
        return f"Things at least {smallest_reliable(t).split()[0]} pixels wide in the picture. How big that is depends on how far away they are. It found {wrench["hits"]} of {wrench["n"]} 20 cm wrenches."
    return f"None. No size reached 90%. It found {wrench["hits"]} of {wrench["n"]} 20 cm wrenches."


def hardware(b):
    top = next(r for r in b["detector"] if r["model"] == "yolo11m.pt" and r["size"] == 1280 and r["device"] != "cpu")
    slow = [r for r in b["detector"] if r["device"] == "cpu" and r["model"] == top["model"] and r["size"] == 1280]
    m = b["machine"]
    rows = [[f"{r['model'].removesuffix('.pt')}, {r['size']} px{' (used)' if r is top else ', no GPU' if r['device'] == 'cpu' else ''}", f"{r['ms']:.0f} ms", r["looks_per_second"], r["cameras_at_5"]] for r in b["detector"]]
    load = 5 * top["ms"] + 10 * b["rest"]["ms_per_frame"]
    return "\n".join([
        f"Measured on one computer, {m['chip']} with 8 GB ({m['device']}), by `./ramp bench`:\n",
        table(["Detector", "One look", "Looks a second", "Cameras at 5 looks a second, detector only"], rows),
        f"Everything else takes {b['rest']['ms_per_frame']:.0f} ms a frame. One 1080p camera at 10 frames and 5 looks a second keeps this computer busy for about {load / 10:.0f}% of the time, so **plan for an Apple M2 or equal for each camera**. Nothing smaller has been tried. "
        + (f"Without the GPU one look takes {slow[0]['ms'] / 1000:.1f} s, which is too slow for live video." if slow else ""),
    ])


def asked():
    from ramp_replay.core.config import load_site
    from ramp_replay.memory.answer import Memory
    from ramp_replay.store import Store

    site = load_site(ROOT / "config/site.yaml")
    memory, out = Memory(Store(ROOT / "data/ramp.db"), site["zone"]), []
    for q in QUESTIONS:
        a = memory.ask(q)
        out.append([q, a["text"]])
    return table(["Question", "Answer"], out)


def main():
    load = lambda n: json.loads((ROOT / "scorecard" / n).read_text())
    sim, real = load("simulated.json"), load("real.json")
    parts = dict(faa=pct(sim["targets"]["faa_share"]["share"]), numbers="\n" + numbers(sim, real, [load(f"simulated-round-{n}.json") for n in (1, 2)], load("propellers.json"), load("sharp.json")) + "\n", ask="\n" + asked(), bench="\n" + hardware(load("bench.json")) + "\n")
    text = (ROOT / "README.md").read_text()
    for name, new in parts.items():
        text, n = re.subn(rf"(<!--{name}-->).*?(<!--/-->)", lambda m, new=new: m[1] + new + m[2], text, count=1, flags=re.S)
        if n != 1:
            raise SystemExit(f"README.md has no marker for {name}")
    (ROOT / "README.md").write_text(text)
    print("README.md filled in")


if __name__ == "__main__":
    main()
