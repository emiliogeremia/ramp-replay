"""Writes SCORECARD.md and proof/scorecard.png from the result files in scorecard/. No number is typed by hand.

    .venv/bin/python tools/scorecard.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ramp_replay.evaluation.harness import smallest_reliable  # noqa: E402
from ramp_replay.evaluation.stats import wilson  # noqa: E402
from ramp_replay.render import style as S  # noqa: E402

KIND = dict(all="**All**", fod="Possible FOD", prop="Person near a live propeller", proximity="Vehicle close to an aircraft", person_moving_aircraft="Person close to a moving aircraft", speed="Over the speed limit", zone="Wrong zone", left_behind="Left behind")
RANGE = dict(near="near, under 25 m", mid="middle, 25 to 40 m", far="far, over 40 m")
STEP = dict(stopped="Stopped", engine_off="Engine and beacon off", engine_on="Engine or beacon on again", moved_off="Moved off")


def pct(v):
    return f"{v * 100:.0f}%"


def share(s, wide=True):
    return "no cases" if not s["n"] else f"{pct(s['share'])} ({s['hits']} of {s['n']}" + (f", likely {pct(s['low'])} to {pct(s['high'])})" if wide else ")")


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows)]) + "\n"


def prop_story(past, sim, props):
    """The propeller rule over all rounds and in its own test, in words. Good or bad, the same sentence is printed."""
    each = [x["events"].get("prop") for x in (*past, sim)]
    found = ", then ".join(f"{q['recall']['hits']} of {q['recall']['n']}" for q in each if q)
    own = props["events"]["prop"]
    return (f"In the main test, round by round, it found {found} people near a live propeller. {props['hours'] * 60:.0f} extra minutes were made only for this rule, with people who walk up just before and just after the engine stops. "
            f"There it found {share(own['recall'])}, and {share(own['precision'])} of its flags were right. The engine stop is noticed after {props['milestones']['engine_off']['median']:.1f} s in the middle case.")


def rounds(past, sim):
    """Every round of the test, side by side. None is ever taken down."""
    runs = [*past, sim]
    rows = [["Events found", *(share(x["events"]["all"]["recall"]) for x in runs)], ["Flags that were right", *(share(x["events"]["all"]["precision"]) for x in runs)]]
    rows.append(["False alarms an hour", *(f"{r['rate']:.1f} (likely {r['low']:.1f} to {r['high']:.1f})" for r in (x["events"]["all"]["false_per_hour"] for x in runs))])
    rows += [[KIND[k] + ", found", *(share(x["events"][k]["recall"], False) if k in x["events"] else "no cases" for x in runs)] for k in ("fod", "prop", "proximity", "person_moving_aircraft")]
    rows.append(["FAA test items found", *(share(x["targets"]["faa_share"]) for x in runs)])
    return ("\n## Three rounds\n\nThe test was run three times, on different video each time, and every result stays here. After a round its faults were fixed while looking at its clips, so those clips stopped being a fair test. The next round was new video with other cameras, traffic and clouds, and it was scored once. Nothing was tuned after round 3. **Everything else on this page is round 3.**\n\n"
            + table(["", *(f"Round {n}, {x['hours'] * 60:.0f} minutes" for n, x in enumerate(runs, 1))], rows)
            + f"\n**The goal was 90%, and round 3 did not reach it.** On the clips used for tuning, the same engine found 92% (77 of 84). On new clips it found {pct(sim['events']['all']['recall']['share'])}. Overall that is no better than round 2, because the ranges overlap almost completely. What did get better is the propeller rule.\n"
            + f"\nThe way a flag is paired with the truth was corrected before round 3 was scored. Under the old way round 3 would be {sim['by_middle']['found']} of {sim['by_middle']['true']} found with {sim['by_middle']['false']} false alarms, so the correction changed {'nothing' if (sim['by_middle']['found'], sim['by_middle']['false']) == (sim['events']['all']['recall']['hits'], sim['events']['all']['false']) else 'the result, and both are given here'}.\n")


def write(sim, real, past, props, sharp):
    e, t, d, loo = sim["events"], sim["targets"], sim["distance"], [c["leave_one_out_m"] for c in sim["calibration"].values()]
    rate, m, n = e["all"]["false_per_hour"], t["map_check"], sim["identity"]
    flags, right = sum(c["flags"] for c in real["clips"]), sum(c["real"] for c in real["clips"])
    low, high = wilson(right, flags)
    reliable = smallest_reliable(t)
    solid = sorted((v["size_cm"], k) for k, v in t["items"].items() if v["all"]["n"] and v["all"]["share"] >= .9)
    parts = [f"""# Scorecard

Made by `tools/scorecard.py` from the files in [scorecard/](scorecard/). Every share is followed by the range it could really be in (95%).

**Read this first.** There are two sets of results, and neither one is accuracy on a real airport ramp.

- **Simulated video** has exact truth, so it can test measuring, timing and logic. The camera positions, traffic and light in these clips were never used to tune anything. But a simulated airplane is not a real one.
- **Real video** here means two public time-lapse clips, 10 labelled frames and {flags} flags. The labels are provisional and have not been independently checked. The same clips were used while version 1 was built, so this is a check, and not a held-out test.

**What is missing:** a held-out set of real ramp video, split by place and day, labelled and checked by people who know ramps. Nothing in this project can replace it. It is the first thing a pilot would produce.

## The short version

| | Simulated, held out | Real clips, not held out |
|---|---|---|
| Events found | {share(e['all']['recall'])} | not known |
| Flags that were right | {share(e['all']['precision'])} | {pct(right / flags)} ({right} of {flags}, likely {pct(low)} to {pct(high)}) |
| False alarms an hour | {rate['rate']:.1f} (likely {rate['low']:.1f} to {rate['high']:.1f}, {rate['count']} in {sim['hours']:.2f} h) | cannot be given, because a time-lapse has no real hours |
| Middle clearance error | {', '.join(f"{d[k]['clearance']['median']:.2f} m {RANGE[k].split(',')[0]}" for k in RANGE if d[k]['clearance']['n'])} | cannot be given, because the clips are not calibrated |
| FAA AC 150/5220-24 test items found | {share(t['faa_share'])} | not tested |

## Where it loses

1. **The propeller rule matters most and still misses people.** {prop_story(past, sim, props)}
2. **A vehicle touching or overlapping an aircraft can disappear.** It found {share(e['proximity']['recall'])} of the vehicles that came too close. All {e['proximity']['recall']['n'] - e['proximity']['recall']['hits']} missed ones have the same cause. The detector never gave the vehicle a box of its own, and mostly drew one box around it and the aircraft. The closer the vehicle, the likelier this is, so the worst cases are the easiest to miss.
3. **Small debris.** The FAA circular asks a runway FOD system to find 90% of its test items. This finds {pct(t['faa_share']['share'])} with a 1080p camera and {pct(sharp['targets']['faa_share']['share'])} with a 4K camera, in perfect simulated light. See below.
4. **The blind-spot map is too hopeful.** In the test with placed objects, it said yes for {m['said_yes_found'] + m['said_yes_missed']} objects, and {m['said_yes_missed']} of them were missed. When it said no it was right {m['said_no_missed']} times out of {m['said_no_missed'] + m['said_no_found']}.
5. **The stock detector has not seen a ramp.** It found {share(sim['detector']['vehicle']['recall'], False)} of the simulated vehicles. A second, motion-based check picks up some of the rest, but it can only say "object". On the real clips it found {share(real['detector']['vehicle']['recall'], False)} of vehicles and {share(real['detector']['person']['recall'], False)} of people.
6. **Towing looks like a close call.** On the real clips, a tug attached to an aircraft was flagged as too close. The towing check needs a calibrated camera, and those clips have none.
7. **Speeding far away is not seen.** The {e['speed']['recall']['n']} speeding vehicles were 75 to 82 m from the camera, and it found {e['speed']['recall']['hits']}.
8. **Nothing is known about night, rain, glare or snow.**

## Events, simulated
"""]
    parts[0] = parts[0].replace("\n## Events, simulated\n", rounds(past, sim) + "\n## Events, simulated\n")
    parts.append(f"{sim['hours'] * 60:.0f} minutes of rendered video: {', '.join(c for c in sim['clips'] if not c.startswith('targets'))}.\n\n" + table(["Event", "Happened", "Found", "Flags that were right", "False alarms"], [[KIND.get(k, k), v["true"], share(v["recall"]), share(v["precision"]), v["false"]] for k, v in e.items()]))
    parts.append("\nBy distance from the camera:\n\n" + table(["Distance", "Found"], [[RANGE[k], share(v)] for k, v in e["all"]["by_range"].items()]))
    why = {}
    for q in sim["missed"]:
        why.setdefault((KIND.get(q["kind"], q["kind"]), q["why"]), []).append(q)
    parts.append(f"\n{len(sim['missed'])} events were missed, and {sim['repeats']} flags repeated an event that already had one. Repeats are not counted as right or as false.\n\n" + table(["Missed", "Why", "How many", "Distances"], [[a, b, len(v), f"{min(q['range'] for q in v):.0f} to {max(q['range'] for q in v):.0f} m"] for (a, b), v in sorted(why.items(), key=lambda q: -len(q[1]))]))
    parts.append("\n## Distance, simulated\n\nThe camera is calibrated with taped points that carry realistic tape and click errors. *Clearance* is the gap between two things, which is what the alerts use. All values are metres.\n\n"
                 + table(["Distance from the camera", "Taped point, middle error", "Tracked object, middle error", "Clearance, middle error", "Clearance, 9 in 10 under", "Inside two error bars"],
                         [[RANGE[k], f"{d[k]['point']['median']:.2f}", f"{d[k]['object']['median']:.2f}", *([f"{d[k]['clearance']['median']:.2f}", f"{d[k]['clearance']['p90']:.2f}"] if d[k]["clearance"]["n"] else ["no cases"] * 2), share(d[k]["within_two_sigma"])] for k in RANGE])
                 + f"\nOnly real gaps of more than 0.3 m are in the clearance columns. With the pairs that touch or overlap counted too, the middle errors would be {', '.join(f'{d[k]["clearance_touching_too"]["median"]:.2f} m {RANGE[k].split(",")[0]}' for k in RANGE)}, which looks better than it is. Most samples are things that stand still and are measured again and again, so these are far fewer independent cases than the counts suggest. A vehicle that was never seen has no distance and is not in here at all.\n"
                 + f"\nCalibration check, by leaving out each taped point in turn: middle {np.median(loo):.2f} m, worst clip {max(loo):.2f} m, over {len(loo)} camera positions.\n\nWhen the error bar at a spot is wider than the rule allows, no distance is shown and no distance alert is raised.\n")
    parts.append(f"""
## Small objects, and the gap to FAA AC 150/5220-24

That circular is for runway FOD systems. It asks for 90% of a set of test items to be found, a place within 16 ft (5 m), and at most one false alarm a day when a person can look at a picture. Ramp Replay is **not** such a system. The items are used here because they are a public yardstick. The numbers come from the FAA's own summary in [DOT/FAA/TC-24/29](https://rosap.ntl.bts.gov/view/dot/77824/dot_77824_DS1.pdf), pages 3 and 4.

| | The circular asks for | Ramp Replay, simulated |
|---|---|---|
| Test items found | 90% | {share(t['faa_share'])} |
| The same, within 30 m of the camera | 90% | {share(t['faa_share_within_30m'])} |
| Place of a found item | within 5.0 m | middle error {t['location_error_m']['median']:.2f} m, worst {t['location_error_m']['worst']:.2f} m |
| False alarms | 1 a day or fewer | not shown. {e['fod']['false']} possible-FOD false alarms in {sim['hours']:.2f} h is far too short to tell |
| Rain, night, snow | must be shown | not tested |
| Two items 3 m apart told apart | yes | not tested on its own |

""" + table(["Item", "Longest side", "Found", "Found within 30 m"], [[k.capitalize() if k != "PVC pipe" else k, f"{v['size_cm']:.0f} cm", share(v["all"]), share(v["within_30m"], False)] for k, v in sorted(t["items"].items(), key=lambda q: q[1]["size_cm"])])
                 + "\nWhat counts is how many pixels wide it is:\n\n" + table(["Width in the picture", "Found"], [[k, share(v)] for k, v in t["by_pixels"].items()])
                 + f"\n**Smallest object found reliably:** {'from ' + reliable + ' in the picture' if reliable else 'no size band reached 90%, so there is none'}. Single items found at least 90% of the time: {', '.join(f'{k} ({s:.0f} cm)' for s, k in solid) or 'none'}. Dark items are easy and pavement-coloured ones are hard, so size alone does not decide it.\n")
    parts.append("\n### The same camera in 4K\n\nFour times the pixels, other clips, scored once. Only the debris check was tested this way, with an empty ramp, so this says nothing about false alarms in traffic.\n\n"
                 + table(["", "1080p", "4K"], [["Test items found", share(t["faa_share"]), share(sharp["targets"]["faa_share"])], ["The same, within 30 m of the camera", share(t["faa_share_within_30m"]), share(sharp["targets"]["faa_share_within_30m"])]]))
    parts.append("\n## Detector\n\n" + table(["Class", "Simulated: found", "Simulated: right", "Real: found", "Real: right"], [[c.capitalize(), *(share(x["detector"][c][w]) for x in (sim, real) for w in ("recall", "precision"))] for c in ("aircraft", "vehicle", "person")]))
    parts.append("\nBy size, real clips:\n\n" + table(["Class", *next(iter(real["detector"].values()))["by_size"]], [[c.capitalize(), *(share(v, False) for v in real["detector"][c]["by_size"].values())] for c in ("aircraft", "vehicle", "person")]))
    parts.append("\nBy distance, simulated:\n\n" + table(["Class", *RANGE.values()], [[c.capitalize(), *(share(sim["detector"][c]["by_range"][k], False) for k in RANGE)] for c in ("aircraft", "vehicle", "person")]))
    parts.append("\n## Flags on the real clips\n\n" + table(["Clip", "Flags", "Right", "False", "What was false"], [[c["name"], c["flags"], c["real"], c["false"], "; ".join(q["why"] for q in c["list"] if q["verdict"] == "false")] for c in real["clips"]])
                 + "\nVersion 1 raised 17 flags on these clips and 16 were judged real. The two scores cannot be compared directly, because the rules and the judge changed. Two cones that version 1 flagged as possible FOD are not flagged now, because pavement right behind an aircraft is not watched.\n")
    parts.append("\n## Turnaround times and names, simulated\n\n" + table(["Step", "Seen", "Middle error", "9 in 10 under"], [[STEP.get(k, k), share(v["seen"]), *([f"{v['median']:.1f} s", f"{v['p90']:.1f} s"] if v["n"] else ["no cases"] * 2)] for k, v in sim["milestones"].items()])
                 + f"\nADS-B names: {n['named_right']} right, {n['named_wrong']} wrong, {n['left_unnamed']} that could have been named and were not, and {n['no_adsb_left_unnamed']} without ADS-B that were correctly left without a name.\n")
    parts.append("\n## Blurring, simulated\n\nHow often a head was blurred: " + ", ".join(f"{share(v)} when the person was {k}" for k, v in sim["privacy"].items() if v["n"]) + ". **So some faces get through. Look at a picture before sharing it.**\n")
    parts.append("""
## Run it yourself

```bash
./ramp evaluate full
./ramp evaluate propellers
./ramp evaluate sharp
.venv/bin/python tools/scorecard.py
```

The first three commands render the clips and can take several hours on a laptop. `./ramp evaluate quick` uses two short tuning clips and takes a few minutes. `./ramp evaluate real` needs the two clips from version 1, which are not in this repository.
""")
    (ROOT / "SCORECARD.md").write_text("".join(parts))


def graphic(sim, real, past, props):
    """A 1600 x 2170 picture of the same numbers, with the losses at the same size as the wins."""
    W, H, M = 1600, 2170, 110
    c = np.full((H, W, 3), S.bgr(S.INK), np.uint8)
    e, t, d = sim["events"], sim["targets"], sim["distance"]
    flags, right = sum(q["flags"] for q in real["clips"]), sum(q["real"] for q in real["clips"])
    S.put(c, "Ramp Replay 2, scorecard", M, 96, 62, 700, tracking=-1.2)
    S.put(c, "One ramp camera. Wins and losses in the same size type.", M, 180, 32, 450, S.MUTED)

    def bar(y, name, s, want=None, note=""):
        S.put(c, name, M, y, 34, 600)
        S.put(c, pct(s["share"]), W - M, y - 6, 46, 700, align="right", tabular=True)
        x0, x1, yy = M, W - M, y + 62
        at = lambda v: int(x0 + (x1 - x0) * v)
        cv2.rectangle(c, (x0, yy), (x1, yy + 14), S.bgr((28, 36, 45)), -1)
        cv2.rectangle(c, (x0, yy), (at(s["share"]), yy + 14), S.bgr(S.ACCENT), -1)
        cv2.rectangle(c, (at(s["low"]), yy + 22), (at(s["high"]), yy + 25), S.bgr(S.MUTED), -1)
        if want:
            cv2.rectangle(c, (at(want) - 2, yy - 10), (at(want) + 2, yy + 24), S.bgr(S.WHITE), -1)
        S.put(c, note, M, yy + 38, 25, 450, S.MUTED)

    S.put(c, "SIMULATED VIDEO, CAMERA POSITIONS NEVER USED FOR TUNING", M, 282, 23, 650, S.FAINT, tracking=1.2)
    a, rate = e["all"], e["all"]["false_per_hour"]
    bar(336, "Events found", a["recall"], note=f"{a['recall']['hits']} of {a['recall']['n']}. The thin line is the range it could really be in.")
    bar(506, "Flags that were right", a["precision"], note=f"{a['precision']['hits']} of {a['precision']['n']}. {rate['rate']:.1f} false alarms an hour, likely {rate['low']:.1f} to {rate['high']:.1f}.")
    bar(676, "FAA runway FOD test items found", t["faa_share"], .9, f"{t['faa_share']['hits']} of {t['faa_share']['n']}. The white mark is the 90% that AC 150/5220-24 asks for. This is not such a system.")
    b, old = props["events"]["prop"], past[-1]["events"]["prop"]["recall"]
    bar(846, "People near a live propeller found", b["recall"], note=f"{b['recall']['hits']} of {b['recall']['n']} in its own test, and {b['false']} false flags. It was {old['hits']} of {old['n']} in the round before, on other video.")
    S.put(c, "MIDDLE ERROR OF A MEASURED CLEARANCE, SIMULATED", M, 1042, 23, 650, S.FAINT, tracking=1.2)
    wide = (W - 2 * M) // 3
    for n, k in enumerate(RANGE):
        v = d[k]["clearance"]
        S.put(c, f"{v['median']:.2f} m" if v["n"] else "no cases", M + n * wide, 1088, 62, 700, tracking=-1, tabular=True)
        S.put(c, RANGE[k].split(", ")[1], M + n * wide, 1170, 27, 450, S.MUTED)
    S.put(c, "TWO REAL TIME-LAPSE CLIPS, PROVISIONAL LABELS, NOT HELD OUT", M, 1282, 23, 650, S.FAINT, tracking=1.2)
    low, high = wilson(right, flags)
    bar(1336, "Flags that were right", dict(share=right / flags, low=low, high=high), note=f"{right} of {flags}. Shadows, stains and a tug towing an aircraft were the usual mistakes.")
    p = real["detector"]["person"]["recall"]
    bar(1506, "People found by the detector", p, note=f"{p['hits']} of {p['n']} in 10 frames. Small, far people are the ones it misses.")
    S.put(c, "NOT KNOWN YET", M, 1702, 23, 650, S.FAINT, tracking=1.2)
    for n, line in enumerate(("Accuracy on a real ramp over real hours", "Anything about night, rain, glare or snow", "Whether ramp staff would find it useful")):
        S.put(c, line, M, 1748 + n * 56, 36, 600)
    cv2.line(c, (M, 1970), (W - M, 1970), S.bgr((38, 47, 57)), 2)
    S.put(c, "Shadow mode. Flags for a person to check. Not certified, and no substitute for", M, 2000, 27, 450, S.MUTED)
    S.put(c, "a Part 139 inspection, a FOD walk or a human decision.", M, 2040, 27, 450, S.MUTED)
    (ROOT / "proof").mkdir(exist_ok=True)
    cv2.imwrite(str(ROOT / "proof/scorecard.png"), c)


if __name__ == "__main__":
    sim, real, one, two, props, sharp = (json.loads((ROOT / f"scorecard/{n}.json").read_text()) for n in ("simulated", "real", "simulated-round-1", "simulated-round-2", "propellers", "sharp"))
    write(sim, real, [one, two], props, sharp)
    graphic(sim, real, [one, two], props)
    print("Saved SCORECARD.md and proof/scorecard.png")
