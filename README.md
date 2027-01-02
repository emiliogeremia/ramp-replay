# Ramp Replay

**A ramp camera that says what it saw, how sure it is, and where it is blind.**

Ramp Replay watches one fixed camera over an aircraft stand. It flags things a person should look at, times the turnaround, and keeps a record you can ask questions about. Everything runs on one computer, with no cloud account.

## Read this before anything else

- **Shadow mode only.** It flags things for a person to check. It is not certified or approved, and no airport uses it. It does not replace a Part 139 inspection, a FOD walk or anybody's decision.
- **The goal was 90% and it is not there.** On simulated video that was never used for tuning it found 75% of events (59 of 79), and 78% of its flags were right (59 of 76).
- **It has never run live on a real ramp.** Most numbers below come from a simulated ramp with exact truth. On two real time-lapse clips, 12 of 17 flags were right, by provisional labels that nobody has independently checked.
- **It is not a FOD detection system.** It found <!--faa-->47%<!--/--> of the FAA's runway FOD test items in simulation, and the FAA asks for 90%. It raises *possible* FOD, and the object can be a shadow.
- **The propeller rule still misses about one person in six.** It is the flag that matters most. In the main simulated test it found 16 of 20 people near a live propeller. In a separate simulated test for this rule it found 37 of 44, and raised 4 false flags in 40 minutes.
- **A vehicle that touches an aircraft can disappear.** In the main simulated test it found 19 of 29 vehicles that came too close. It missed the other 10 because the detector mostly drew one box around both.
- **It misses things.** Night, rain, glare and snow have not been tested at all.
- **Some faces get through.** Heads and plates are blurred before anything is saved, but only where the detector sees them.

The full list, with every loss, is in [SCORECARD.md](SCORECARD.md).

## Run it

```bash
./run.sh
```

You need `ffmpeg` and Python 3.11, 3.12 or 3.13, or `uv`. On a Mac: `brew install ffmpeg uv`. The first run downloads about 1 GB of packages and a detector, renders a simulated eight-minute shift, and opens the dashboard address. On an M2 Mac with a fast connection and empty caches that took 3 minutes 8 seconds, and the whole demo was filled in after 12 minutes 45 seconds.

The page opens while the computer is still watching the sample shift, so flags come in as it goes. Two weeks of simulated past shifts fill in behind it. The Accuracy page in the demo is worked out from those shifts, so it shows how the page works and not how good the system is. The held-out results are below.

## What it does

| | |
|---|---|
| **Flags** | A person near a live propeller, a vehicle too close to an aircraft, a person close to a moving aircraft, speeding, the wrong zone, possible FOD, and equipment left in the taxilane |
| **Measured distance** | Tape a few points on the pavement and click them. Every distance then has an error bar. Where the error is too big, it shows no number and raises no distance alert |
| **A queue for people** | Each flag has a picture, a place and a replay. A person says *real*, *false* or *expected*, and can acknowledge, assign or resolve it. Every answer becomes a labelled example |
| **Its own mistakes** | The false alarm rate is on the front page. To count misses, it picks random quiet half minutes for a person to watch |
| **Blind spots** | It paints test objects into its own picture, in memory, and maps where it would not notice them |
| **Turnarounds** | Arrival, engine off, first person, first vehicle and departure, each with its source. Targets, idle time and a shift summary |
| **Names** | Matches aircraft to ADS-B from your own receiver. Two aircraft on one address, old positions and aircraft without ADS-B are labelled, and never merged |
| **Ramp memory** | Ask about past shifts, see trends, and try a new limit on every past shift before you use it |
| **Running it** | Viewer, operator and admin accounts, an audit log that shows edits, retention, and a printable report |

### Ask it something

These are real answers from the simulated history in the demo. Your demo makes the same history.

<!--ask-->
| Question | Answer |
|---|---|
| Show every time a person was near a live propeller while it was raining | 32 times in 28.1 recorded hours. |
| How many people were in the taxilane last week? | 67 times in 14.1 recorded hours. |
| Longest turnaround in the last 7 days | Aircraft on Stand A3, 29 min 22 s from stop to moving off, Dec 10 13:03:17. |
| How many vehicles came close to an aircraft yesterday? | 19 times in 2.0 recorded hours. |
| Who was driving the truck? | I cannot answer that from the records: people are never identified, only counted as people in view. |
| Is the ramp safe? | I cannot answer that from the records: the records cannot judge what is safe. |
<!--/-->

It reads a small set of words: kinds of flags, people, vehicles, aircraft, zones, weather, engines and times. One word it does not know makes it refuse. It cannot say who a person was, whose fault something was, or whether the ramp is safe.

## How good is it?

<!--numbers-->
On 120 minutes of simulated video that was never used for tuning:

|  | Result | In words |
|---|---|---|
| Events found | **75%** | 59 of 79. The true figure is likely 64% to 83% |
| Flags that were right | **78%** | 59 of 76, likely 67% to 86% |
| False alarms an hour | **8.5** | 17 in 2.00 h of busy, staged traffic, likely 5.0 to 13.6 |
| FAA test items found | **47%** | 72 of 152. The FAA asks a runway system for 90%. With a 4K camera, 76% (115 of 152, likely 68% to 82%) |
| People near a live propeller found | **84%** | 37 of 44, in a separate test made for this rule |
| Flags right on real clips | **71%** | 12 of 17, provisional labels that nobody has independently checked. These clips were not held out |

**The propeller rule.** In the main test, round by round, it found 6 of 11, then 0 of 3, then 16 of 20 people near a live propeller. 40 extra minutes were made only for this rule, with people who walk up just before and just after the engine stops. There it found 84% (37 of 44, likely 71% to 92%), and 90% (37 of 41, likely 78% to 96%) of its flags were right. The engine stop is noticed after 4.2 s in the middle case.

This is the third round. Round 1, on other video, found 62%, had 54% of its flags right and raised 29 false alarms an hour. Round 2, on other video, found 77%, had 74% of its flags right and raised 7 false alarms an hour. After each round the faults were fixed, and then new video was made and scored once.

**How good are the distances?** Error in the gap between two things, in metres, with a camera calibrated from taped points:

| Distance from the camera | Middle error | 9 in 10 under | True gap inside two error bars |
|---|---|---|---|
| near, under 25 m | 0.62 | 1.01 | 97% (38 of 39) |
| middle, 25 to 40 m | 0.16 | 0.86 | 96% (1673 of 1739) |
| far, over 40 m | 0.3 | 1.84 | 97% (86 of 89) |

Where the error bar is wider than a rule allows, there is no distance and no distance alert.

**What is the smallest thing it reliably sees?** None. No size reached 90%. It found 1 of 12 20 cm wrenches. Dark things are easy and pavement-coloured things are hard.
<!--/-->

![The scorecard as a picture](proof/scorecard.png)

## Commands

`./ramp` runs everything else. `./ramp --help` lists it all.

| Command | What it does |
|---|---|
| `./ramp doctor` | Checks that everything needed is there |
| `./ramp ask "How many people were in the taxilane last week?"` | Asks the record |
| `./ramp report` | Prints the last shift |
| `./ramp report --html shift.html` | Saves it as a page to print |
| `./ramp backtest prop.limit=4` | Tries another limit on every past shift |
| `./ramp blind` | Prints the blind-spot map as numbers |
| `./ramp check --draw 10` | Draws ten quiet half minutes to watch |
| `./ramp export flags flags.csv` | Saves every flag |
| `./ramp export labels labels.zip` | Saves the labelled set |
| `./ramp pilot --template sheet.csv` | Makes an empty sheet for an observer |
| `./ramp user list` | Lists the accounts |
| `./ramp audit` | Shows the audit log and checks it |
| `./ramp purge` | Says what the retention rule would delete. Add `--yes` to delete it |
| `./ramp bench` | Times this computer |
| `./ramp evaluate quick` | Scores it on two short simulated clips |
| `.venv/bin/python -m pytest` | Runs the tests. Run `./run.sh` once before |

## Your own camera

You need written permission from the airport and an escort before you step on the ramp. The source is a video file or a camera address on your own network.

1. Copy the template, and put in the name, the time zone and the camera address.

   ```bash
   cp config/new-stand.yaml config/my-site.yaml
   ```

2. Save one picture to check the camera. It is not blurred, so delete it afterwards.

   ```bash
   ./ramp --site config/my-site.yaml --data data-my-site calibrate stand-1 --still still.png
   ```

3. Tape at least 6 spots on flat pavement, near and far, left and right, never in one line. Note x (to the right) and y (away from the camera) in metres. Tape 4 more and keep them for the test.
4. Open the dashboard, choose *Calibrate this camera*, and click each spot. The blue grid must lie flat on the pavement.

   ```bash
   ./ramp --site config/my-site.yaml --data data-my-site serve
   ```

5. Test it with the 4 other spots, in a file with the columns `px,py,x,y`. If the middle error is over 1 m, measure again.

   ```bash
   ./ramp --site config/my-site.yaml --data data-my-site calibrate stand-1 --test spots.csv
   ```

6. Draw the stand, the taxilane and the equipment box in the site file, and restart the dashboard. Never test near a running engine.

If the camera is bumped, the page says *camera moved* and distances stop until it is calibrated again.

## What it needs

<!--bench-->
Measured on one computer, Apple M2 with 8 GB (Apple GPU), by `./ramp bench`:

| Detector | One look | Looks a second | Cameras at 5 looks a second, detector only |
|---|---|---|---|
| yolo11n, 960 px | 17 ms | 60.2 | 12.04 |
| yolo11n, 1280 px | 21 ms | 47.9 | 9.57 |
| yolo11s, 960 px | 27 ms | 37.6 | 7.52 |
| yolo11s, 1280 px | 44 ms | 22.8 | 4.56 |
| yolo11m, 960 px | 65 ms | 15.4 | 3.07 |
| yolo11m, 1280 px (used) | 110 ms | 9.1 | 1.82 |
| yolo11n, 960 px, no GPU | 49 ms | 20.5 | 4.11 |
| yolo11n, 1280 px, no GPU | 87 ms | 11.6 | 2.31 |
| yolo11s, 960 px, no GPU | 97 ms | 10.4 | 2.07 |
| yolo11s, 1280 px, no GPU | 168 ms | 6.0 | 1.19 |
| yolo11m, 960 px, no GPU | 214 ms | 4.7 | 0.94 |
| yolo11m, 1280 px, no GPU | 377 ms | 2.7 | 0.53 |

Everything else takes 16 ms a frame. One 1080p camera at 10 frames and 5 looks a second keeps this computer busy for about 71% of the time, so **plan for an Apple M2 or equal for each camera**. Nothing smaller has been tried. Without the GPU one look takes 0.4 s, which is too slow for live video.
<!--/-->

## How it works

```
camera ─ detect ─ track in metres ─┬─ rules with error bars ─┐
   │                               ├─ turnaround steps       ├─ SQLite ─ web service ─ dashboard
   ├─ changes on the pavement ─────┤                         │              └─ memory, reports
   └─ camera health, blind spots   └─ ADS-B names, weather ──┘
```

| Folder in `ramp_replay` | What is in it |
|---|---|
| `ingest`, `vision` | Video and live cameras, detector, possible-FOD check, propeller and beacon clues, blurring, blind-spot map |
| `calibration`, `tracking` | Taped points to metres with error, and following things on the pavement |
| `rules`, `adsb`, `weather.py` | Flags, turnarounds, facts, names, METAR |
| `store`, `memory`, `reports` | The database, questions, trends, rule trials, miss checks, shift report, pilot scoring |
| `api`, `web`, `cli.py` | Web service, dashboard and commands |
| `sim`, `evaluation` | The simulated ramp, and the marking against truth |

The tables are defined in [ramp_replay/store/schema.py](ramp_replay/store/schema.py).

## More

- [SCORECARD.md](SCORECARD.md), every number and every loss
- Version 1, which worked in pixels on two time-lapse clips, is under the [v1-demo](https://github.com/emiliogeremia/ramp-replay/releases/tag/v1-demo) tag

Ramp cameras with software behind them already exist at larger airports. This is an open attempt at a small one, for small fields and flight schools, with its error rates in public.

## Licences

Ramp Replay is under [AGPL-3.0](LICENSE). The detector it uses, Ultralytics YOLO11, is AGPL-3.0 too, and its weights are downloaded on first use. Anyone who changes this program and lets others use it over a network has to offer them the changed source. The Inter typeface is under the [SIL Open Font License](ramp_replay/web/fonts/OFL.txt). The simulated ramp, its ADS-B and its weather are made by the code here. No airport footage is in this repository.

Built by Emilio Geremia.
