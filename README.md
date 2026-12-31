# Ramp Replay

Ramp Replay watches fixed-camera ramp footage and flags the things an operations officer would want to look at. It saves every flag in one timestamped log with a screenshot.

It is a weekend prototype. It is not certified, not safety-approved, and not used by any airport. It flags things for a person to check. It does not replace a human inspection.

![A proximity alert in the demo](output/linkedin-still-1.png)

## The problem

A ramp camera records hours of footage, and almost nobody has time to watch it. The useful parts are a few seconds long: a truck that came in too close, someone on foot in the wrong place, something left on the pavement, ten minutes where nobody was working on the aircraft. Ramp Replay tries to turn that footage into a short list a person can review.

## Run it

```bash
./run.sh
```

The first run installs the Python packages, which needs an internet connection. You also need `ffmpeg`, and either `uv` or Python 3.12. On a Mac: `brew install ffmpeg uv`.

Object detection is saved in `cache/`, so later runs skip it. On an Apple M2 with 8 GB of memory, detection took about a quarter of a second per frame, and the rest of a full run took about two minutes.

Useful options:

| Command | What it does |
|---|---|
| `./run.sh --no-video` | Writes the logs and graphics only |
| `./run.sh --camera camera-b` | Runs one camera from the config |
| `.venv/bin/python -m pytest` | Runs the tests |

## What comes out

Everything lands in `output/`:

| File | What it is |
|---|---|
| `ramp-replay-demo.mp4` | The finished demo, 1080p, about 59 seconds |
| `incident-log.md` | Every flag with its screenshot, for reading |
| `incident-log.csv` | The same log as a table |
| `turnaround-timeline.png` | One timeline per aircraft on a stand |
| `movement-diagram.png` | Every path on a dark background |
| `tracks.csv` | Time, track ID, class, x, y and confidence for every tracked box |
| `linkedin-still-1.png` to `3.png` | Stills for a carousel, all three with a real alert |

In `tracks.csv`, x and y are the pixel where the object meets the ground. Rows with confidence 0 are short gaps the tool filled in, and the `source` column says so.

## The five features

**1. Proximity alerts.** The tool flags a vehicle or person that gets too close to an aircraft, or two vehicles that get too close to each other. Both boxes turn red with a line between them. One event makes one log entry, with a start, an end and the closest approach. A parked service vehicle beside an aircraft is normal, so that alert only fires while one of the two is moving. The tug that is towing the aircraft is ignored too.

**2. Wrong-zone alerts.** You draw zones on the picture, and each zone has rules in the config file. The rules can flag a person or vehicle in a restricted area, a person on the stand while the aircraft moves, a vehicle crossing an empty stand, a vehicle leaving the service road, and equipment left on the stand after departure.

**3. Turnaround timing.** The tool notes when an aircraft arrives, stops, gets its first vehicle and first person, moves off and clears the stand. It also marks stretches where it saw no movement near the aircraft.

**4. Possible FOD.** The tool learns what the clear pavement looks like at the start of the video. It then flags an object that appears, sits still, and stays after the person or vehicle that was there has left. The log shows a zoomed before and after. The label is always "Possible FOD, check this".

**5. Incident log.** All of the above goes into one log, as a table and as a readable page with screenshots.

## What happened on the sample clips

The tool raised **17 flags**. Each one was then checked by eye against the footage. **16 were real**, meaning the objects really were that close, or really were in that zone, in the picture. **One was not.**

| Type | Flags | Real | Notes |
|---|---|---|---|
| Proximity | 11 | 10 | Incident 11 is wrong. A pickup overlaps the rectangle around the aircraft without clearly being near the aircraft |
| Wrong zone | 4 | 4 | Vehicles crossing an empty stand, and people on foot in the taxilane |
| Possible FOD | 2 | 2 | Both objects are safety cones that crews put down on purpose |

Three things to keep in mind when reading that table:

- Real does not mean dangerous. Most of these look like normal ramp work. The zones were drawn for this demo and are not either airport's markings or rules.
- There is no debris in either clip. The FOD feature was shown working on **safety cones**, not on debris.
- Only the flags that fired were checked. Nobody has gone through the footage to count what the tool missed, so there is no accuracy figure here.

Turnaround results, in video time:

| | Camera A | Camera B |
|---|---|---|
| Arrives | Already parked when the video starts | 3.7 s, stops at 4.5 s |
| First person near it | Unknown | 4.8 s |
| First vehicle near it | Unknown | 5.6 s (this is the vehicle in incident 11, so treat it with care) |
| Leaves | Moves off at 12.4 s, clear at 13.4 s | Still there when the video ends |
| Observed stand time | 13.4 s | 6.8 s |

Neither clip shows a whole turnaround from arrival to departure. A full turnaround, equipment left behind after departure, and a vehicle leaving the service road are only covered by tests on made-up tracks.

## Limits

- **Distance is not measured.** One uncalibrated camera cannot measure distance. The tool divides the gap in pixels by how tall a standing person looks at that depth, and calls the unit a person-height. It is a trigger for a person to look, not a safety distance.
- **Small debris is hard.** The FOD check needs an object with a clear colour difference from the pavement. A grey bolt on grey concrete will be missed, and one of the tests records that on purpose. It has not been tested on real debris, rain, or moving shadows from low sun.
- **Times are video time.** Both clips are time-lapses and the speed-up is unknown, so the seconds here are not real ramp seconds.
- **People lose their ID.** People jump a long way between time-lapse frames, so one person gets several numbers. Do not use the numbers to count people. An alert about a person can also be missed.
- **Boxes are rectangles.** An aircraft is not a rectangle, so a vehicle can look closer than it is. In Camera B the jet bridge hides the nose, and the box leaves it out.
- **A coupled tug and cart** is sometimes one box and sometimes two.
- **The settings were tuned on these two clips.** Expect to adjust them for a new camera.

## Model

The detector is Ultralytics YOLO11m with its stock COCO weights and no extra training. The smallest model, YOLO11n, was tried first. It ran faster, but its confidence on the aircraft was about 0.4 to 0.7, against 0.8 to 0.9 for YOLO11m. Frames are read at full 1920-pixel width because people on the ramp are small.

COCO has no class for ground equipment. Tugs, belt loaders and stair trucks are found as "car", "truck" or "bus" and shown as "Vehicle". The model does miss some of them.

Tracking uses ByteTrack from the Ultralytics package, followed by a clean-up step that rejoins broken tracks and smooths the boxes of objects that are standing still.

## Use your own camera

The camera has to be fixed. Zones, distance and timing all depend on it.

1. Put the video in `input/`.
2. In `config/config.yaml`, copy the `camera-b` block, rename it, and point `video` at your file.
3. Set `perspective`. Find two people standing at different depths and write down `[picture row of their feet, their height in pixels]` for each.
4. Set `pace` to `[[0, <length in seconds>, 1.0]]` to play at normal speed.
5. Set `fod_areas` to the open pavement you want watched.
6. Draw the zones (below), then run `./run.sh --camera <your-camera>`.

### Redraw the zones

```bash
.venv/bin/python -m ramp_replay.zone_tool camera-a
```

The first frame opens in a window, with the keys listed on screen. Click the corners of each zone. When you finish, the tool prints a block to paste into `config/config.yaml`. To check the result, this saves a picture with the zones drawn on it:

```bash
.venv/bin/python -m ramp_replay.zone_tool camera-a --preview
```

### Change the thresholds

Every threshold is in `config/config.yaml` with a comment beside it. The ones you are most likely to change:

| Setting | What it controls |
|---|---|
| `proximity.rules` → `max_gap` | How close is too close, in person-heights |
| `proximity.hold_s`, `release_s`, `repeat_s` | Debounce, so one event makes one alert |
| `zones.hold_s` | How long something must be in a zone before it counts |
| `fod.still_s` | How long an object must sit still before it is flagged |
| `turnaround.idle_s` | How long without movement counts as an idle gap |

## Cuts and speed in the demo

The demo uses both clips from start to finish, with nothing cut out. The speed changes: slower (down to 0.3 times) around events so they can be read, and faster (1.75 times) through quiet stretches. The last moment of Camera B is held almost still so the final flag can be read. The exact values are under `pace` in the config. The stand timer and all logged times stay in video time, so the timer runs slower or faster with the picture.

## What I would build next

1. **Calibrate the camera.** With four or more surveyed points on the pavement, picture positions become metres, and "too close" can mean a real distance.
2. **Train on ramp footage.** A labelled set of tugs, belt loaders, chocks, cones, crew and real debris, from several airports, in rain and at night.
3. **Measure it properly.** Label every event in a held-out set of footage, then report what the tool catches and what it misses.
4. **Handle small debris differently.** A closer or higher-resolution camera on the areas that matter, and a check across many frames.
5. **Use aircraft outlines, not rectangles.** This would remove the kind of false flag seen in incident 11.
6. **Run on real-time footage** of whole turnarounds, and compare the times with an actual ground crew log.

## Footage, fonts and licences

- **Camera A:** "Passenger plane preparing for takeoff", Mixkit clip 4083, <https://mixkit.co/free-stock-video/passenger-plane-preparing-for-takeoff-4083/>
- **Camera B:** "Airplane arriving at air terminal", Mixkit clip 4095, <https://mixkit.co/free-stock-video/airplane-arriving-at-air-terminal-4095/>
- Both are under the [Mixkit Stock Video Free License](https://mixkit.co/license/#videoFree), which allows use in personal and commercial projects, including social posts. The clips may not be resold or offered as stock footage.
- Airline and company logos are visible because they are in the original footage. None of those companies has any link to this project.
- **Inter** is used under the SIL Open Font License, included in `assets/fonts/OFL.txt`.
- **Ultralytics YOLO** is under AGPL-3.0. Check its terms before you publish or sell anything built on this code.
