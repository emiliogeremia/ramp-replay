# Scorecard

Made by `tools/scorecard.py` from the files in [scorecard/](scorecard/). Every share is followed by the range it could really be in (95%).

**Read this first.** There are two sets of results, and neither one is accuracy on a real airport ramp.

- **Simulated video** has exact truth, so it can test measuring, timing and logic. The camera positions, traffic and light in these clips were never used to tune anything. But a simulated airplane is not a real one.
- **Real video** here means two public time-lapse clips, 10 labelled frames and 17 flags. The labels are provisional and have not been independently checked. The same clips were used while version 1 was built, so this is a check, and not a held-out test.

**What is missing:** a held-out set of real ramp video, split by place and day, labelled and checked by people who know ramps. Nothing in this project can replace it. It is the first thing a pilot would produce.

## The short version

| | Simulated, held out | Real clips, not held out |
|---|---|---|
| Events found | 75% (59 of 79, likely 64% to 83%) | not known |
| Flags that were right | 78% (59 of 76, likely 67% to 86%) | 71% (12 of 17, likely 47% to 87%) |
| False alarms an hour | 8.5 (likely 5.0 to 13.6, 17 in 2.00 h) | cannot be given, because a time-lapse has no real hours |
| Middle clearance error | 0.62 m near, 0.16 m middle, 0.30 m far | cannot be given, because the clips are not calibrated |
| FAA AC 150/5220-24 test items found | 47% (72 of 152, likely 40% to 55%) | not tested |

## Where it loses

1. **The propeller rule matters most and still misses people.** In the main test, round by round, it found 6 of 11, then 0 of 3, then 16 of 20 people near a live propeller. 40 extra minutes were made only for this rule, with people who walk up just before and just after the engine stops. There it found 84% (37 of 44, likely 71% to 92%), and 90% (37 of 41, likely 78% to 96%) of its flags were right. The engine stop is noticed after 4.2 s in the middle case.
2. **A vehicle touching or overlapping an aircraft can disappear.** It found 66% (19 of 29, likely 47% to 80%) of the vehicles that came too close. All 10 missed ones have the same cause. The detector never gave the vehicle a box of its own, and mostly drew one box around it and the aircraft. The closer the vehicle, the likelier this is, so the worst cases are the easiest to miss.
3. **Small debris.** The FAA circular asks a runway FOD system to find 90% of its test items. This finds 47% with a 1080p camera and 76% with a 4K camera, in perfect simulated light. See below.
4. **The blind-spot map is too hopeful.** In the test with placed objects, it said yes for 159 objects, and 48 of them were missed. When it said no it was right 39 times out of 41.
5. **The stock detector has not seen a ramp.** It found 2% (47 of 2541) of the simulated vehicles. A second, motion-based check picks up some of the rest, but it can only say "object". On the real clips it found 96% (43 of 45) of vehicles and 84% (37 of 44) of people.
6. **Towing looks like a close call.** On the real clips, a tug attached to an aircraft was flagged as too close. The towing check needs a calibrated camera, and those clips have none.
7. **Speeding far away is not seen.** The 3 speeding vehicles were 75 to 82 m from the camera, and it found 0.
8. **Nothing is known about night, rain, glare or snow.**

## Three rounds

The test was run three times, on different video each time, and every result stays here. After a round its faults were fixed while looking at its clips, so those clips stopped being a fair test. The next round was new video with other cameras, traffic and clouds, and it was scored once. Nothing was tuned after round 3. **Everything else on this page is round 3.**

|  | Round 1, 69 minutes | Round 2, 60 minutes | Round 3, 120 minutes |
|---|---|---|---|
| Events found | 62% (39 of 63, likely 50% to 73%) | 77% (20 of 26, likely 58% to 89%) | 75% (59 of 79, likely 64% to 83%) |
| Flags that were right | 54% (39 of 72, likely 43% to 65%) | 74% (20 of 27, likely 55% to 87%) | 78% (59 of 76, likely 67% to 86%) |
| False alarms an hour | 28.7 (likely 19.8 to 40.3) | 7.0 (likely 2.8 to 14.4) | 8.5 (likely 5.0 to 13.6) |
| Possible FOD, found | 96% (25 of 26) | 100% (9 of 9) | 83% (15 of 18) |
| Person near a live propeller, found | 55% (6 of 11) | 0% (0 of 3) | 80% (16 of 20) |
| Vehicle close to an aircraft, found | 0% (0 of 15) | 62% (5 of 8) | 66% (19 of 29) |
| Person close to a moving aircraft, found | 0% (0 of 3) | no cases | 100% (1 of 1) |
| FAA test items found | 44% (67 of 152, likely 36% to 52%) | 45% (69 of 152, likely 38% to 53%) | 47% (72 of 152, likely 40% to 55%) |

**The goal was 90%, and round 3 did not reach it.** On the clips used for tuning, the same engine found 92% (77 of 84). On new clips it found 75%. Overall that is no better than round 2, because the ranges overlap almost completely. What did get better is the propeller rule.

The way a flag is paired with the truth was corrected before round 3 was scored. Under the old way round 3 would be 59 of 79 found with 17 false alarms, so the correction changed nothing.

## Events, simulated
120 minutes of rendered video: third-1, third-2, third-3, third-4, third-5, third-6.

| Event | Happened | Found | Flags that were right | False alarms |
|---|---|---|---|---|
| **All** | 79 | 75% (59 of 79, likely 64% to 83%) | 78% (59 of 76, likely 67% to 86%) | 17 |
| Possible FOD | 18 | 83% (15 of 18, likely 61% to 94%) | 68% (15 of 22, likely 47% to 84%) | 7 |
| Person close to a moving aircraft | 1 | 100% (1 of 1, likely 21% to 100%) | 50% (1 of 2, likely 10% to 90%) | 1 |
| Person near a live propeller | 20 | 80% (16 of 20, likely 58% to 92%) | 89% (16 of 18, likely 67% to 97%) | 2 |
| Vehicle close to an aircraft | 29 | 66% (19 of 29, likely 47% to 80%) | 86% (19 of 22, likely 67% to 95%) | 3 |
| Over the speed limit | 3 | 0% (0 of 3, likely 0% to 56%) | 0% (0 of 2, likely 0% to 66%) | 2 |
| Wrong zone | 8 | 100% (8 of 8, likely 68% to 100%) | 80% (8 of 10, likely 49% to 94%) | 2 |

By distance from the camera:

| Distance | Found |
|---|---|
| near, under 25 m | 88% (7 of 8, likely 53% to 98%) |
| middle, 25 to 40 m | 78% (42 of 54, likely 65% to 87%) |
| far, over 40 m | 59% (10 of 17, likely 36% to 78%) |

20 events were missed, and 15 flags repeated an event that already had one. Repeats are not counted as right or as false.

| Missed | Why | How many | Distances |
|---|---|---|---|
| Vehicle close to an aircraft | never seen | 7 | 32 to 55 m |
| Person near a live propeller | seen, but not flagged | 4 | 32 to 36 m |
| Vehicle close to an aircraft | seen, but not flagged | 3 | 37 to 56 m |
| Over the speed limit | never seen | 3 | 75 to 82 m |
| Possible FOD | seen, but not flagged | 3 | 19 to 31 m |

## Distance, simulated

The camera is calibrated with taped points that carry realistic tape and click errors. *Clearance* is the gap between two things, which is what the alerts use. All values are metres.

| Distance from the camera | Taped point, middle error | Tracked object, middle error | Clearance, middle error | Clearance, 9 in 10 under | Inside two error bars |
|---|---|---|---|---|---|
| near, under 25 m | 0.08 | 0.09 | 0.62 | 1.01 | 97% (38 of 39, likely 87% to 100%) |
| middle, 25 to 40 m | 0.13 | 0.30 | 0.16 | 0.86 | 96% (1673 of 1739, likely 95% to 97%) |
| far, over 40 m | 0.43 | 0.32 | 0.30 | 1.84 | 97% (86 of 89, likely 91% to 99%) |

Only real gaps of more than 0.3 m are in the clearance columns. With the pairs that touch or overlap counted too, the middle errors would be 0.62 m near, 0.13 m middle, 0.08 m far, which looks better than it is. Most samples are things that stand still and are measured again and again, so these are far fewer independent cases than the counts suggest. A vehicle that was never seen has no distance and is not in here at all.

Calibration check, by leaving out each taped point in turn: middle 0.17 m, worst clip 0.41 m, over 8 camera positions.

When the error bar at a spot is wider than the rule allows, no distance is shown and no distance alert is raised.

## Small objects, and the gap to FAA AC 150/5220-24

That circular is for runway FOD systems. It asks for 90% of a set of test items to be found, a place within 16 ft (5 m), and at most one false alarm a day when a person can look at a picture. Ramp Replay is **not** such a system. The items are used here because they are a public yardstick. The numbers come from the FAA's own summary in [DOT/FAA/TC-24/29](https://rosap.ntl.bts.gov/view/dot/77824/dot_77824_DS1.pdf), pages 3 and 4.

| | The circular asks for | Ramp Replay, simulated |
|---|---|---|
| Test items found | 90% | 47% (72 of 152, likely 40% to 55%) |
| The same, within 30 m of the camera | 90% | 48% (23 of 48, likely 34% to 62%) |
| Place of a found item | within 5.0 m | middle error 0.25 m, worst 0.84 m |
| False alarms | 1 a day or fewer | not shown. 7 possible-FOD false alarms in 2.00 h is far too short to tell |
| Rain, night, snow | must be shown | not tested |
| Two items 3 m apart told apart | yes | not tested on its own |

| Item | Longest side | Found | Found within 30 m |
|---|---|---|---|
| Metal cylinder | 4 cm | 0% (0 of 14, likely 0% to 22%) | 0% (0 of 6) |
| Lug nut | 4 cm | 8% (1 of 12, likely 2% to 35%) | 14% (1 of 7) |
| Golf ball | 4 cm | 7% (1 of 14, likely 1% to 32%) | 33% (1 of 3) |
| Deep socket | 5 cm | 17% (2 of 12, likely 5% to 45%) | 0% (0 of 5) |
| Concrete chunk | 10 cm | 71% (10 of 14, likely 45% to 88%) | 100% (4 of 4) |
| Light fixture part | 10 cm | 93% (13 of 14, likely 68% to 99%) | 100% (3 of 3) |
| Tyre rubber | 10 cm | 100% (12 of 12, likely 76% to 100%) | 100% (4 of 4) |
| Fuel cap | 10 cm | 92% (11 of 12, likely 65% to 98%) | 100% (4 of 4) |
| Crescent wrench | 20 cm | 8% (1 of 12, likely 2% to 35%) | 25% (1 of 4) |
| Metal strip | 20 cm | 42% (5 of 12, likely 19% to 68%) | 50% (2 of 4) |
| Hydraulic line | 20 cm | 83% (10 of 12, likely 55% to 95%) | 100% (2 of 2) |
| PVC pipe | 20 cm | 50% (6 of 12, likely 25% to 75%) | 50% (1 of 2) |
| Foam block | 30 cm | 83% (10 of 12, likely 55% to 95%) | 50% (2 of 4) |
| Clipboard | 32 cm | 83% (10 of 12, likely 55% to 95%) | 75% (3 of 4) |
| Shop rag | 38 cm | 83% (10 of 12, likely 55% to 95%) | 83% (5 of 6) |
| Tow bar | 110 cm | 92% (11 of 12, likely 65% to 98%) | 0% (0 of 1) |

What counts is how many pixels wide it is:

| Width in the picture | Found |
|---|---|
| 0 to 2 px | 4% (1 of 28, likely 1% to 18%) |
| 2 to 4 px | 51% (26 of 51, likely 38% to 64%) |
| 4 to 6 px | 86% (18 of 21, likely 65% to 95%) |
| 6 to 9 px | 49% (17 of 35, likely 33% to 64%) |
| 9 to 15 px | 78% (29 of 37, likely 63% to 89%) |
| 15 to 200 px | 79% (22 of 28, likely 60% to 90%) |

**Smallest object found reliably:** no size band reached 90%, so there is none. Single items found at least 90% of the time: fuel cap (10 cm), light fixture part (10 cm), tyre rubber (10 cm), tow bar (110 cm). Dark items are easy and pavement-coloured ones are hard, so size alone does not decide it.

### The same camera in 4K

Four times the pixels, other clips, scored once. Only the debris check was tested this way, with an empty ramp, so this says nothing about false alarms in traffic.

|  | 1080p | 4K |
|---|---|---|
| Test items found | 47% (72 of 152, likely 40% to 55%) | 76% (115 of 152, likely 68% to 82%) |
| The same, within 30 m of the camera | 48% (23 of 48, likely 34% to 62%) | 80% (44 of 55, likely 68% to 88%) |

## Detector

| Class | Simulated: found | Simulated: right | Real: found | Real: right |
|---|---|---|---|---|
| Aircraft | 96% (18094 of 18922, likely 95% to 96%) | 99% (18094 of 18223, likely 99% to 99%) | 73% (11 of 15, likely 48% to 89%) | 79% (11 of 14, likely 52% to 92%) |
| Vehicle | 2% (47 of 2541, likely 1% to 2%) | 96% (48 of 50, likely 86% to 99%) | 96% (43 of 45, likely 85% to 99%) | 96% (43 of 45, likely 85% to 99%) |
| Person | 30% (890 of 2974, likely 28% to 32%) | 100% (965 of 966, likely 99% to 100%) | 84% (37 of 44, likely 71% to 92%) | 100% (37 of 37, likely 91% to 100%) |

By size, real clips:

| Class | under 40 px tall | 40 to 80 px | 80 px and up |
|---|---|---|---|
| Aircraft | 0% (0 of 1) | 100% (1 of 1) | 77% (10 of 13) |
| Vehicle | 100% (6 of 6) | 83% (5 of 6) | 97% (32 of 33) |
| Person | 44% (4 of 9) | 93% (27 of 29) | 100% (6 of 6) |

By distance, simulated:

| Class | near, under 25 m | middle, 25 to 40 m | far, over 40 m |
|---|---|---|---|
| Aircraft | no cases | 97% (14585 of 15035) | 90% (3509 of 3887) |
| Vehicle | 0% (0 of 139) | 0% (1 of 2114) | 16% (46 of 288) |
| Person | 36% (395 of 1099) | 24% (408 of 1727) | 59% (87 of 148) |

## Flags on the real clips

| Clip | Flags | Right | False | What was false |
|---|---|---|---|---|
| camera-a | 7 | 4 | 3 | the tug is attached and towing; the tug is attached and towing; a repaired strip in the pavement that the aircraft had hidden |
| camera-b | 10 | 8 | 2 | the edge of a moving shadow; nobody is there. A stale or invented box |

Version 1 raised 17 flags on these clips and 16 were judged real. The two scores cannot be compared directly, because the rules and the judge changed. Two cones that version 1 flagged as possible FOD are not flagged now, because pavement right behind an aircraft is not watched.

## Turnaround times and names, simulated

| Step | Seen | Middle error | 9 in 10 under |
|---|---|---|---|
| Stopped | 100% (21 of 21, likely 84% to 100%) | 1.8 s | 3.6 s |
| Engine and beacon off | 100% (20 of 20, likely 84% to 100%) | 4.0 s | 7.3 s |
| Engine or beacon on again | 90% (9 of 10, likely 60% to 98%) | 2.3 s | 295.7 s |
| Moved off | 80% (8 of 10, likely 49% to 94%) | 2.9 s | 188.9 s |

ADS-B names: 21 right, 0 wrong, 1 that could have been named and were not, and 11 without ADS-B that were correctly left without a name.

## Blurring, simulated

How often a head was blurred: 59% (308 of 521, likely 55% to 63%) when the person was 40 to 80 px, 85% (2087 of 2467, likely 83% to 86%) when the person was 80 px and up. **So some faces get through. Look at a picture before sharing it.**

## Run it yourself

```bash
./ramp evaluate full
./ramp evaluate propellers
./ramp evaluate sharp
.venv/bin/python tools/scorecard.py
```

The first three commands render the clips and can take several hours on a laptop. `./ramp evaluate quick` uses two short tuning clips and takes a few minutes. `./ramp evaluate real` needs the two clips from version 1, which are not in this repository.
