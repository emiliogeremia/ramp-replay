"""Writes the incident log, tracks, turnaround timeline, movement diagram and stills."""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from .detect import AIRCRAFT, CLASS_NAMES, PERSON, VEHICLE
from .render import KIND_LABEL, base_card
from .style import ACCENT, FAINT, MUTED, PANEL, WHITE, blend_mask, blit, clock, dot, panel, put, round_mask, strokes, text


def number_incidents(analyses):
    n = 0
    for a in analyses:
        for i in a.incidents:
            n += 1
            i.number = n


def _objects(i):
    names = [t.name for t in i.tracks]
    if i.kind == "zone" and i.tracks[0].cls == PERSON and len(names) > 1:
        return f"{i.extra['peak']} people visible at once ({', '.join(names)})"
    if i.kind == "fod":
        return f"Unknown object, last near {names[0]}"
    return ", ".join(names)


def write_incidents(analyses, scenes, out):
    shots = out / "incidents"
    shots.mkdir(parents=True, exist_ok=True)
    for old in shots.glob("incident-*.jpg"):
        old.unlink()
    rows = []
    for a, scene in zip(analyses, scenes):
        cap = cv2.VideoCapture(str(scene.root / a.camera["video"]))
        for i in a.incidents:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i.key_frame)
            frame = cap.read()[1]
            shot = shots / f"incident-{i.number:02d}.jpg"
            cv2.imwrite(str(shot), scene.draw(frame, i.key_frame, 0, force=i, ui=False), [cv2.IMWRITE_JPEG_QUALITY, 92])
            crop = ""
            if i.kind == "fod":
                x0, y0, x1, y1 = i.region
                half = int(max(x1 - x0, y1 - y0) * 2.2)
                cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
                cut = frame[max(0, cy - half):cy + half, max(0, cx - half):cx + half]
                crop = shots / f"incident-{i.number:02d}-zoom.jpg"
                cv2.imwrite(str(crop), cv2.resize(cut, (640, 640 * cut.shape[0] // cut.shape[1]), interpolation=cv2.INTER_CUBIC), [cv2.IMWRITE_JPEG_QUALITY, 92])
            rows.append({
                "id": i.number, "camera": a.camera["title"], "video_time_start_s": f"{i.start / a.fps:.2f}", "video_time_end_s": f"{i.end / a.fps:.2f}",
                "duration_s": f"{i.length_s(a.fps):.2f}", "alert_type": KIND_LABEL[i.kind], "description": i.title, "objects": _objects(i),
                "zone": i.zone, "closest_gap_person_heights": "" if i.closest is None else f"{i.closest:.2f}",
                "still_active_at_end": "yes" if i.end >= a.info["frames"] - 2 else "no", "note": i.note,
                "screenshot": str(shot.relative_to(out)), "zoom": str(crop.relative_to(out)) if crop else "", "review": "needs a person to check",
            })
        cap.release()
    with open(out / "incident-log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["id"])
        w.writeheader()
        w.writerows(rows)

    md = ["# Incident log", "", "Each entry is a prompt for a person to look. None of them is a confirmed incident.", "",
          "Times are video time. Both sample clips are time-lapses, so real time on the ramp was longer. "
          "Gaps are image estimates in person-heights, not measured distances.", ""]
    md += ["| # | Camera | Start | Duration | Type | What was flagged |", "|---|---|---|---|---|---|"]
    md += [f"| [{r['id']}](#incident-{r['id']}) | {r['camera']} | {clock(float(r['video_time_start_s']))} | {r['duration_s']} s | {r['alert_type']} | {r['description']} |" for r in rows]
    for a in analyses:
        md += ["", f"## {a.camera['title']}: turnaround", ""] + [f"- {line}" for line in turnaround_lines(a)]
    for r in rows:
        md += ["", f"## Incident {r['id']}", "", f"**{r['description']}**", "",
               f"- Camera: {r['camera']}", f"- Video time: {clock(float(r['video_time_start_s']))} to {clock(float(r['video_time_end_s']))} ({r['duration_s']} s)" + (", still active when the video ends" if r["still_active_at_end"] == "yes" else ""),
               f"- Type: {r['alert_type']}", f"- Objects: {r['objects']}"]
        if r["zone"]:
            md.append(f"- Zone: {r['zone']}")
        if r["closest_gap_person_heights"]:
            md.append(f"- Closest approach: about {r['closest_gap_person_heights']} person-heights in the picture" + (" (footprints overlap in the picture)" if float(r["closest_gap_person_heights"]) == 0 else ""))
        if r["note"]:
            md.append(f"- {r['note']}")
        md += ["", f"![Incident {r['id']}]({r['screenshot']})"]
        if r["zoom"]:
            md += ["", f"![Zoom of incident {r['id']}]({r['zoom']})"]
    (out / "incident-log.md").write_text("\n".join(md) + "\n")
    return rows


def turnaround_lines(a):
    s = lambda f: clock(f / a.fps)
    out = []
    for t in a.turnarounds:
        whole = t.arrived is not None and t.departed is not None
        out.append(f"{t.aircraft.name}: {'total' if whole else 'observed'} stand time {s(t.last - t.first)} video time")
        out.append("Arrival: already parked when the video starts" if t.arrived is None else f"Arrival: {s(t.arrived)}, stopped at {s(t.stopped)}")
        if t.arrived is None:
            out.append("Time to first service vehicle: unknown, because the arrival is not in the video")
        elif t.first_vehicle:
            out.append(f"Time to first service vehicle: {(t.first_vehicle[0] - t.stopped) / a.fps:.1f} s after stopping ({t.first_vehicle[1].name})")
        if t.arrived is not None and t.first_person:
            out.append(f"Time to first person: {(t.first_person[0] - t.stopped) / a.fps:.1f} s after stopping")
        out.append("Departure: not in the video" if t.departed is None else f"Departure: moved off at {s(t.moved_off)}, clear of the stand at {s(t.departed)}")
        idle = sum(e - b for b, e in t.idle) / a.fps
        out.append(f"No movement seen near the aircraft: {len(t.idle)} gap{'s' if len(t.idle) != 1 else ''}, {idle:.1f} s in total")
    return out


def write_tracks(analyses, out):
    with open(out / "tracks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["camera", "timestamp_s", "track_id", "class", "x", "y", "confidence", "box_width", "box_height", "source"])
        for a in analyses:
            for t in a.tracks:
                for k in range(len(t.boxes)):
                    b, c = t.boxes[k], t.conf[k]
                    w.writerow([a.camera["title"], f"{(t.start + k) / a.fps:.3f}", t.name, CLASS_NAMES[t.cls].lower(),
                                f"{(b[0] + b[2]) / 2:.1f}", f"{b[3]:.1f}", f"{c:.3f}", f"{b[2] - b[0]:.1f}", f"{b[3] - b[1]:.1f}",
                                "detected" if c > 0 else "filled gap"])


def _header(img, title, sub):
    W = img.shape[1]
    put(img, "RAMP REPLAY", 90, 66, 30, 700, WHITE, 4)
    put(img, title, 90, 112, 58, 700, WHITE, -0.5)
    put(img, sub, W - 90, 134, 28, 500, MUTED, align="right")
    blend_mask(img, np.full((1, W - 180), 255, np.uint8), WHITE, 90, 206, 0.16)
    blend_mask(img, np.full((4, 120), 255, np.uint8), ACCENT, 90, 204)


def write_timeline(analyses, out):
    turns = [(a, t) for a in analyses for t in a.turnarounds]
    row = 400
    W, H = 1920, 260 + row * max(len(turns), 1) + 90
    img = base_card(W, H)
    _header(img, "Turnaround timeline", "Video time. Time-lapse footage.")
    x0, x1 = 90, W - 90
    longest = max([a.info["frames"] / a.fps for a, _ in turns] or [1])
    X = lambda s: x0 + (x1 - x0) * s / longest
    for k, (a, t) in enumerate(turns):
        y = 250 + k * row
        fps = a.fps
        put(img, f"{t.aircraft.name}", x0, y, 38, 700)
        put(img, a.camera["title"], x0 + text(t.aircraft.name, 38, 700).shape[1] + 18, y + 8, 28, 500, MUTED)
        whole = t.arrived is not None and t.departed is not None
        s = put(img, clock((t.last - t.first) / fps), x1, y - 6, 48, 600, WHITE, 0, True, align="right")
        put(img, "total stand time" if whole else "observed stand time", x1 - s - 16, y + 9, 27, 500, MUTED, align="right")
        by, bh = y + 178, 34
        blend_mask(img, round_mask(int(X(a.info["frames"] / fps) - x0), bh, 10), WHITE, x0, by, 0.07)
        a0, a1 = int(X(t.first / fps)), int(X(t.last / fps))
        blend_mask(img, round_mask(a1 - a0, bh, 10), ACCENT, a0, by, 1)
        for s0, s1 in t.idle:
            p, q = int(X(s0 / fps)), int(X(s1 / fps))
            blend_mask(img, np.full((bh - 8, max(q - p, 2)), 255, np.uint8), PANEL, p, by + 4, 0.72)
        marks = []
        marks.append((t.first, "Already parked" if t.arrived is None else "Arrives", "at video start" if t.arrived is None else None))
        if t.arrived is not None:
            marks.append((t.stopped, "Stops", None))
            if t.first_vehicle:
                marks.append((t.first_vehicle[0], "First vehicle", None))
            if t.first_person:
                marks.append((t.first_person[0], "First person", None))
        if t.moved_off is not None:
            marks.append((t.moved_off, "Moves off", None))
        if t.departed is not None:
            marks.append((t.departed, "Clear of stand", None))
        else:
            marks.append((t.last, "Video ends", "still on stand"))
        # Labels sit above the bar, or below it when the one above is in the way. If two still
        # collide, the earlier one hangs to the left of its tick.
        rows = ([], [])
        for f, label, note in sorted(marks, key=lambda m: m[0]):
            x = X(f / fps)
            s1, s2 = text(label, 26, 600), text(note or clock(f / fps), 25, 500, MUTED, 0, True)
            w = max(s1.shape[1], s2.shape[1])
            lx = float(np.clip(x - 2, x0, x1 - w))
            free = lambda line_up: not line_up or lx > line_up[-1]["lx"] + line_up[-1]["w"] + 24
            line_up = rows[0] if free(rows[0]) else rows[1]
            if not free(line_up):
                line_up[-1].update(lx=line_up[-1]["x"] + 2 - line_up[-1]["w"], left=True)
            line_up.append({"x": x, "lx": lx, "w": w, "s1": s1, "s2": s2, "left": False})
        for side, line_up in enumerate(rows):
            for m in line_up:
                x = m["x"]
                strokes(img, [[(x, by - 12), (x, by + bh)] if side == 0 else [(x, by), (x, by + bh + 12)]], WHITE, 2, 0.9)
                for line, dy in ((m["s1"], 0), (m["s2"], 34)):
                    lx = m["lx"] + (m["w"] - line.shape[1] if m["left"] else 0)
                    blit(img, line, lx, (by - 88 if side == 0 else by + bh + 18) + dy)
        idle = sum(e - b for b, e in t.idle) / fps
        put(img, f"{idle:.1f} s with no movement seen near the aircraft", x1, by + bh + 98, 26, 500, MUTED, align="right")
        blend_mask(img, round_mask(34, 18, 4), ACCENT, x0, by + bh + 107, 1)
        blend_mask(img, np.full((12, 28), 255, np.uint8), PANEL, x0 + 3, by + bh + 110, 0.72)
        put(img, "No movement seen", x0 + 46, by + bh + 98, 26, 500, MUTED)
        if k < len(turns) - 1:
            blend_mask(img, np.full((1, W - 180), 255, np.uint8), WHITE, 90, y + row - 32, 0.1)
    put(img, "Prototype. Times come from tracking in a time-lapse and need a person to confirm them.", x0, H - 68, 26, 500, FAINT)
    cv2.imwrite(str(out / "turnaround-timeline.png"), img)


def write_diagram(analyses, scenes, out):
    W, top, each = 1920, 240, 700
    H = top + each * len(analyses) + 70
    img = base_card(W, H)
    _header(img, "Movement diagram", "Camera view, flattened. Not to scale.")
    for k, (a, scene) in enumerate(zip(analyses, scenes)):
        y0 = top + k * each
        put(img, a.camera["title"], 90, y0, 36, 700)
        put(img, a.camera["card"].split(".")[0], 90 + text(a.camera["title"], 36, 700).shape[1] + 18, y0 + 6, 28, 500, MUTED)
        x, y, w, h = 90, y0 + 64, W - 180, each - 110
        panel(img, x, y, w, h, 16, blur=False, shadow=False, fill=1, border_alpha=0.14)
        low = a.camera.get("map_top", 640)
        pad = 34
        to = lambda p: np.stack([x + pad + np.asarray(p, float)[..., 0] * (w - 2 * pad) / scene.W,
                                 y + pad + np.clip(np.asarray(p, float)[..., 1] - low, 0, None) * (h - 2 * pad) / (scene.H - low)], -1)
        for z in a.camera["zones"]:
            p = to(z["polygon"])
            strokes(img, [list(p) + [p[0]]], WHITE, 1, 0.26)
            q = to(z.get("tag", z["polygon"][-1]))
            label = text(z["name"].upper(), 19, 600, MUTED, 1.6)
            blit(img, label, np.clip(q[0] + 12, x + 12, x + w - label.shape[1] - 12), np.clip(q[1] - 34 if "tag" not in z else q[1], y + 8, y + h - 36), 0.8)
        for cls, width, alpha in ((PERSON, 1, 0.22), (VEHICLE, 2, 0.6), (AIRCRAFT, 5, 0.95)):
            for t in a.tracks:
                if t.cls != cls:
                    continue
                q = to(scene.paths[id(t)])
                if np.linalg.norm(q - q[0], axis=1).max() > 14:
                    keep = q[np.r_[True, np.linalg.norm(np.diff(q, axis=0), axis=1) > 0.4]]
                    strokes(img, [keep], WHITE if cls == PERSON else ACCENT, width, alpha)
        for t in a.tracks:
            if t.cls == PERSON:
                continue
            q = to(scene.paths[id(t)])[-1]
            r = 11 if t.cls == AIRCRAFT else 6
            d = dot(r, ACCENT if t.cls == AIRCRAFT else WHITE)
            blit(img, d, q[0] - d.shape[1] / 2, q[1] - d.shape[0] / 2)
    y = H - 62
    x = 90
    for label, col, width, alpha in (("Aircraft", ACCENT, 5, 0.95), ("Vehicle", ACCENT, 2, 0.6), ("Person", WHITE, 1, 0.4)):
        strokes(img, [[(x, y + 18), (x + 50, y + 18)]], col, width, alpha)
        x += 64 + put(img, label, x + 64, y, 26, 500, MUTED) + 40
    put(img, "Dots mark where each path ends", W - 90, y, 26, 500, FAINT, align="right")
    cv2.imwrite(str(out / "movement-diagram.png"), img)


def summary(analyses):
    kinds = {k: sum(i.kind == k for a in analyses for i in a.incidents) for k in KIND_LABEL}
    stands = [(t.last - t.first) / a.fps for a in analyses for t in a.turnarounds]
    return {
        "aircraft": sum(t.cls == AIRCRAFT for a in analyses for t in a.tracks),
        "incidents": sum(kinds.values()),
        "longest": max(stands or [0]),
        "kinds": [("proximity", kinds["proximity"]), ("wrong zone", kinds["zone"]), ("possible FOD", kinds["fod"])],
    }
