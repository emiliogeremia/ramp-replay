"""Draw or check zones for a camera.

    python -m ramp_replay.zone_tool camera-a            draw zones with the mouse
    python -m ramp_replay.zone_tool camera-a --preview  save output/zones-camera-a.png

Drawing prints a block to paste into config/config.yaml. It never edits the config itself,
because that would remove the comments in it.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .analyse import load_config

ROOT = Path(__file__).resolve().parent.parent
KINDS = {"1": ("Aircraft stand", "stand"), "2": ("Equipment staging", "staging"), "3": ("Service road", "road"), "4": ("Walkway", "walkway"), "5": ("Restricted area", "restricted")}
RULES = {
    "stand": ['{who: vehicle, when: stand_empty, message: "{who} crossing the empty stand"}',
              '{who: person, when: aircraft_moving_on_stand, message: "{who} on the stand while the aircraft moves"}',
              '{who: vehicle, when: after_departure, still: true, hold_s: 1.0, message: "{who} left on the stand after departure"}'],
    "road": ['{who: vehicle, when: always, leaving: true, message: "{who} left the service road"}'],
    "restricted": ['{who: person, when: always, message: "{who} in the {zone}"}', '{who: vehicle, when: always, message: "{who} in the {zone}"}'],
}


def to_yaml(zones):
    lines = ["    zones:"]
    for name, kind, pts in zones:
        lines += [f"      - name: {name}", f"        kind: {kind}", f"        polygon: {[[int(x), int(y)] for x, y in pts]}"]
        if kind in RULES:
            lines += ["        rules:"] + [f"          - {r}" for r in RULES[kind]]
    return "\n".join(lines)


def first_frame(path):
    ok, frame = cv2.VideoCapture(str(path)).read()
    if not ok:
        raise SystemExit(f"Cannot read {path}")
    return frame


def preview(key, cam, frame):
    for z in cam["zones"]:
        p = np.array(z["polygon"], np.int32)
        shade = frame.copy()
        cv2.fillPoly(shade, [p], (240, 201, 76))
        frame = cv2.addWeighted(shade, 0.22, frame, 0.78, 0)
        cv2.polylines(frame, [p], True, (240, 201, 76), 2, cv2.LINE_AA)
        from .style import put
        put(frame, z["name"], p[0][0] + 8, p[0][1] + 6, 26, 600)
    out = ROOT / "output" / f"zones-{key}.png"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), frame)
    print(f"Saved {out}")


def draw(frame):
    zones, points = [], []
    window = "Click corners. 1 stand  2 staging  3 road  4 walkway  5 restricted  u undo  q finish"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, lambda e, x, y, *_: points.append((x, y)) if e == cv2.EVENT_LBUTTONDOWN else None)
    while True:
        view = frame.copy()
        for name, _, pts in zones:
            cv2.polylines(view, [np.array(pts, np.int32)], True, (240, 201, 76), 2, cv2.LINE_AA)
        if points:
            cv2.polylines(view, [np.array(points, np.int32)], False, (255, 255, 255), 2, cv2.LINE_AA)
            for p in points:
                cv2.circle(view, p, 5, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.imshow(window, view)
        k = chr(cv2.waitKey(30) & 0xFF)
        if k == "u" and (points or zones):
            points.pop() if points else zones.pop()
        elif k in KINDS and len(points) >= 3:
            zones.append((*KINDS[k], list(points)))
            points.clear()
        elif k == "q":
            break
    cv2.destroyAllWindows()
    return zones


def main():
    ap = argparse.ArgumentParser(prog="zone_tool")
    ap.add_argument("camera")
    ap.add_argument("--preview", action="store_true")
    a = ap.parse_args()
    cam = load_config(ROOT / "config" / "config.yaml")["cameras"].get(a.camera)
    if cam is None:
        raise SystemExit(f"No camera called {a.camera} in config/config.yaml")
    frame = first_frame(ROOT / cam["video"])
    if a.preview:
        return preview(a.camera, cam, frame)
    zones = draw(frame)
    print("\nPaste this over the zones block for this camera in config/config.yaml:\n")
    print(to_yaml(zones))


if __name__ == "__main__":
    main()
