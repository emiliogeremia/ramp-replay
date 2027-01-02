"""Marks the detector and the flags on real pictures against labels made by looking at them.

Label files are JSON: {"clip", "labelled_by", "frames": [{"index", "objects": [{"cls", "box"}], "unsure": [box]}]}.
Flag judgements are JSON: {"clip", "judged_by", "flags": [{"kind", "start", "verdict", "why"}]}.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..vision.detect import CLASSES
from .harness import OPERATING, SIZES, _iou, _share

MATCH = .5


def detector_marks(labels, detect):
    """labels: a loaded label file. detect(index): rows for that frame. Returns (objects, boxes) like the harness."""
    objects, boxes = [], []
    for f in labels["frames"]:
        rows, used = [r for r in detect(f["index"]).tolist() if r[4] >= OPERATING], set()
        for r in sorted(rows, key=lambda r: -r[4]):
            cls = CLASSES[int(r[5])]
            k = max(((_iou(r, o["box"]), k) for k, o in enumerate(f["objects"]) if k not in used and o["cls"] == cls), default=(0, None))
            if k[0] >= MATCH:
                used.add(k[1])
                boxes.append([cls, "right"])
            elif not any(_iou(r, u) > .2 for u in f.get("unsure", [])):
                boxes.append([cls, "wrong"])
        objects += [[o["cls"], o["box"][3] - o["box"][1], int(k in used)] for k, o in enumerate(f["objects"])]
    return objects, boxes


def add_up(marked, flags, note):
    """One card. marked: [(objects, boxes)] per clip. flags: judged flag files."""
    objects, boxes = [o for m in marked for o in m[0]], [b for m in marked for b in m[1]]
    return dict(note=note, detector={c: dict(recall=_share(sum(o[2] for o in objects if o[0] == c), sum(o[0] == c for o in objects)), precision=_share(sum(b == [c, "right"] for b in boxes), sum(b[0] == c for b in boxes)),
                                             by_size={n: _share(sum(o[2] for o in objects if o[0] == c and a <= o[1] < b), sum(o[0] == c and a <= o[1] < b for o in objects)) for n, a, b in SIZES}) for c in CLASSES[:3]},
                clips=[dict(name=f["clip"], flags=len(f["flags"]), real=sum(x["verdict"] != "false" for x in f["flags"]), false=sum(x["verdict"] == "false" for x in f["flags"]), judged_by=f["judged_by"], list=f["flags"]) for f in flags])


def evaluate(root, site, folder=None):
    """Needs the label files in scorecard/labels and the two V1 clips where the site file says they are."""
    from ..ingest.sources import FileSource
    from ..pipeline import make_detector
    from ..core.config import resolve

    folder, marked, flags = Path(folder or Path(root) / "scorecard" / "labels"), [], []
    for key, cam in site["cameras"].items():
        clip = resolve(site, cam["source"])
        labels = json.loads((folder / f"{key}.boxes.json").read_text())
        detector, wanted, pictures = make_detector(site, clip), {f["index"] for f in labels["frames"]}, {}
        for i, _, frame in FileSource(clip).frames():
            if i in wanted and i not in detector.rows:
                pictures[i] = frame
        marked.append(detector_marks(labels, lambda i: detector(pictures.get(i), 0, index=i)))
        flags.append(json.loads((folder / f"{key}.flags.json").read_text()))
    who = json.loads((folder / f"{key}.boxes.json").read_text())["labelled_by"]
    return add_up(marked, flags, f"Two public time-lapse clips, {len({f['index'] for f in labels['frames']}) * len(marked)} frames. Labels: {who}. The same clips were used while V1 was built, so this is not held-out accuracy.")
