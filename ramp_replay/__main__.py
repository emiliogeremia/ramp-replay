"""python -m ramp_replay  : run everything and write output/."""
from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

from .analyse import analyse, load_config
from .render import Scene, Writer, camera_card, end_card, render_chunk, split, title_card
from .report import number_incidents, summary, turnaround_lines, write_diagram, write_incidents, write_timeline, write_tracks

ROOT = Path(__file__).resolve().parent.parent


def _card(path, draw, seconds, demo, W, H):
    out = Writer(path, W, H, demo["fps"], demo["crf"])
    for k in range(round(seconds * demo["fps"])):
        out.write(draw(k / demo["fps"]))
    out.close()


def main():
    ap = argparse.ArgumentParser(prog="ramp_replay", description="Flag ramp events in fixed-camera footage for a person to review.")
    ap.add_argument("--config", default=str(ROOT / "config" / "config.yaml"))
    ap.add_argument("--camera", action="append", help="only this camera from the config (repeatable)")
    ap.add_argument("--no-video", action="store_true", help="write logs and graphics, skip the demo video")
    ap.add_argument("--out", default=str(ROOT / "output"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    demo, out = cfg["demo"], Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    keys = args.camera or list(cfg["cameras"])
    unknown = [k for k in keys if k not in cfg["cameras"]]
    if unknown:
        sys.exit(f"Unknown camera {unknown[0]}. The config has: {', '.join(cfg['cameras'])}")

    analyses, scenes, earlier = [], [], []
    for k in keys:
        print(f"Analysing {k}", flush=True)
        analyses.append(analyse(k, cfg, ROOT))
        earlier.append(sum(len(a.incidents) for a in analyses[:-1]))
        scenes.append(Scene(analyses[-1], cfg, earlier[-1]))
        scenes[-1].root = ROOT
    number_incidents(analyses)

    write_incidents(analyses, scenes, out)
    write_tracks(analyses, out)
    write_timeline(analyses, out)
    write_diagram(analyses, scenes, out)
    n = 0
    for a, s in zip(analyses, scenes):
        cap = cv2.VideoCapture(str(ROOT / a.camera["video"]))
        for t in a.camera.get("stills", []):
            f = round(t * a.fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            n += 1
            when = next((b[0] + 0.6 for b in s.banners if b[2].start <= f and b[0] + 0.6 >= s.pace.screen(t) and b[2].kind == "fod"), s.pace.screen(t))
            cv2.imwrite(str(out / f"linkedin-still-{n}.png"), s.draw(cap.read()[1], f, when))
        cap.release()

    if not args.no_video:
        W, H = scenes[0].W, scenes[0].H
        parts = out / ".parts"
        parts.mkdir(exist_ok=True)
        stats = summary(analyses)
        _card(parts / "00.mp4", lambda t: title_card(W, H, demo["tagline"], t, demo["title_s"]), demo["title_s"], demo, W, H)
        _card(parts / "99.mp4", lambda t: end_card(W, H, stats, t, demo["end_s"]), demo["end_s"], demo, W, H)
        names = ["00.mp4"]
        jobs = []
        for n, (k, a) in enumerate(zip(keys, analyses)):
            if n:
                _card(parts / f"{n}0.mp4", lambda t, a=a: camera_card(W, H, a.camera, t, demo["camera_card_s"]), demo["camera_card_s"], demo, W, H)
                names.append(f"{n}0.mp4")
            for c, (first, last) in enumerate(split(scenes[n].pace.frames, demo["fps"], 4)):
                names.append(f"{n}1{c}.mp4")
                jobs.append((a, cfg, ROOT, earlier[n], parts / names[-1], first, last))
        names.append("99.mp4")
        print("Rendering the demo", flush=True)
        with ProcessPoolExecutor(max_workers=demo["workers"]) as pool:
            list(pool.map(render_chunk, jobs))
        (parts / "list.txt").write_text("".join(f"file '{n}'\n" for n in names))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(parts / "list.txt"), "-c", "copy",
                        "-movflags", "+faststart", str(out / "ramp-replay-demo.mp4")], check=True)
        for p in parts.iterdir():
            p.unlink()
        parts.rmdir()

    for a in analyses:
        print(f"\n{a.camera['title']}: {len(a.incidents)} flags")
        for i in a.incidents:
            print(f"  {i.start / a.fps:6.2f} s  {i.title}")
        for line in turnaround_lines(a):
            print(f"  {line}")
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
