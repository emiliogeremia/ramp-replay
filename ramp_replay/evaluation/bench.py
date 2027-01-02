"""How fast is this computer? Times the detector and the rest of the pipeline on rendered frames."""
from __future__ import annotations

import platform
import time
from pathlib import Path

import numpy as np

from ..vision.detect import YoloDetector


def _frames(root, n):
    from ..ingest.sources import FileSource
    from ..sim.datasets import build

    source = FileSource(build("dev-1", Path(root) / "samples"), start=20, end=20 + n / 10)
    return [f for _, _, f in source.frames()]


def machine():
    import torch

    chip = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        import subprocess
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() or chip
    device = "Apple GPU" if torch.backends.mps.is_available() else torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU"
    return dict(chip=chip, device=device, system=f"{platform.system()} {platform.release()}", python=platform.python_version())


def detector_speed(root, models=("yolo11n.pt", "yolo11s.pt", "yolo11m.pt"), sizes=(960, 1280), devices=("auto",), looks=12):
    frames, out = _frames(root, looks + 2), []
    for device in devices:
        for m in models:
            for s in sizes:
                d = YoloDetector(m, s, device=device, folder=Path(root) / "models")
                for f in frames[:2]:
                    d(f)
                took = []
                for f in frames[2:]:
                    a = time.perf_counter()
                    d(f)
                    took.append(time.perf_counter() - a)
                ms = 1000 * float(np.median(took))
                out.append(dict(model=m, size=s, device=d.device, ms=round(ms, 1), looks_per_second=round(1000 / ms, 1), cameras_at_5=round(1000 / ms / 5, 2)))
    return out


def pipeline_speed(root):
    """Milliseconds a frame for everything except the detector."""
    from .harness import run_clip

    a = time.perf_counter()
    c = run_clip("dev-1", root)
    return dict(ms_per_frame=round(1000 * (c["stats"]["total_s"] - c["stats"]["detect_s"]) / c["stats"]["frames"], 1), clip_s=c["seconds"], wall_s=round(time.perf_counter() - a, 1))
