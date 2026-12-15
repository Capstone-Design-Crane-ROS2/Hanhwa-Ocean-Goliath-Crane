"""Render named look variants of S1b + S2 x=3 m and score them against the recordings.

  python photoreal/look_trials.py <frames dir> <out dir> <trials.json>
trials.json: {"name": ["--sun", "1465", "--sky", "140", "--rtx", "/rtx/...=2", ...], ...}
"""
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from sun_search import PY, REGS, score  # noqa: E402
from sun_search2 import PROI, S1, S2, person_shadow  # noqa: E402


def render(scene, png, extra):
    if not os.path.exists(png):
        subprocess.run([PY, os.path.join(ROOT, "run_isaac.py"), os.path.join(ROOT, "scenes", scene + ".json"), *extra, "--snapshot", png],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       env={**os.environ, "OMNI_KIT_ACCEPT_EULA": "YES", "PYTHONUTF8": "1"})
    return np.asarray(Image.open(png).convert("RGB")).astype(float)


def main():
    frames, out, trials = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3]))
    os.makedirs(out, exist_ok=True)
    o1 = np.asarray(Image.open(os.path.join(frames, S1 + ".png")).convert("RGB")).astype(float)
    o2 = np.asarray(Image.open(os.path.join(frames, S2 + ".png")).convert("RGB")).astype(float)
    m2 = person_shadow(o2)
    x0, y0, x1, y1 = PROI
    for name, extra in trials.items():
        r1 = render(S1, os.path.join(out, f"s1_{name}.png"), extra)
        r2 = render(S2, os.path.join(out, f"s2_{name}.png"), extra)
        e, iou = score(o1, r1)
        mr = person_shadow(r2)
        regs = " ".join(f"{k[:6]} {r1[b:d, a:c].mean():.0f}/{o1[b:d, a:c].mean():.0f}" for k, (a, b, c, d) in REGS.items())
        sh = f"{r2[y0:y1, x0:x1][mr].mean() if mr.any() else 0:.0f}/{o2[y0:y1, x0:x1][m2].mean():.0f}"
        print(f"{name:14s} err {e:5.1f} shadowIoU {iou:.2f} person_shadow {sh}  {regs}", flush=True)


if __name__ == "__main__":
    main()
