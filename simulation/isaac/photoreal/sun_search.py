"""Grid search of the sun direction against an original frame (object face brightness + ground shadow masks).

  python photoreal/sun_search.py <scene.json> <original frame.png> <out dir>
"""
import itertools
import json
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = os.path.expanduser(r"~\anaconda3\envs\env_isaacsim42\python.exe")
REGS = {"crate_front": (560, 255, 610, 290), "crate2": (690, 255, 745, 300), "keel_side": (215, 260, 255, 295),
        "drum": (1222, 255, 1242, 290), "cone": (1322, 275, 1333, 293), "concrete": (300, 330, 700, 400),
        "cargo": (1600, 260, 1700, 310)}
SHADOW_ROI = (0, 230, 1920, 360)  # ground band around the object row


def shadow_mask(a):
    x0, y0, x1, y1 = SHADOW_ROI
    g = a[y0:y1, x0:x1].mean(-1)
    return g < 150


def score(o, r):
    e = np.mean([np.abs(o[y0:y1, x0:x1].reshape(-1, 3).mean(0) - r[y0:y1, x0:x1].reshape(-1, 3).mean(0)).mean()
                 for (x0, y0, x1, y1) in REGS.values()])
    mo, mr = shadow_mask(o), shadow_mask(r)
    iou = (mo & mr).sum() / max((mo | mr).sum(), 1)
    return e, iou


def main():
    scene, ref, out = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out, exist_ok=True)
    o = np.asarray(Image.open(ref).convert("RGB")).astype(float)
    rows = []
    for az, el in itertools.product((-140, -150, -160, -170), (35, 45, 55)):
        inten = 1400.0 * math.sin(math.radians(59)) / math.sin(math.radians(el))
        png = os.path.join(out, f"az{az}_el{el}.png")
        if not os.path.exists(png):
            subprocess.run([PY, os.path.join(ROOT, "run_isaac.py"), scene, "--sun", f"{inten:.0f}", "--sky", "80",
                            "--sun-az", str(az), "--sun-el", str(el), "--snapshot", png],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={**os.environ, "OMNI_KIT_ACCEPT_EULA": "YES", "PYTHONUTF8": "1"})
        r = np.asarray(Image.open(png).convert("RGB")).astype(float)
        e, iou = score(o, r)
        rows.append((az, el, round(inten), round(e, 1), round(iou, 3)))
        print(rows[-1], flush=True)
    json.dump(rows, open(os.path.join(out, "results.json"), "w"), indent=1)
    best = min(rows, key=lambda t: t[3] - 40 * t[4])
    print("best", best)


if __name__ == "__main__":
    main()
