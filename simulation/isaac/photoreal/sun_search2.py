"""Second sun search: object-face colours (S1b) + the person's ground shadow (S2 x=3 m) together.

  python photoreal/sun_search2.py <frames dir> <out dir>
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
sys.path.insert(0, HERE)
from sun_search import PY, score  # noqa: E402

S1 = "cap01b_gallery_props_18m_s00_yaw180_run01"
S2 = "cap02_row_sweep_3p_1_50_s02_x003.0m_run01"
PROI = (700, 600, 1250, 900)  # ground around the x=3 m worker


def person_shadow(a):
    x0, y0, x1, y1 = PROI
    c = a[y0:y1, x0:x1]
    g, sat = c.mean(-1), c.max(-1) - c.min(-1)
    m = (g < 175) & (sat < 45)
    m[:, 165:] = False  # concrete left of the yellow stripe only (the worker stands on it)
    return m


def render(scene, png, az, el, sun, sky):
    if not os.path.exists(png):
        subprocess.run([PY, os.path.join(ROOT, "run_isaac.py"), os.path.join(ROOT, "scenes", scene + ".json"),
                        "--sun", f"{sun:.0f}", "--sky", str(sky), "--sun-az", str(az), "--sun-el", str(el), "--snapshot", png],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       env={**os.environ, "OMNI_KIT_ACCEPT_EULA": "YES", "PYTHONUTF8": "1"})
    return np.asarray(Image.open(png).convert("RGB")).astype(float)


def main():
    frames, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    o1 = np.asarray(Image.open(os.path.join(frames, S1 + ".png")).convert("RGB")).astype(float)
    o2 = np.asarray(Image.open(os.path.join(frames, S2 + ".png")).convert("RGB")).astype(float)
    m2 = person_shadow(o2)
    rows = []
    for az, el, sky in itertools.product((-90, -100, -110, -120), (45, 55), (80, 140)):
        sun = 1400.0 * math.sin(math.radians(59)) / math.sin(math.radians(el))
        tag = f"az{az}_el{el}_sky{sky}"
        r1 = render(S1, os.path.join(out, f"s1_{tag}.png"), az, el, sun, sky)
        r2 = render(S2, os.path.join(out, f"s2_{tag}.png"), az, el, sun, sky)
        e, iou = score(o1, r1)
        mr = person_shadow(r2)
        piou = (m2 & mr).sum() / max((m2 | mr).sum(), 1)
        x0, y0, x1, y1 = PROI
        sh_o = o2[y0:y1, x0:x1][m2].mean() if m2.any() else 0
        sh_r = r2[y0:y1, x0:x1][mr].mean() if mr.any() else 0
        rows.append(dict(shadow_lvl=f"{sh_r:.0f}/{sh_o:.0f}", az=az, el=el, sky=sky, sun=round(sun), err=round(e, 1), iou=round(iou, 3), person_iou=round(piou, 3)))
        print(rows[-1], flush=True)
        json.dump(rows, open(os.path.join(out, "results.json"), "w"), indent=1)
    best = min(rows, key=lambda d: d["err"] - 20 * d["iou"] - 40 * d["person_iou"])
    print("best", best)


if __name__ == "__main__":
    main()
