"""Snapshot S1 with renderer variants and score each against the original frame (whole image / background)."""
import glob, json, os, subprocess, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.expanduser(r"~\anaconda3\envs\env_isaacsim42\python.exe")
OUT = os.path.join(ROOT, "out", "walk", "sharp"); os.makedirs(OUT, exist_ok=True)
env = {**os.environ, "PYTHONUTF8": "1", "OMNI_KIT_ACCEPT_EULA": "YES"}
key = os.environ.get("KEY", "01")
sc = glob.glob(os.path.join(ROOT, "scenes", f"capstone_b2_{key}_*.json"))[0]
bag = os.path.basename(sc)[:-5]
orig = np.asarray(Image.open(os.path.join(ROOT, "b2", "frames", bag + "_0000.png")).convert("RGB")).astype(float)
VARIANTS = json.loads(sys.argv[1])
for name, rtx in VARIANTS.items():
    png = os.path.join(OUT, f"{key}_{name}.png")
    cmd = [PY, os.path.join(ROOT, "run_isaac.py"), sc, "--snapshot", png]
    for kv in rtx:
        cmd += ["--rtx", kv]
    if not os.path.exists(png):
        subprocess.run(cmd, env=env, cwd=ROOT, stdout=open(png[:-4] + ".log", "w", encoding="utf-8"), stderr=subprocess.STDOUT)
    im = np.asarray(Image.open(png).convert("RGB")).astype(float)
    mse = ((im - orig) ** 2).mean()
    g = lambda x: x.mean(-1)
    lap = lambda x: np.abs(4 * x[1:-1, 1:-1] - x[:-2, 1:-1] - x[2:, 1:-1] - x[1:-1, :-2] - x[1:-1, 2:]).mean()
    print(f"{name:14s} PSNR {10*np.log10(255**2/mse):.2f}  sharpness isaac {lap(g(im)):.2f} orig {lap(g(orig)):.2f}  mean {im.mean():.1f}/{orig.mean():.1f}", flush=True)
