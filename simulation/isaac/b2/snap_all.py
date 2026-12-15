"""Snapshot the first camera frame of 2nd-release scenes in Isaac and put each next to the original frame."""
import glob, os, subprocess, sys, time
from PIL import Image, ImageDraw, ImageFont
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.expanduser(r"~\anaconda3\envs\env_isaacsim42\python.exe")
OUT = os.path.join(ROOT, "out", "b2snap")
F = ImageFont.truetype(r"C:\Windows\Fonts\malgunbd.ttf", 40)
keys = sys.argv[1:] or ["01", "02", "03", "04", "06", "07", "08", "09", "10", "12"]
env = {**os.environ, "PYTHONUTF8": "1", "OMNI_KIT_ACCEPT_EULA": "YES"}
for k in keys:
    sc = glob.glob(os.path.join(ROOT, "scenes", f"capstone_b2_{k}_*.json"))[0]
    bag = os.path.basename(sc)[:-5]
    png = os.path.join(OUT, bag + ".png")
    t = time.time()
    r = subprocess.run([PY, os.path.join(ROOT, "run_isaac.py"), sc, "--snapshot", png], env=env, cwd=ROOT,
                       stdout=open(os.path.join(OUT, bag + ".log"), "w", encoding="utf-8"), stderr=subprocess.STDOUT)
    orig = Image.open(os.path.join(ROOT, "b2", "frames", bag + "_0000.png")).convert("RGB")
    isa = Image.open(png).convert("RGB")
    can = Image.new("RGB", (1920, 2160 + 120), (20, 20, 24))
    can.paste(orig, (0, 60)); can.paste(isa, (0, 60 + 1080 + 60))
    d = ImageDraw.Draw(can)
    d.text((20, 8), "원본 " + bag, font=F, fill="white"); d.text((20, 1080 + 68), "Isaac 재현", font=F, fill="white")
    can.resize((960, 1140)).save(os.path.join(OUT, bag + "_cmp.jpg"), quality=88)
    print(k, "exit", r.returncode, f"{time.time() - t:.0f}s", flush=True)
