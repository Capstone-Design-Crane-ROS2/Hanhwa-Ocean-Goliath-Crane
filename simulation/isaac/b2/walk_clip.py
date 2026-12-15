"""Close-up of the walking workers: original (left) vs Isaac (right), crop following the GT box, same stamps.
  capstone_yolo\\venv\\Scripts\\python.exe b2\\walk_clip.py  -> out/compare_b2/walk_closeup.mp4"""
import glob, json, os, subprocess, sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crosscheck as cc  # noqa: E402
import rosbag_io as rb  # noqa: E402
FF = subprocess.run(["python", "-c", "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())"], capture_output=True, text=True).stdout.strip()
OUT = os.path.join(cc.ROOT, "out", "compare_b2")
TMP = os.path.join(OUT, "walk_tmp")
os.makedirs(TMP, exist_ok=True)
FB = ImageFont.truetype(r"C:\Windows\Fonts\malgunbd.ttf", 28)
FR = ImageFont.truetype(r"C:\Windows\Fonts\malgun.ttf", 22)
CLIPS = [("09", "P_lateral_00", "S8 사람 횡단"), ("04", "P_approach_00", "S4 다가오는 사람"), ("12", "W_right_00", "S10 대각선으로 나오는 사람")]
T = 360  # crop size shown per side
n = 0
for key, oid, title in CLIPS:
    bag = os.path.basename(glob.glob(os.path.join(cc.ROOT, "scenes", f"capstone_b2_{key}_*.json"))[0])[:-5]
    A, B = cc.Bag(glob.glob(os.path.join(cc.SRC, "*", bag, "bag"))[0]), cc.Bag(os.path.join(cc.ROOT, "out", bag + "_isaac"), ro=False)
    sc = json.load(open(os.path.join(cc.ROOT, "scenes", bag + ".json"), encoding="utf-8"))
    cc.CORNERS.clear()
    cc.CORNERS.update({g["object_id"]: g["box_corners_world"] for g in sc["objects"]})
    K = list(rb.read_caminfo(A.all("/camera_info")[0])["K"])
    ga = {round(g["camera_stamp_ns"] * 30 / 1e9): g for g in (json.loads(rb.read_string(b)) for b in A.all("/eval/ground_truth"))}
    ca, cb = cc.stamps(A, "/rgb", 30), cc.stamps(B, "/rgb", 30)
    keys = sorted(set(ca) & set(cb))
    prev = None
    picked = 0
    for k in keys:
        g = ga.get(k)
        o = next((x for x in (g or {}).get("objects", []) if x["object_id"] == oid), None)
        if o is None:
            continue
        p = (o["ground_truth"]["x"], o["ground_truth"]["y"])
        if prev is not None and np.hypot(p[0] - prev[0], p[1] - prev[1]) < 1e-4:
            prev = p
            continue  # standing still: skip
        prev = p
        tf = cc.tf_at(A, k / 30)["camera_A"]
        u, v, z = cc.project(cc.corners(o), tf, K)
        if (z <= 0.3).any() or u.min() < 0 or u.max() > 1920 or v.min() < 0 or v.max() > 1080:
            continue
        h = max(v.max() - v.min(), 40)
        s = int(max(h * 1.5, 80))
        cx, cy = (u.min() + u.max()) / 2, (v.min() + v.max()) / 2
        x0, y0 = int(np.clip(cx - s / 2, 0, 1920 - s)), int(np.clip(cy - s / 2, 0, 1080 - s))
        if x0 < 0 or y0 < 0:
            continue
        ia, ib = cc.image(A, ca[k]), cc.image(B, cb[k])
        crop = lambda im: cv2.resize(im[y0:y0 + s, x0:x0 + s], (T, T), interpolation=cv2.INTER_CUBIC)
        can = Image.new("RGB", (2 * T + 30, T + 90), (22, 24, 28))
        can.paste(Image.fromarray(crop(ia)), (10, 70))
        can.paste(Image.fromarray(crop(ib)), (T + 20, 70))
        d = ImageDraw.Draw(can)
        d.text((12, 8), title, font=FB, fill="white")
        d.text((12, 44), "왼쪽: 원본 bag", font=FR, fill=(200, 205, 212))
        d.text((T + 22, 44), "오른쪽: Isaac 재현", font=FR, fill=(200, 205, 212))
        can.save(os.path.join(TMP, f"f_{n:05d}.jpg"), quality=90)
        n += 1
        picked += 1
        if picked >= 150:
            break
    print(key, oid, picked, "frames", flush=True)
mp4 = os.path.join(OUT, "walk_closeup.mp4")
subprocess.run([FF, "-y", "-loglevel", "error", "-framerate", "30", "-i", os.path.join(TMP, "f_%05d.jpg"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", mp4], check=True)
for f in glob.glob(os.path.join(TMP, "*.jpg")):
    os.remove(f)
os.rmdir(TMP)
print("wrote", mp4, os.path.getsize(mp4) // 1024, "KB")
