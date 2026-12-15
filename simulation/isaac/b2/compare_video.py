"""Original bag /rgb (top) vs Isaac bag /rgb (bottom), matched by camera stamp, one mp4 per scenario plus all in one."""
import glob, json, os, subprocess, sys
import numpy as np
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import rosbag_io as rb
# paths: folders of this repository unless set in the environment (see README)
_BAGS_2ND = os.environ.get("CAPSTONE_BAGS_2ND", os.path.join(os.path.expanduser("~"), "Downloads", "rosbag_20261122", "캡스톤디자인2_ROSbag_2차_20261122"))
SRC = _BAGS_2ND
OUT = os.path.join(ROOT, "out", "compare_b2", "video"); os.makedirs(OUT, exist_ok=True)
FB = ImageFont.truetype(r"C:\Windows\Fonts\malgunbd.ttf", 30); FR = ImageFont.truetype(r"C:\Windows\Fonts\malgun.ttf", 24)
LABEL = json.load(open(os.path.join(ROOT, "b2", "labels.json"), encoding="utf-8")) if os.path.exists(os.path.join(ROOT, "b2", "labels.json")) else {}
FF = imageio_ffmpeg.get_ffmpeg_exe()


def frames(db):
    r = rb.BagReader(db)
    out = {}
    for _, b in r.messages("/rgb"):
        m = rb.read_image(b)
        out[int(round(m["t"] * 30))] = m
    return out


def img(m):
    a = np.frombuffer(m["data"], np.uint8).reshape(m["h"], m["w"], -1)[:, :, :3]
    return Image.fromarray(a if m["enc"].startswith("rgb") else a[:, :, ::-1]).resize((960, 540))


lst = []
keys = sys.argv[1:] or ["01", "02", "03", "04", "06", "07", "08", "09", "10", "12"]
for k in keys:
    sc = json.load(open(glob.glob(os.path.join(ROOT, "scenes", f"capstone_b2_{k}_*.json"))[0], encoding="utf-8"))
    bag = sc["bag_name"]
    A = frames(glob.glob(os.path.join(SRC, "*", bag, "bag", "bag_0.db3"))[0])
    B = frames(os.path.join(ROOT, "out", bag + "_isaac", "bag_0.db3"))
    common = sorted(set(A) & set(B))
    tmp = os.path.join(OUT, bag)
    os.makedirs(tmp, exist_ok=True)
    for n, t in enumerate(common):
        can = Image.new("RGB", (960, 1080 + 110), (22, 24, 28))
        can.paste(img(A[t]), (0, 60)); can.paste(img(B[t]), (0, 60 + 540 + 50))
        d = ImageDraw.Draw(can)
        d.text((14, 12), sc.get("label_ko", bag), font=FB, fill="white")
        d.text((14, 60 + 540 + 10), "위: 원본 bag   아래: Isaac 재현 bag", font=FR, fill=(200, 205, 212))
        d.text((960 - 14, 18), f"{(t - common[0]) / 30:5.1f} 초", font=FR, fill=(200, 205, 212), anchor="ra")
        can.save(os.path.join(tmp, f"f_{n:05d}.jpg"), quality=88)
    mp4 = os.path.join(OUT, bag + ".mp4")
    subprocess.run([FF, "-y", "-loglevel", "error", "-framerate", "30", "-i", os.path.join(tmp, "f_%05d.jpg"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", mp4], check=True)
    for f in glob.glob(os.path.join(tmp, "*.jpg")):
        os.remove(f)
    os.rmdir(tmp)
    lst.append(mp4)
    print(k, bag, len(common), "frames", flush=True)
with open(os.path.join(OUT, "list.txt"), "w", encoding="utf-8") as f:
    f.writelines(f"file '{p}'\n" for p in lst)
subprocess.run([FF, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", os.path.join(OUT, "list.txt"), "-c", "copy",
                os.path.join(ROOT, "out", "compare_b2", "b2_isaac_vs_original.mp4")], check=True)
print("combined", os.path.join(ROOT, "out", "compare_b2", "b2_isaac_vs_original.mp4"))
