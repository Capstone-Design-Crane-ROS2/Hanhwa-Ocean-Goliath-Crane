"""Frames + risk time line -> annotated mp4 per approach scene, plus one combined mp4."""
import json
import os
import subprocess
import sys

import imageio_ffmpeg
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compose import LC, LN, badge, font  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
VID = os.path.join(HERE, "video")
TITLE = {"cap90_person_approach_1p2mps_run01": "접근 A · 사람 1.2 m/s 접근 후 1.5 m 앞 정지",
         "cap91_forklift_approach_stop6m_run01": "접근 B · 지게차 2.5 m/s 접근 후 약 6 m 앞 정지",
         "cap92_truck_approach_reverse_run01": "접근 C · 트럭 3 m/s 접근 후 후진 이탈"}
CLS = {"person": "사람", "forklift": "지게차", "truck_empty": "트럭"}
W, HH, HB = 1920, 150, 130


def frame(img, tl, k, title):
    can = Image.new("RGB", (W, HH + img.height + HB), (24, 26, 30))
    can.paste(img, (0, HH))
    d = ImageDraw.Draw(can)
    lv = tl["scene"][k]
    ob = tl["objects"][0]
    d.text((32, 22), title, font=font(48, True), fill="white")
    txt = f"{LN[lv]}"
    x = W - 32 - d.textlength(txt, font=font(56, True)) - 28
    badge(d, x, 14, lv, txt, font(56, True))
    ttc = "TTC 없음 (접근하지 않음)" if ob["ttc"][k] is None else f"TTC {ob['ttc'][k]:.1f} 초"
    d.text((34, 92), f"{tl['t'][k]:5.1f} 초   ·   {CLS.get(ob['cls'], ob['cls'])}–크레인 면 거리 {ob['d'][k]:.1f} m   ·   {ttc}",
           font=font(34), fill=(215, 220, 228))
    # time line
    y0 = HH + img.height + 22
    n = len(tl["t"])
    x0, x1 = 40, W - 40
    for i in range(n):
        xa = x0 + (x1 - x0) * i / n
        xb = x0 + (x1 - x0) * (i + 1) / n
        d.rectangle([xa, y0, xb + 1, y0 + 46], fill=LC[tl["scene"][i]])
    xc = x0 + (x1 - x0) * (k + 0.5) / n
    d.polygon([(xc - 12, y0 - 14), (xc + 12, y0 - 14), (xc, y0 + 2)], fill="white")
    d.line([(xc, y0), (xc, y0 + 46)], fill="white", width=4)
    for s in range(0, int(tl["t"][-1]) + 1, 2):
        xs = x0 + (x1 - x0) * (s * tl["hz"]) / n
        d.text((xs, y0 + 62), f"{s}s", font=font(22), fill=(160, 165, 175), anchor="mt")
    return can


def encode(frames_dir, out_mp4, frames):
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", "10", "-i", os.path.join(frames_dir, "c_%04d.jpg"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-vf", "scale=1920:-2", out_mp4], check=True)


if __name__ == "__main__":
    lst = []
    for bag, title in TITLE.items():
        src = os.path.join(VID, bag)
        tl = json.load(open(os.path.join(src, "timeline.json")))
        out = os.path.join(src, "comp")
        os.makedirs(out, exist_ok=True)
        n = len(tl["t"])
        for k in range(n):
            img = Image.open(os.path.join(src, f"frame_{k:04d}.jpg")).convert("RGB")
            frame(img, tl, k, title).save(os.path.join(out, f"c_{k:04d}.jpg"), quality=90)
        mp4 = os.path.join(VID, bag + "_risk.mp4")
        encode(out, mp4, n)
        lst.append(mp4)
        ch = []
        prev = None
        for k, lv in enumerate(tl["scene"]):
            if lv != prev:
                ch.append(f"{tl['t'][k]:.1f}s {LN[lv]}(d={tl['objects'][0]['d'][k]}, ttc={tl['objects'][0]['ttc'][k]})")
                prev = lv
        print(bag, n, "frames:", " -> ".join(ch))
    with open(os.path.join(VID, "list.txt"), "w", encoding="utf-8") as f:
        f.writelines(f"file '{p}'\n" for p in lst)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i",
                    os.path.join(VID, "list.txt"), "-c", "copy", os.path.join(HERE, "approach_risk_all.mp4")], check=True)
    print("combined:", os.path.join(HERE, "approach_risk_all.mp4"))
