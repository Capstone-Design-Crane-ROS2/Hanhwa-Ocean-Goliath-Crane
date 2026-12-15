"""Vehicle crops from Isaac snapshots (out/b2snap/<bag>.png) vs the original first frame (b2/frames/<bag>_0000.png).
  python b2\veh_snap.py [tag] -> out/compare_b2/veh_snap_<tag>.jpg + .json"""
import glob, json, os, sys
import numpy as np
from PIL import Image, ImageDraw
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import scene_lib as sl  # noqa: E402
rig = json.load(open(os.path.join(ROOT, "b2", "rig_b2.json")))
C = rig["camera"]; K = np.array(C["K"]).reshape(3, 3); R = sl.quat_to_mat(C["q_xyzw"]); T = np.array(C["t"])
tag = sys.argv[1] if len(sys.argv) > 1 else "now"


def proj(P):
    pc = (np.asarray(P) - T) @ R
    X, Y, Z = pc[:, 0], -pc[:, 1], -pc[:, 2]
    return np.stack([K[0, 0] * X / Z + K[0, 2], K[1, 1] * Y / Z + K[1, 2]], 1)


def psnr(a, b):
    return 10 * np.log10(255 ** 2 / max(((a.astype(float) - b.astype(float)) ** 2).mean(), 1e-9))


rows, tiles = [], []
for key in ["02", "03", "06", "07"]:
    bag = os.path.basename(glob.glob(os.path.join(ROOT, "scenes", f"capstone_b2_{key}_*.json"))[0])[:-5]
    sc = json.load(open(os.path.join(ROOT, "scenes", bag + ".json"), encoding="utf-8"))
    io = np.asarray(Image.open(os.path.join(ROOT, "b2", "frames", bag + "_0000.png")).convert("RGB"))
    ii = np.asarray(Image.open(os.path.join(ROOT, "out", "b2snap", bag + ".png")).convert("RGB"))
    for o in sc["objects"]:
        if o["object_class"] == "person":
            continue
        uv = proj(o["box_corners_world"])
        x0, y0 = np.maximum(uv.min(0) - 6, 0).astype(int)
        x1, y1 = np.minimum(uv.max(0) + 6, [1920, 1080]).astype(int)
        a, b = io[y0:y1, x0:x1], ii[y0:y1, x0:x1]
        rows.append(dict(key=key, cls=o["object_class"], psnr=round(float(psnr(a, b)), 2),
                         mean_o=a.reshape(-1, 3).mean(0).round(1).tolist(), mean_i=b.reshape(-1, 3).mean(0).round(1).tolist()))
        s = 230 / max(a.shape[:2])
        ta = Image.fromarray(a).resize((max(1, int(a.shape[1] * s)), max(1, int(a.shape[0] * s))))
        t = Image.new("RGB", (480, 262), (20, 20, 20)); t.paste(ta, (5, 5)); t.paste(Image.fromarray(b).resize(ta.size), (245, 5))
        ImageDraw.Draw(t).text((5, 244), f"S{key} {o['object_class']}  {rows[-1]['psnr']:.1f} dB", fill="white")
        tiles.append(t)
S = Image.new("RGB", (480 * 4, 262 * ((len(tiles) + 3) // 4)))
for i, t in enumerate(tiles):
    S.paste(t, ((i % 4) * 480, (i // 4) * 262))
out = os.path.join(ROOT, "out", "compare_b2", f"veh_snap_{tag}.jpg")
S.save(out, quality=88); json.dump(rows, open(out[:-4] + ".json", "w"), indent=1)
for r in rows:
    print(r["key"], f"{r['cls']:18s}", r["psnr"], r["mean_o"], r["mean_i"])
print("mean", round(float(np.mean([r["psnr"] for r in rows])), 2))
