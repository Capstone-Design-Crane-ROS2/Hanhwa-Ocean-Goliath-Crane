"""Clean background plate for the 2nd-release site: per-pixel median of every static-camera frame with the
GT objects (box projection, dilated) and their ground shadows masked out."""
import glob, json, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import scene_lib as sl
# paths: folders of this repository unless set in the environment (see README)
_BAGS_2ND = os.environ.get("CAPSTONE_BAGS_2ND", os.path.join(os.path.expanduser("~"), "Downloads", "rosbag_20261122", "캡스톤디자인2_ROSbag_2차_20261122"))
F = os.path.join(ROOT, "b2", "frames")
SRC = _BAGS_2ND
rig = json.load(open(os.path.join(ROOT, "b2", "rig_b2.json")))
C = rig["camera"]; K = np.array(C["K"]).reshape(3, 3); R = sl.quat_to_mat(C["q_xyzw"]); T = np.array(C["t"])
W, H = C["width"], C["height"]
def proj(P):
    pc = (np.asarray(P, float) - T) @ R
    X, Y, Z = pc[:, 0], -pc[:, 1], -pc[:, 2]
    Z = np.maximum(Z, 0.1)
    return np.stack([K[0, 0] * X / Z + K[0, 2], K[1, 1] * Y / Z + K[1, 2]], 1)
def hull(uv):
    P = sorted(set(map(tuple, np.round(uv, 2).tolist())))
    if len(P) < 3:
        return P
    cr = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in P:
        while len(lo) >= 2 and cr(lo[-2], lo[-1], p) <= 0: lo.pop()
        lo.append(p)
    for p in reversed(P):
        while len(up) >= 2 and cr(up[-2], up[-1], p) <= 0: up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]
SUN = np.array([0.0, 0.0, 1.0])
imgs, masks = [], []
gt_static = {}
for g in glob.glob(SRC + r"\*\*\gt.json"):
    d = json.load(open(g, encoding="utf-8")); gt_static[d["bag_name"]] = d
for js in sorted(glob.glob(os.path.join(F, "*.json"))):
    bag = os.path.basename(js)[:-5]
    if "crane_dartout" in bag:
        continue
    d = json.load(open(js))
    for k, g in zip(d["picks"], d["gts"]):
        im = np.asarray(Image.open(os.path.join(F, f"{bag}_{k:04d}.png")).convert("RGB"))
        m = Image.new("L", (W, H), 0); dr = ImageDraw.Draw(m)
        objs = gt_static[bag]["ground_truth"]
        cur = {o["object_id"]: o for o in (g["objects"] if g else [])}
        for o in objs:
            c = np.asarray(cur.get(o["object_id"], {}).get("box_corners_world") or o["box_corners_world"], float)
            if o.get("moving") and o["object_id"] in cur and "box_corners_world" not in cur[o["object_id"]]:
                gw = cur[o["object_id"]]["ground_truth_world"]; c = c + [gw["x"] - o["world_position"][0], gw["y"] - o["world_position"][1], 0]
            hz = c[:, 2].max()
            # box + a generous ground footprint around it for the shadow (any sun direction, length <= 1.2 h)
            ext = []
            for a in np.radians(np.arange(0, 360, 30)):
                ext.append(c[:4] + [1.2 * hz * np.cos(a), 1.2 * hz * np.sin(a), 0])
            P = np.concatenate([c] + ext)
            dr.polygon(hull(proj(P)), fill=255)
        m = np.asarray(m.filter(ImageFilter.MaxFilter(9))) > 0
        imgs.append(im); masks.append(m)
        print(bag, k, m.mean().round(3))
A = np.stack(imgs).astype(np.float32); M = np.stack(masks)
A[M] = np.nan
plate = np.nanmedian(A, axis=0)
cnt = (~M).sum(0)
print("pixels with no clean sample:", int((cnt == 0).sum()))
plate = np.nan_to_num(plate, nan=128).clip(0, 255).astype(np.uint8)
os.makedirs(os.path.join(ROOT, "a", "env_b2"), exist_ok=True)
Image.fromarray(plate).save(os.path.join(ROOT, "a", "env_b2", "plate.png"))
Image.fromarray(((cnt == 0) * 255).astype(np.uint8)).save(os.path.join(ROOT, "b2", "plate_holes.png"))
