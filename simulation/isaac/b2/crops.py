import json, glob, os, sys
import numpy as np
from PIL import Image, ImageDraw
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import scene_lib as sl
# paths: folders of this repository unless set in the environment (see README)
_BAGS_2ND = os.environ.get("CAPSTONE_BAGS_2ND", os.path.join(os.path.expanduser("~"), "Downloads", "rosbag_20261122", "캡스톤디자인2_ROSbag_2차_20261122"))
SRC = _BAGS_2ND
F = os.path.join(ROOT, "b2", "frames")
rig = sl.rig_from_bag(glob.glob(SRC + r"\S01*\*\bag\bag_0.db3")[0])
C = rig["camera"]; K = np.array(C["K"]).reshape(3, 3); R = sl.quat_to_mat(C["q_xyzw"]); T = np.array(C["t"])
def proj(P):
    pc = (np.asarray(P) - T) @ R
    X, Y, Z = pc[:, 0], -pc[:, 1], -pc[:, 2]
    return np.stack([K[0, 0] * X / Z + K[0, 2], K[1, 1] * Y / Z + K[1, 2]], 1)
tiles = []
for g in sorted(glob.glob(SRC + r"\*\*\gt.json")):
    gt = json.load(open(g, encoding="utf-8"))
    im = Image.open(glob.glob(os.path.join(F, gt["bag_name"] + "_0000.png"))[0])
    for o in gt["ground_truth"]:
        if o["object_class"] == "person": continue
        uv = proj(o["box_corners_world"]); x0, y0 = uv.min(0) - 8; x1, y1 = uv.max(0) + 8
        c = o["box_corners_world"]; bx = sl.box_from_corners(c)
        cr = im.crop((int(x0), int(y0), int(x1), int(y1)))
        s = 220 / max(cr.size); cr = cr.resize((max(1, int(cr.width * s)), max(1, int(cr.height * s))))
        t = Image.new("RGB", (240, 260), "black"); t.paste(cr, (10, 10)); d = ImageDraw.Draw(t)
        d.text((4, 236), f"{o['object_class']} {bx['size'][0]:.2f}x{bx['size'][1]:.2f}x{bx['size'][2]:.2f}", fill="white")
        tiles.append(t); print(gt["bag_name"][:24], o["object_id"], o["object_class"], [round(v, 2) for v in bx["size"]], round(bx["yaw_deg"], 1), round(o["world_yaw_deg"], 1))
S = Image.new("RGB", (240 * 6, 260 * ((len(tiles) + 5) // 6)))
for i, t in enumerate(tiles): S.paste(t, ((i % 6) * 240, (i // 6) * 260))
S.save(os.path.join(ROOT, "b2", "veh_crops.jpg"), quality=90)
json.dump(rig, open(os.path.join(ROOT, "b2", "rig_b2.json"), "w"), indent=1)
