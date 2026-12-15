"""Side-by-side crops (original | Isaac) of every non-person object at one MEASURING frame, with crop PSNR and
mean colour.  ../../training/yolo/venv/Scripts/python.exe b2/veh_compare.py [tag] -> out/compare_b2/veh_compare_<tag>.jpg"""
import glob, json, os, sys
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crosscheck as cc  # noqa: E402
import rosbag_io as rb  # noqa: E402
tag = sys.argv[1] if len(sys.argv) > 1 else "now"
tiles, rows = [], []
for key in ["02", "03", "06", "07", "10", "12"]:
    bag = os.path.basename(glob.glob(os.path.join(cc.ROOT, "scenes", f"capstone_b2_{key}_*.json"))[0])[:-5]
    sc = json.load(open(os.path.join(cc.ROOT, "scenes", bag + ".json"), encoding="utf-8"))
    cc.CORNERS.update({o["object_id"]: o["box_corners_world"] for o in sc["objects"]})
    A, B = cc.Bag(glob.glob(os.path.join(cc.SRC, "*", bag, "bag"))[0]), cc.Bag(os.path.join(cc.ROOT, "out", bag + "_isaac"), ro=False)
    K = list(rb.read_caminfo(A.all("/camera_info")[0])["K"])
    gts = [json.loads(rb.read_string(b)) for b in A.all("/eval/ground_truth")]
    ca, cb = cc.stamps(A, "/rgb", 30), cc.stamps(B, "/rgb", 30)
    meas = [g for g in gts if g["measurement_state"] == "MEASURING" and round(g["camera_stamp_ns"] * 30 / 1e9) in cb]
    g = meas[len(meas) // 3] if key not in ("10", "12") else meas[len(meas) // 2]
    k = round(g["camera_stamp_ns"] * 30 / 1e9)
    ia, ib = cc.image(A, ca[k]), cc.image(B, cb[k])
    tf = cc.tf_at(A, k / 30)["camera_A"]
    for o in g["objects"]:
        if o["object_class"] in ("person",):
            continue
        u, v, z = cc.project(cc.corners(o), tf, K)
        if (z <= 0.3).any():
            continue
        x0, x1 = int(max(u.min() - 6, 0)), int(min(u.max() + 6, 1920))
        y0, y1 = int(max(v.min() - 6, 0)), int(min(v.max() + 6, 1080))
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        a, b = ia[y0:y1, x0:x1], ib[y0:y1, x0:x1]
        p = cc.psnr(a, b)
        rows.append(dict(key=key, id=o["object_id"], cls=o["object_class"], psnr=round(float(p), 2), px=(x1 - x0) * (y1 - y0),
                         mean_o=a.reshape(-1, 3).mean(0).round(1).tolist(), mean_i=b.reshape(-1, 3).mean(0).round(1).tolist()))
        s = 230 / max(a.shape[:2])
        ta = Image.fromarray(a).resize((max(1, int(a.shape[1] * s)), max(1, int(a.shape[0] * s))))
        tb = Image.fromarray(b).resize(ta.size)
        t = Image.new("RGB", (480, 262), (20, 20, 20))
        t.paste(ta, (5, 5)); t.paste(tb, (245, 5))
        ImageDraw.Draw(t).text((5, 244), f"S{key} {o['object_class']}  {p:.1f} dB", fill="white")
        tiles.append(t)
W = 4
S = Image.new("RGB", (480 * W, 262 * ((len(tiles) + W - 1) // W)))
for i, t in enumerate(tiles):
    S.paste(t, ((i % W) * 480, (i // W) * 262))
out = os.path.join(cc.ROOT, "out", "compare_b2", f"veh_compare_{tag}.jpg")
S.save(out, quality=88)
json.dump(rows, open(out[:-4] + ".json", "w"), indent=1)
for r in rows:
    print(r["key"], r["cls"], r["psnr"], r["mean_o"], r["mean_i"])
print("mean", round(np.mean([r["psnr"] for r in rows]), 2), out)
