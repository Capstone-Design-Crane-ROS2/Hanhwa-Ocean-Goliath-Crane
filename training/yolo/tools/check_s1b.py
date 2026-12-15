"""Which S1b object does the real-time scorer count but the offline label rule drop? Plus NUC summary per scenario."""
import csv

import numpy as np

from common import Bag, bag_dirs, box2d, rig_cam

cam = rig_cam()
for bag in ("cap01b_gallery_props_18m_s01_yaw000_run01", "cap01b_gallery_props_18m_s00_yaw180_run01"):
    b = Bag(bag_dirs()[bag])
    info = b.scene_info()
    boxes = {g["object_id"]: g["box_corners_world"] for g in info["ground_truth"]}
    g = [x for x in b.gt() if x["measurement_state"] == "MEASURING"][0]
    print(bag, "objects", len(g["objects"]))
    for o in g["objects"]:
        c = np.asarray(o.get("box_corners_world") or boxes[o["object_id"]], float)
        u, v, z = cam.project(c)
        if box2d(c, cam) is None:
            print("  dropped by label rule:", o["object_class"], "u", round(u.min()), round(u.max()), "v", round(v.min()), round(v.max()))
rows = list(csv.DictReader(open("results/nuc_all_cached.csv", encoding="utf-8")))
for s in ("S1a", "S1b", "S2", "S4", "S7"):
    r = [x for x in rows if x["scenario"] == s]
    f = [float(x["fps"]) for x in r]
    hz = [float(x["replay_hz"]) for x in r]
    rec, proc, drop = sum(int(x["images_received"]) for x in r), sum(int(x["processed"]) for x in r), sum(int(x["dropped"]) for x in r)
    obj = sum(int(x["objects"]) for x in r)
    found = sum(int(x["objects"]) * float(x["found"]) for x in r) / obj
    print(s, "bags", len(r), "hz", min(hz), max(hz), "fps", min(f), max(f), "recv", rec, "proc", proc, "drop", drop, f"{100 * drop / rec:.1f}%", "found", round(found, 3))
print("all over replay:", all(float(x["fps"]) > float(x["replay_hz"]) for x in rows), "ms", min(float(x["total_ms"]) for x in rows), max(float(x["total_ms"]) for x in rows))
