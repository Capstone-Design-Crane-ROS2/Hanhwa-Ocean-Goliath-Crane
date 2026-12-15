"""Per-object yaw / speed over time in the original 2nd-release GT (persons: do they turn around?)."""
import glob, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import rosbag_io as rb
# paths: folders of this repository unless set in the environment (see README)
_BAGS_2ND = os.environ.get("CAPSTONE_BAGS_2ND", os.path.join(os.path.expanduser("~"), "Downloads", "rosbag_20261122", "캡스톤디자인2_ROSbag_2차_20261122"))
SRC = _BAGS_2ND
for db in sorted(glob.glob(os.path.join(SRC, "*", "*", "bag", "bag_0.db3"))):
    bag = db.split(os.sep)[-3]
    if not any(k in bag for k in ("_04_", "_09_", "_10_", "_12_")):
        continue
    gts = [json.loads(rb.read_string(b)) for _, b in rb.BagReader(db).messages("/eval/ground_truth")]
    objs = {}
    for g in gts:
        for o in g["objects"]:
            objs.setdefault(o["object_id"], []).append((g["camera_stamp_ns"] * 1e-9, o["world_yaw_deg"], o["ground_truth_world"]["x"], o["ground_truth_world"]["y"], o["object_class"]))
    print(bag)
    for k, v in objs.items():
        a = np.array([x[:4] for x in v], float)
        sp = np.hypot(np.diff(a[:, 2]), np.diff(a[:, 3])) / np.maximum(np.diff(a[:, 0]), 1e-6)
        yaws = np.unique(np.round(a[:, 1]))
        print(f"  {k:28s} {v[0][4]:12s} yaw values {yaws[:8]} n={len(yaws)}  speed max {sp.max():.2f} med(moving) {np.median(sp[sp>0.05]) if (sp>0.05).any() else 0:.2f}")
