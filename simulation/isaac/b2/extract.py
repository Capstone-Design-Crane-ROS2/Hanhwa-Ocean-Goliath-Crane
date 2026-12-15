"""Extract reference data from the 2nd-release bags: first camera frame (png + gt json) per bag, a few frames
over time for moving bags, and the LiDAR accumulated in the world frame (npy, float32)."""
import glob, json, os, sys
import numpy as np
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import rosbag_io as rb, scene_lib as sl
# paths: folders of this repository unless set in the environment (see README)
_BAGS_2ND = os.environ.get("CAPSTONE_BAGS_2ND", os.path.join(os.path.expanduser("~"), "Downloads", "rosbag_20261122", "캡스톤디자인2_ROSbag_2차_20261122"))

SRC = _BAGS_2ND
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frames")

def img(msg):
    m = rb.read_image(msg)
    a = np.frombuffer(m["data"], np.uint8).reshape(m["h"], m["w"], -1)[:, :, :3]
    return a if m["enc"].startswith("rgb") else a[:, :, ::-1]

for db in sorted(glob.glob(os.path.join(SRC, "*", "*", "bag", "bag_0.db3"))):
    bag = db.split(os.sep)[-3]
    r = rb.BagReader(db)
    tfs = {t["child"]: t for t in rb.read_tf(r.first("/tf_static"))} if r.messages("/tf_static") else {}
    tfdyn = [(rb.read_tf(b)) for _, b in r.messages("/tf")]
    tft = np.array([rc for rc, _ in r.messages("/tf")]) if tfdyn else None
    gts = [json.loads(rb.read_string(b)) for _, b in r.messages("/eval/ground_truth")]
    rgbs = r.messages("/rgb")
    stamps = [rb.read_image(b)["t"] for _, b in rgbs]
    n = len(rgbs)
    picks = [0] if n < 200 else list(range(0, n, max(1, n // 12)))
    for k in picks:
        Image.fromarray(img(rgbs[k][1])).save(os.path.join(OUT, f"{bag}_{k:04d}.png"))
    gmap = {g["camera_stamp_ns"]: g for g in gts}
    json.dump(dict(stamps=stamps, picks=picks, gts=[gmap.get(int(round(stamps[k] * 1e9))) for k in picks],
                   tf_static=tfs), open(os.path.join(OUT, f"{bag}.json"), "w"))
    # LiDAR -> world
    acc = []
    pcs = r.messages("/point_cloud_A")
    for i, (rc, b) in enumerate(pcs):
        m = rb.read_pc2(b)
        if tfdyn:
            j = int(np.argmin(np.abs(tft - rc)))
            L = next(t for t in tfdyn[j] if t["child"] == "OS1_A")
        else:
            L = tfs["OS1_A"]
        R, T = sl.quat_to_mat(L["q_xyzw"]), np.array(L["t"])
        p = rb.pc2_xyz(m).astype(float) @ R.T + T
        acc.append(p[:: (1 if n < 200 else 4)].astype(np.float32))
        if n >= 200 and i > 40 and not tfdyn:
            break
    acc = np.concatenate(acc)
    np.save(os.path.join(OUT, f"{bag}_lidar_world.npy"), acc)
    print(bag, n, "frames,", len(acc), "lidar pts", "dyn tf" if tfdyn else "")
