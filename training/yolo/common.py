"""Shared bits: class list, GT box projection, label rule, read-only bag access."""
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import os  # noqa: E402
# paths: folders of this repository unless set in the environment (see README)
_ISAAC_DIR = os.environ.get("CAPSTONE_ISAAC", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "simulation", "isaac")))
_BAGS_1ST = os.environ.get("CAPSTONE_BAGS_1ST", os.path.join(os.path.expanduser("~"), "Downloads", "rosbag_20261009", "캡스톤디자인2_ROSbag_20261009"))

ROOT = Path(__file__).parent
ISAAC = Path(_ISAAC_DIR)
DATA = Path(_BAGS_1ST)
sys.path.insert(0, str(ISAAC))
import rosbag_io as rb  # noqa: E402
import scene_lib as sl  # noqa: E402

CLASSES = ["person", "car", "truck_empty", "truck_loaded", "forklift", "excavator", "telehandler", "scissor_lift", "bicycle",
           "air_compressor", "gas_cylinder_cart", "drum_hand_truck", "ibc_tank", "industrial_drum", "pallet", "traffic_cone",
           "hand_cart", "storage_rack", "keel_block", "cargo_pile", "palletized_wood_crate", "wood_crate",
           "large_vehicle"]  # v2 (2026-11-25): bus, fire engine, box/dump/semi truck, wheel loader, minibus; indices 0-21 unchanged
CLASSES_V1 = CLASSES[:22]  # the 22-class models released up to 2026-11-08
CID = {c: i for i, c in enumerate(CLASSES)}
W, H = 1920, 1080
MIN_PX, MIN_VIS = 5.0, 0.35  # smaller than this, or less than this share inside the image: not a label

# single holdout: whole bags (front/back or yaw or distance never seen in training) + the end of S7
HOLDOUT = {"cap01a_gallery_vehicles_25m_s01_yaw000_run01", "cap01b_gallery_props_18m_s01_yaw000_run01",
           "cap02_row_sweep_3p_1_50_s02_x003.0m_run01", "cap02_row_sweep_3p_1_50_s06_x007.0m_run01",
           "cap02_row_sweep_3p_1_50_s10_x011.0m_run01", "cap02_row_sweep_3p_1_50_s14_x015.0m_run01",
           "cap02_row_sweep_3p_1_50_s17_x030.0m_run01", "cap02_row_sweep_3p_1_50_s21_x050.0m_run01",
           "s10_yaw_sweep_vehicles_s01_yaw045_run01", "s10_yaw_sweep_vehicles_s05_yaw225_run01"}
TUNE = {"cap02_row_sweep_3p_1_50_s04_x005.0m_run01", "cap02_row_sweep_3p_1_50_s19_x040.0m_run01", "s10_yaw_sweep_vehicles_s03_yaw135_run01"}
S7 = "cap07_truck_crossing_25m_s00_static_run01"


def split_v2(bag, variant="d"):
    """v2 split (2026-11-26), by physical layout so no TRAIN layout is in tune or holdout (audit: S1a/S1b holdout bags
    were the training layout turned 180 deg, S7 holdout frames copied its first training seconds).
    variant "b" (first v2 delivery, superseded by "d"):
      train   S2 train distances
      tune    S4 (all 8 yaw bags, one vehicle layout) + S1b (both bags, props) + S2 tune distances
      holdout S1a (both bags) + S7 (whole) + S2 holdout distances
    variant "c" (kept as runs/*_v2c_s4train_alt): S4 -> train, S1a yaw180 -> tune, S1a yaw000 -> holdout. Its 26-frame
    tune set stopped YOLO at epoch 7; it was better on 1st-release trucks but worse overall (see results/README_v2.md).
    S2 is one row of three people moved 1-50 m; its bags keep the original distance split."""
    if variant == "d":  # delivered (2026-11-26): no 1st-release layout in two splits at all
        # train S2 (all 22 distance bags: one row of three people) + S4 (8 yaw bags: real 1st-release trucks and cars;
        # without them v2b boxed real trucks as cars), tune S1a (vehicles, both bags) + S1b (props, both bags),
        # holdout S7 (truck crossing + 2 people). Each layout group sits in exactly one split. Earlier variants follow.
        if bag.startswith("cap07"):
            return "holdout"
        if bag.startswith(("cap01a", "cap01b")):
            return "tune"
        return "train"
    if variant == "c":
        if bag.startswith("cap01a"):
            return "tune" if "_yaw180_" in bag else "holdout"
        if bag.startswith("cap07") or (bag.startswith("cap02") and bag in HOLDOUT):
            return "holdout"
        if bag.startswith("cap01b") or (bag.startswith("cap02") and bag in TUNE):
            return "tune"
        return "train"
    if bag.startswith(("cap01a", "cap07")) or (bag.startswith("cap02") and bag in HOLDOUT):
        return "holdout"
    if bag.startswith(("cap01b", "s10_yaw_sweep")) or (bag.startswith("cap02") and bag in TUNE):
        return "tune"
    return "train"
S7_HOLDOUT_FROM = 0.7  # last 30 % of the MEASURING frames
S7_TUNE_FROM = 0.55  # the 55-70 % stretch of S7 helps decide early stopping


# parked objects of the shipyard that the GT does not list (eval x, y, class or None, half L, half W, H)
BACKGROUND = [(51.6, -13.3, "car", 2.2, 1.0, 1.5), (44.6, -15.0, "forklift", 1.9, 0.8, 2.3), (124.4, -12.9, "forklift", 1.9, 0.8, 2.3),
              (150.0, -13.5, "car", 2.2, 1.0, 1.5), (175.0, -14.0, "car", 2.2, 1.0, 1.5), (37.5, 26.3, "drum_hand_truck", 0.4, 0.4, 1.2),
              (28.8, 24.8, "drum_hand_truck", 0.4, 0.4, 1.2), (28.8, -19.6, None, 1.0, 1.0, 2.0), (63.4, -4.2, None, 1.0, 1.0, 2.0),
              (86.6, 18.3, None, 1.0, 1.0, 2.0)]


def background_boxes(cam, ox=398.88435030873717, oy=0.052, margin=1.25):
    """Image boxes of those parked objects: (class or None, box)."""
    out = []
    for x, y, c, hl, hw, h in BACKGROUND:
        hl, hw = hl * margin, hw * margin
        P = np.array([[x + a + ox, y + b + oy, z] for a in (-hl, hl) for b in (-hw, hw) for z in (0.0, h * margin)])
        u, v, z = cam.project(P)
        if (z > 0.3).all() and u.max() > 0 and u.min() < W and v.max() > 0 and v.min() < H:
            out.append((c, (max(u.min(), 0), max(v.min(), 0), min(u.max(), W), min(v.max(), H))))
    return out


# the same parked objects as they appear in the original frames (fixed camera, measured in pixels): ignore regions
REAL_IGNORE = [(1186, 80, 1276, 130), (1276, 84, 1326, 144), (1586, 132, 1646, 214), (1036, 72, 1068, 108), (1015, 10, 1095, 52),
               (170, 180, 195, 212), (290, 128, 322, 168), (215, 84, 245, 112), (596, 80, 622, 132), (640, 46, 720, 68), (738, 35, 768, 78)]


class Cam:
    def __init__(self, rig_or_q, t=None, K=None):
        self.R, self.T, self.K = sl.quat_to_mat(rig_or_q), np.asarray(t, float), np.asarray(K, float).reshape(3, 3)

    def project(self, P):
        pc = (np.asarray(P, float) - self.T) @ self.R
        z = -pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.K[0, 0] * pc[:, 0] / z + self.K[0, 2]
            v = -self.K[1, 1] * pc[:, 1] / z + self.K[1, 2]
        return u, v, z


def rig_cam():
    C = json.load(open(ISAAC / "scenes" / "rig.json"))["camera"]
    return Cam(C["q_xyzw"], C["t"], C["K"])


def box2d(corners, cam):
    """Projected 3D box clipped to the image, or None if it fails the label rule."""
    u, v, z = cam.project(corners)
    if (z <= 0.3).any():
        return None
    x0, x1, y0, y1 = u.min(), u.max(), v.min(), v.max()
    full = (x1 - x0) * (y1 - y0)
    cx0, cx1, cy0, cy1 = max(x0, 0), min(x1, W), max(y0, 0), min(y1, H)
    if cx1 - cx0 < MIN_PX or cy1 - cy0 < MIN_PX or (cx1 - cx0) * (cy1 - cy0) < MIN_VIS * full:
        return None
    return cx0, cy0, cx1, cy1


def yolo_line(cid, b):
    x0, y0, x1, y1 = b
    return f"{cid} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}"


def bag_dirs():
    return {p.parent.name: p for p in DATA.glob("*/*/bag")}


class Bag:
    """Read-only access to one original bag (never opened for writing)."""

    def __init__(self, bag_dir):
        uri = "file:" + str(Path(bag_dir) / "bag_0.db3").replace("\\", "/") + "?mode=ro&immutable=1"
        self.c = sqlite3.connect(uri, uri=True)
        self.topics = {n: i for i, n in self.c.execute("select id,name from topics")}

    def gt(self):
        q = "select data from messages where topic_id=? order by timestamp"
        return [json.loads(rb.read_string(bytes(b))) for (b,) in self.c.execute(q, (self.topics["/eval/ground_truth"],))]

    def scene_info(self):
        q = "select data from messages where topic_id=? limit 1"
        return json.loads(rb.read_string(bytes(self.c.execute(q, (self.topics["/eval/scene_info"],)).fetchone()[0])))

    def images(self):
        """(stamp_ns, rgb) in time order, lazily."""
        q = "select data from messages where topic_id=? order by timestamp"
        for (b,) in self.c.execute(q, (self.topics["/rgb"],)):
            m = rb.read_image(bytes(b))
            yield int(round(m["t"] * 1e9)), np.frombuffer(m["data"], np.uint8).reshape(m["h"], m["w"], 3)

    def clouds(self):
        q = "select data from messages where topic_id=? order by timestamp"
        for (b,) in self.c.execute(q, (self.topics["/point_cloud_A"],)):
            m = rb.read_pc2(bytes(b))
            yield int(round(m["t"] * 1e9)), rb.pc2_xyz(m)
