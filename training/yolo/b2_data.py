"""2nd sensor release (rosbag 2026-11-22, full-revolution LiDAR, 30 Hz camera): shared split, frame choice and class map
for the YOLO (build_b2.py) and LiDAR (capstone_lidar/prep_b2.py) training data. Bags are only read.

Split is by whole bag (no frame of one bag in two splits):
  holdout  S06 large vehicles (bus, fire engine, minibus, ambulance: never seen in real training),
           S10 crane moving (moving camera, new viewpoint)
  tune     S03 people + vehicles mixed, S08 person crossing (early stopping, with the 1st-release tune frames)
  train    S01 S02 S04 S05 S07 S09
"""
import glob
import json
import os
import sys

import numpy as np
# paths: folders of this repository unless set in the environment (see README)
_ISAAC_DIR = os.environ.get("CAPSTONE_ISAAC", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "simulation", "isaac")))

ISAAC = _ISAAC_DIR
sys.path[:0] = [os.path.join(ISAAC, "b2"), ISAAC]

# bag key (scenes/capstone_b2_<key>_*.json) -> scenario name used in the release
KEYS = {"01": "S01", "02": "S02", "03": "S03", "04": "S04", "06": "S05", "07": "S06", "08": "S07", "09": "S08", "10": "S09", "12": "S10"}
SPLIT = {"S01": "train", "S02": "train", "S04": "train", "S05": "train", "S07": "train", "S09": "train",
         "S03": "tune", "S08": "tune", "S06": "holdout", "S10": "holdout"}
# v2e (delivered): S08 (68 moving frames, person crossing) is the large 2nd-release tune bag. v2d had S04 there instead:
# with S04 out of training the LiDAR detector found only 56 % of the new-sensor people (S04 is the only moving-person
# bag left for training); S08 crosses S04's path in 2 of 68 frames; v2.1 drops those 2 (DROP_SHARED).
# 2nd-release GT class -> v2 model class
CLASS_MAP = {"person": "person", "bicycle": "bicycle", "car_sedan": "car", "sedan_mid": "car", "suv_sportage": "car", "suv_sorento": "car",
             "van_starex": "car", "van_staria": "car", "ambulance_staria": "car", "forklift": "forklift", "forklift_electric": "forklift",
             "truck_flatbed": "truck_empty", "minibus": "large_vehicle", "bus": "large_vehicle", "fire_pumper": "large_vehicle"}
# v2.1: tune/holdout frames whose object stands where a same-class TRAIN object stands (bird's-eye IoU >= 0.3) are
# dropped; found by the check in dataset/b2_drop_shared.json (2 S08 frames: its walker crosses S04's path)
DROP_SHARED = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset", "b2_drop_shared.json")))
STATIC_FRAMES = 6  # nothing moves: frames differ only by render noise
MOVING_EVERY = 10  # something moves: every 10th camera frame (3 Hz)


def measuring_frames(S):
    """(camera key, GT message) of the chosen MEASURING frames of a perception.Scene, in time order."""
    out = []
    for k in sorted(S.cam):
        g = S.gt.get(min(S.gt, key=lambda s: abs(s - k * 1e9 / 30)) if S.gt else None)
        if g is not None and abs(g["camera_stamp_ns"] - k * 1e9 / 30) <= 2e7 and g["measurement_state"] == "MEASURING":
            out.append((k, g))
    moving = bool(S.sc.get("crane_motion")) or any(o.get("motion") for o in S.sc["objects"])
    if moving:
        drop = set(DROP_SHARED.get(next((v for k, v in KEYS.items() if S.bag.startswith(f"capstone_b2_{k}_")), ""), []))
        return [(k, g) for k, g in out[::MOVING_EVERY] if g["camera_stamp_ns"] not in drop], True
    idx = np.linspace(0, len(out) - 1, STATIC_FRAMES).astype(int)
    return [out[i] for i in idx], False


def bag_of(key):
    return os.path.basename(glob.glob(os.path.join(ISAAC, "scenes", f"capstone_b2_{key}_*.json"))[0])[:-5]
