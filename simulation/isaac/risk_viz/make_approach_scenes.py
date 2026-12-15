"""Make approach scenarios (not in the recordings) for the risk visualisation.
Objects are copied from existing scenes (same models, already facing the crane: eval yaw 180) and given
a waypoint motion in the eval frame. Writes scenes/cap9x_*.json."""
import copy
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SC = os.path.join(ROOT, "scenes")


def load(name):
    return json.load(open(os.path.join(SC, name + ".json"), encoding="utf-8"))


def pick(scene, cls):
    return copy.deepcopy(next(o for o in scene["objects"] if o["object_class"] == cls))


def place(o, ef, ex, ey, oid):
    """Move object so its eval position is (ex, ey); keep orientation."""
    dx = ex - o["eval_position"][0]
    dy = ey - o["eval_position"][1]
    wx, wy = dx / ef["dx"], dy / ef["sy"]
    o["object_id"] = oid
    o["eval_position"] = [ex, ey, o["eval_position"][2]]
    for k in ("world_position", "box_center_world"):
        o[k] = [o[k][0] + wx, o[k][1] + wy, o[k][2]]
    o["box_corners_world"] = [[c[0] + wx, c[1] + wy, c[2]] for c in o["box_corners_world"]]
    o["proxy"]["center"] = [o["proxy"]["center"][0] + wx, o["proxy"]["center"][1] + wy, o["proxy"]["center"][2]]
    return o


base = load("cap07_truck_crossing_25m_s00_static_run01")  # rig / eval frame shared by every recording
ef = base["eval_frame"]
T0 = base["rig"]["protocol"]["sim_t0_ns"] * 1e-9
SRC = {"person": load("cap02_row_sweep_3p_1_50_s05_x006.0m_run01"),
       "forklift": load("cap01a_gallery_vehicles_25m_s00_yaw180_run01"),
       "truck_empty": load("s10_yaw_sweep_vehicles_s04_yaw180_run01")}

JOBS = [
    # bag, label, class, lane y, eval-x waypoints (object centre), speed
    ("cap90_person_approach_1p2mps_run01", "사람 접근 후 정지", "person", -2.0, [16.0, 1.5], 1.2),
    ("cap91_forklift_approach_stop6m_run01", "지게차 접근 후 6 m 정지", "forklift", 2.0, [30.0, 7.6], 2.5),
    ("cap92_truck_approach_reverse_run01", "트럭 접근 후 후진 이탈", "truck_empty", 0.0, [35.0, 11.0, 35.0], 3.0),
]

for bag, label, cls, y, xs, v in JOBS:
    sc = copy.deepcopy(base)
    sc["case_name"] = bag.rsplit("_run", 1)[0]
    sc["bag_name"] = bag
    sc["label_ko"] = label
    o = place(pick(SRC[cls], cls), ef, xs[0], y, f"A_{cls}_00")
    o["stage_label"] = "approach"
    o["moving"] = True
    o["motion"] = {"type": "waypoints", "points": [[x, y] for x in xs], "speed_mps": v, "loop": False,
                   "epoch_sim_s": T0 + 1.0,
                   "meaning": "synthetic approach for the risk visualisation (not a recording)"}
    sc["objects"] = [o]
    json.dump(sc, open(os.path.join(SC, bag + ".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", bag)
