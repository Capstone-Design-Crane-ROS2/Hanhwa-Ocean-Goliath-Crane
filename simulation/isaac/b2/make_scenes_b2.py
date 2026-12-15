"""scenes/<bag>.json for the 2nd release (2026-11-22). Rig measured from the S01 bag; start stamps and the
S10 crane drive measured from each bag."""
import glob, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import scene_lib as sl
# paths: folders of this repository unless set in the environment (see README)
_BAGS_2ND = os.environ.get("CAPSTONE_BAGS_2ND", os.path.join(os.path.expanduser("~"), "Downloads", "rosbag_20261122", "캡스톤디자인2_ROSbag_2차_20261122"))
SRC = _BAGS_2ND
rig = json.load(open(os.path.join(ROOT, "b2", "rig_b2.json")))
rig["lidar"]["rotation_hz"] = 10.0
rig["lidar"]["sectors_per_rev"] = 3          # the Isaac profile renders three 120 deg sectors per revolution
rig["lidar"]["message"] = "full revolution per message, columns from azimuth 0 clockwise"
rig["source_bag"] = "capstone_b2_01_worker_steps_s00_yaw180_run01/bag_0.db3"
LABEL = {"01": "S1 거리 스윕 · 사람 6명", "02": "S2 거리 스윕 · 차량 3대", "03": "S3 사람·차량 혼합",
         "04": "S4 사람 다가옴·멀어짐", "06": "S5 승용차 6종", "07": "S6 대형 차량 4종", "08": "S7 사람 방향 앞·옆·뒤",
         "09": "S8 사람 횡단", "10": "S9 지게차 다가옴", "12": "S10 크레인 이동 · 대각선 튀어나옴"}
for g in sorted(glob.glob(SRC + r"\*\*\gt.json")):
    gt = json.load(open(g, encoding="utf-8"))
    sc = sl.scene_from_gt(gt, rig)
    fr = json.load(open(os.path.join(ROOT, "b2", "frames", gt["bag_name"] + ".json")))
    stamp0 = fr["stamps"][0]
    sc["rig"]["protocol"]["sim_t0_ns"] = int(round((stamp0 - 1.0 / 30) * 1e9))
    sc["label_ko"] = LABEL[gt["case_name"].split("_")[2]]
    sc["source_release"] = "2026-11-22 (2차)"
    if "moving_crane" in gt["eval_frame"]:
        sc["crane_motion"] = dict(axis="x", speed_mps=0.45, t_start_s=18604.5, gt_lag_s=0.0,
                                  meaning="crane drives +x at speed_mps from t_start_s; sensors and crane parts ride with it")
    out = os.path.join(ROOT, "scenes", gt["bag_name"] + ".json")
    json.dump(sc, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(gt["bag_name"], sc["label_ko"], len(sc["objects"]), "objects, t0", stamp0, "crane" if "crane_motion" in sc else "")
