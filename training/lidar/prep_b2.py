"""2nd sensor release bags -> preprocessed LiDAR frames (team pipeline, v2 classes). Same frames and same whole-bag split
as the YOLO data (capstone_yolo/b2_data.py, build_b2.py). Bags are only read.

Each chosen camera frame takes the newest LiDAR revolution at or before it (as b2/perception.py). The ground tracker
sees every revolution of the MEASURING stretch in order, as on the robot; only the chosen ones are stored.
GT boxes are placed at the revolution's time (moving objects, moving crane). Unlabelled yard objects are ignore boxes:
a 3D box around the LiDAR anchor of every empty-plate camera detection (the regions the YOLO data greys out) and a
3 m box around each model-B detection on the empty-site LiDAR.

  set PYTHONPATH=<repo>\\training\\lidar\\pylibs
  set CUDA_VISIBLE_DEVICES=
  capstone_yolo\\venv\\Scripts\\python.exe prep_b2.py
"""
import json
import shutil
import sys

import numpy as np
import os  # noqa: E402
# paths: folders of this repository unless set in the environment (see README)
_YOLO_DIR = os.environ.get("CAPSTONE_YOLO", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "training", "yolo")))

sys.path.insert(0, _YOLO_DIR)
import b2_data as B  # noqa: E402
import lcommon as L  # noqa: E402
import perception as pc  # noqa: E402

cc, sl = pc.cc, pc.sl
OUT = L.ROOT / "data" / "prep" / "b2"


def box(cx, cy, hl, hw, z0, z1):
    return np.array([[cx - hl, cy - hw, z0], [cx + hl, cy - hw, z0], [cx + hl, cy + hw, z0], [cx - hl, cy + hw, z0],
                     [cx - hl, cy - hw, z1], [cx + hl, cy - hw, z1], [cx + hl, cy + hw, z1], [cx - hl, cy + hw, z1]], np.float64)


def ignore_boxes(BG):
    out = []
    for A_ in BG["anchors"]:
        if A_ is None or len(A_) == 0:
            continue
        lo, hi = A_.min(0), A_.max(0)
        c = (lo + hi) / 2
        out.append(box(c[0], c[1], (hi[0] - lo[0]) / 2 + 0.5, (hi[1] - lo[1]) / 2 + 0.5, 0.0, hi[2] + 0.5))
    for x, y in BG["lidar"]:
        out.append(box(x, y, 1.5, 1.5, 0.0, 4.0))
    return out


def main():
    from ultralytics import YOLO
    from lidar_models import Detector
    yolo = YOLO(pc.YOLO_W)
    det = Detector(pc.DET_W, device="cpu")
    BG = pc.background(yolo, det, L)
    if OUT.exists():
        shutil.rmtree(OUT)
    counts = {}
    for key, scen in B.KEYS.items():
        split = B.SPLIT[scen]
        S = pc.Scene(key, "orig")
        frames, _ = B.measuring_frames(S)
        want = {}
        lks = sorted(S.lid)
        for k, g in frames:
            lk = max([x for x in lks if x <= round(k / 30.0 * 10) + 0.5] or [lks[0]])
            want.setdefault(lk, g)
        first = min(want)
        last = max(want)
        rem = L.GroundRemover()
        done = 0
        for lk in lks:
            if lk < first - 20 or lk > last:
                continue
            ltf = cc.tf_at(S.A, lk / 10)["OS1_A"]
            P, ts, R, T = pc.lidar_world(S.A, S.lid[lk], ltf)
            if lk not in want:
                L.team_preprocess(P.astype(np.float64), rem, tuple(ltf["q_xyzw"]), tuple(ltf["t"]))
                continue
            g = want[lk]
            gt = [(L.CID[B.CLASS_MAP[o["object_class"]]], S.corners_at(o["object_id"], ts)) for o in g["objects"]]
            ign = ignore_boxes(BG)  # yard objects stand still in the world frame, also while the crane moves
            rec = L.frame_record(P.astype(np.float64), tuple(ltf["q_xyzw"]), tuple(ltf["t"]), rem, gt, ign)
            (OUT / split).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(OUT / split / f"b2_{scen}_{g['camera_stamp_ns']}.npz", **rec, scenario=f"b2_{scen}")
            done += 1
        counts.setdefault(split, {})[scen] = done
        print(scen, split, done, "/", len(want), flush=True)
    print("B2_PREP_DONE", json.dumps(counts), flush=True)


if __name__ == "__main__":
    main()
