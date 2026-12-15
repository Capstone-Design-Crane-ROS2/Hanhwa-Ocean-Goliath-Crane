"""2nd sensor release bags -> YOLO images + labels (v2 classes), split by whole bag (b2_data.SPLIT). Bags are only read.

Labels: projected GT boxes, same rule as the 1st-release data and b2/perception.py (box >= 5 px, >= 35 % inside the image).
Unlabelled yard objects (props and machines parked on the far apron, not in the GT) are greyed out as ignore regions, as
build_real.py does for the 1st release: their boxes are the 22-class model's detections on the empty-site plate
(b2/perception.background), re-projected for the moving camera of S10. A region touching a labelled box is left alone.

  set PYTHONPATH=<repo>\\training\\lidar\\pylibs
  set CUDA_VISIBLE_DEVICES=
  venv\\Scripts\\python.exe build_b2.py
"""
import json
import os
import shutil

import cv2
import numpy as np

import b2_data as B
import perception as pc  # noqa: E402  (capstone_isaac/b2, on sys.path via b2_data)
from build_real import ignore_regions
from common import CID, ROOT, yolo_line

cc, sl = pc.cc, pc.sl
OUT = ROOT / "dataset" / "real_b2"


def bg_boxes(S, tf, t_cam, BG):
    """perception.py's background boxes for this frame (static plate boxes, or re-projected when the crane moves)."""
    if not S.sc.get("crane_motion") or sl.crane_travel(S.sc, t_cam) < 0.2:
        return list(BG["cam"])
    out = []
    ct = tf["camera_A"]
    rest = dict(q_xyzw=ct["q_xyzw"], t=[ct["t"][0] - sl.crane_travel(S.sc, t_cam)] + list(ct["t"][1:]))
    for b0, A_ in zip(BG["cam"], BG["anchors"]):
        if A_ is None:
            continue
        u1, v1, z1 = cc.project(A_, ct, S.K)
        u0, v0, z0 = cc.project(A_, rest, S.K)
        if (z1 <= 0.5).any():
            continue
        k_ = float(np.median(z0 / z1))
        du, dv = float(np.median(u1 - u0)), float(np.median(v1 - v0))
        cx_, cy_ = (b0[0] + b0[2]) / 2 + du, (b0[1] + b0[3]) / 2 + dv
        hw, hh = k_ * (b0[2] - b0[0]) / 2, k_ * (b0[3] - b0[1]) / 2
        out.append([cx_ - hw, cy_ - hh, cx_ + hw, cy_ + hh])
    return out


def gt_boxes(S, g, tf, t_cam):
    out = []
    for o in g["objects"]:
        c = S.corners_at(o["object_id"], t_cam)
        uu, vv, zz = cc.project(c, tf["camera_A"], S.K)
        if (zz <= 0.3).any():
            continue
        b = [max(uu.min(), 0), max(vv.min(), 0), min(uu.max(), 1920), min(vv.max(), 1080)]
        full = (uu.max() - uu.min()) * (vv.max() - vv.min())
        if b[2] - b[0] < 5 or b[3] - b[1] < 5 or (b[2] - b[0]) * (b[3] - b[1]) < 0.35 * full:
            continue
        out.append((B.CLASS_MAP[o["object_class"]], b))
    return out


def main():
    from ultralytics import YOLO
    import lcommon as L
    from lidar_models import Detector
    yolo = YOLO(pc.YOLO_W)  # the released 22-class model: only used to find the unlabelled yard objects on the empty plate
    det = Detector(pc.DET_W, device="cpu")
    BG = pc.background(yolo, det, L)
    if OUT.exists():
        shutil.rmtree(OUT)
    stats, boxes = {}, {}
    for key, scen in B.KEYS.items():
        split = B.SPLIT[scen]
        S = pc.Scene(key, "orig")
        frames, moving = B.measuring_frames(S)
        (OUT / split / "images").mkdir(parents=True, exist_ok=True)
        (OUT / split / "labels").mkdir(parents=True, exist_ok=True)
        for k, g in frames:
            t_cam = k / 30.0
            tf = cc.tf_at(S.A, t_cam)
            img = cc.image(S.A, S.cam[k])
            gts = gt_boxes(S, g, tf, t_cam)
            regions = [(None, b) for b in bg_boxes(S, tf, t_cam, BG)]
            labelled = [b for _, b in gts]
            name = f"b2_{scen}_{g['camera_stamp_ns']}"
            cv2.imwrite(str(OUT / split / "images" / f"{name}.jpg"), ignore_regions(img, regions, labelled)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
            (OUT / split / "labels" / f"{name}.txt").write_text("\n".join(yolo_line(CID[c], b) for c, b in gts), encoding="utf-8")
            stats.setdefault(split, {}).setdefault(scen, 0)
            stats[split][scen] += 1
            for c, _ in gts:
                boxes.setdefault(c, {"train": 0, "tune": 0, "holdout": 0})[split] += 1
        print(scen, S.bag, split, len(frames), "moving" if moving else "static", flush=True)
    json.dump(dict(images=stats, boxes=boxes, split=B.SPLIT, class_map=B.CLASS_MAP, ignore_boxes=len(BG["cam"])),
              open(ROOT / "dataset" / "real_b2_stats.json", "w"), indent=1)
    print(json.dumps(stats), "\n", json.dumps(boxes), flush=True)


if __name__ == "__main__":
    main()
