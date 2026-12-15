"""Evidence that the 2nd sensor release frames are trained WITH augmentation (2026-11-26).

YOLO: builds the training dataset exactly as ultralytics does for runs/yolo26s_v2 (same hyperparameters from its
args.yaml, train list dataset/train_v2.txt) and draws augmented samples whose source image is a real_b2 train frame
(mosaic, mixup, copy-paste, HSV, scale/translate/rotate/shear/perspective, flip, erasing are applied on the fly).
LiDAR: runs det_lib.augment (random yaw rotation, flip, 0.95-1.05 scale, point dropout) on a b2 train frame, as
train_det.Frames does for every training sample, and draws bird's-eye views before / after.
Also counts how often each source appears in one epoch (b2 frames repeated x4).
Writes results/aug_b2_yolo.jpg, results/aug_b2_lidar.png, results/aug_b2.json.
"""
import json
import sys
from collections import Counter

import cv2
import numpy as np
import yaml

from common import CLASSES, ROOT
import os  # noqa: E402
# paths: folders of this repository unless set in the environment (see README)
_LIDAR_DIR = os.environ.get("CAPSTONE_LIDAR", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "training", "lidar")))

RUN = ROOT / "runs" / "yolo26s_v2"
OUT = ROOT / "results"


def yolo_samples():
    from ultralytics.cfg import get_cfg
    from ultralytics.data import build_yolo_dataset
    from ultralytics.data.utils import check_det_dataset
    args = yaml.safe_load(open(RUN / "args.yaml"))
    cfg = get_cfg(overrides={k: v for k, v in args.items() if k not in ("model", "data", "project", "name", "save_dir")})
    data = check_det_dataset(str(ROOT / "dataset" / "data_v2.yaml"))
    ds = build_yolo_dataset(cfg, str(ROOT / "dataset" / "train_v2.txt"), batch=1, data=data, mode="train")
    files = ds.im_files
    src = Counter("real_b2" if "real_b2" in f else "real_v2" if "real_v2" in f else "synth2_v" if "synth2_v" in f else "synth2" for f in files)
    b2_idx = [i for i, f in enumerate(files) if "real_b2" in f]
    rng = np.random.default_rng(0)
    tiles = []
    for i in rng.choice(b2_idx, 8, replace=False):
        s = ds[int(i)]
        img = s["img"].numpy().transpose(1, 2, 0)[..., ::-1].copy()  # CHW RGB -> HWC BGR
        h, w = img.shape[:2]
        for c, b in zip(s["cls"].numpy().ravel(), s["bboxes"].numpy()):
            x, y, bw, bh = b
            cv2.rectangle(img, (int((x - bw / 2) * w), int((y - bh / 2) * h)), (int((x + bw / 2) * w), int((y + bh / 2) * h)), (0, 255, 0), 2)
            cv2.putText(img, CLASSES[int(c)], (int((x - bw / 2) * w), max(int((y - bh / 2) * h) - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(img, "src: " + files[int(i)].split("\\")[-1][:40], (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        tiles.append(cv2.resize(img, (480, 480)))
    grid = np.concatenate([np.concatenate(tiles[:4], 1), np.concatenate(tiles[4:8], 1)], 0)
    cv2.imwrite(str(OUT / "aug_b2_yolo.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
    aug = {k: cfg.get(k) for k in ("mosaic", "mixup", "copy_paste", "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear",
                                    "perspective", "fliplr", "erasing", "close_mosaic", "imgsz")}
    return dict(train_list_by_source=dict(src), real_b2_entries=len(b2_idx), real_b2_unique=len(set(files[i] for i in b2_idx)), hyp=aug)


def lidar_sample():
    sys.path[:0] = [_LIDAR_DIR]
    import det_lib as D
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f = sorted((__import__("pathlib").Path(os.path.join(_LIDAR_DIR, "data", "prep", "b2", "train"))).glob("b2_S09_*.npz"))[20]
    pts, boxes, cls, ign = D.load_frame(f)
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    rng = np.random.default_rng(1)
    for k, a in enumerate(ax):
        p, b = (pts, boxes) if k == 0 else D.augment(pts, boxes, ign, rng)[:2]
        a.scatter(p[:, 0], p[:, 1], s=0.2, c="k")
        for bb in b:
            cx, cy, l, w, yaw = bb[0], bb[1], bb[3], bb[4], bb[6]
            c, s = np.cos(yaw), np.sin(yaw)
            P = np.array([[cx + c * x - s * y, cy + s * x + c * y] for x, y in ((l / 2, w / 2), (l / 2, -w / 2), (-l / 2, -w / 2), (-l / 2, w / 2), (l / 2, w / 2))])
            a.plot(P[:, 0], P[:, 1], "r-")
        a.set_title(("original " if k == 0 else f"augmented #{k} ") + f.stem[:22])
        a.set_aspect("equal")
        a.set_xlim(-40, 40)
        a.set_ylim(-40, 40)
    fig.tight_layout()
    fig.savefig(OUT / "aug_b2_lidar.png", dpi=90)
    return dict(frame=f.name, augment="det_lib.augment: yaw U(-pi,pi), flip p=0.5, scale U(0.95,1.05), point dropout U(0,0.1); b2 frames x4 per epoch")


if __name__ == "__main__":
    rep = dict(yolo=yolo_samples(), lidar=lidar_sample())
    json.dump(rep, open(OUT / "aug_b2.json", "w"), indent=1, default=str)
    print(json.dumps(rep, default=str))
