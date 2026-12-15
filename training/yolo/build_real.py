"""Original bags -> YOLO images + labels from their GT. Split by bag (single holdout), near-identical frames subsampled."""
import json
from pathlib import Path

import cv2
import numpy as np

from common import split_v2, CID, HOLDOUT, REAL_IGNORE, ROOT, S7, S7_HOLDOUT_FROM, S7_TUNE_FROM, TUNE, Bag, bag_dirs, box2d, rig_cam, yolo_line

import os
V2 = os.environ.get("V2") == "1"  # 2026-11-25: S7 goes to the holdout whole (its frames 0.6 s apart must not straddle splits)
OUT = ROOT / "dataset" / ("real_v2" if V2 else "real")
STATIC_FRAMES = 4  # static scene: frames differ only by render noise
S7_EVERY = 6


def ignore_regions(rgb, regions, labelled):
    """Parked objects the GT does not list are neither positives nor background: grey them out (ignore region)."""
    img = rgb.copy()
    for _, (x0, y0, x1, y1) in regions:
        if any(min(x1, b[2]) > max(x0, b[0]) and min(y1, b[3]) > max(y0, b[1]) for b in labelled):
            continue
        a, b, c, d = int(x0), int(y0), int(x1) + 1, int(y1) + 1
        ring = img[max(b - 6, 0):d + 6, max(a - 6, 0):c + 6].reshape(-1, 3)
        img[b:d, a:c] = np.median(ring, axis=0)
    return img


def main():
    cam = rig_cam()
    regions = [(None, r) for r in REAL_IGNORE]
    stats = {"train": 0, "tune": 0, "holdout": 0}
    per_class = {}
    for bag, d in sorted(bag_dirs().items()):
        b = Bag(d)
        info = b.scene_info()
        boxes = {g["object_id"]: g["box_corners_world"] for g in info["ground_truth"]}
        gts = [g for g in b.gt() if g["measurement_state"] == "MEASURING"]
        if bag == S7:
            keep = gts[::S7_EVERY]
        else:
            idx = np.linspace(0, len(gts) - 1, STATIC_FRAMES).astype(int)
            keep = [gts[i] for i in idx]
        want = {g["camera_stamp_ns"]: (k, g) for k, g in enumerate(keep)}
        n_cut, n_tune = (0, 0) if V2 else (int(len(keep) * S7_HOLDOUT_FROM), int(len(keep) * S7_TUNE_FROM))
        for t, rgb in b.images():
            if t not in want:
                continue
            k, g = want[t]
            split = split_v2(bag) if V2 else "holdout" if bag in HOLDOUT or (bag == S7 and k >= n_cut) else "tune" if bag in TUNE or (bag == S7 and k >= n_tune) else "train"
            lines, labelled = [], []
            for o in g["objects"]:
                if o["object_class"] not in CID:
                    continue
                bx = box2d(o.get("box_corners_world") or boxes[o["object_id"]], cam)
                if bx:
                    labelled.append(bx)
                    lines.append(yolo_line(CID[o["object_class"]], bx))
                    per_class.setdefault(o["object_class"], {"train": 0, "tune": 0, "holdout": 0})[split] += 1
            (OUT / split / "images").mkdir(parents=True, exist_ok=True)
            (OUT / split / "labels").mkdir(parents=True, exist_ok=True)
            name = f"{bag}_{t}"
            cv2.imwrite(str(OUT / split / "images" / f"{name}.jpg"), ignore_regions(rgb, regions, labelled)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
            (OUT / split / "labels" / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")
            stats[split] += 1
        print(bag, len(keep), flush=True)
    print("images", stats)
    json.dump(dict(images=stats, boxes=per_class), open(ROOT / "dataset" / ("real_v2_stats.json" if V2 else "real_stats.json"), "w"), indent=1)
    for c, v in sorted(per_class.items()):
        print(f"{c:24s}", v)


if __name__ == "__main__":
    main()
