"""v2 YOLO26s (2026-11-25), 23 classes (CLASSES + large_vehicle). Same model, schedule and augmentation as train.py.

Train  = 1st-release real train (real_v2, S7 now wholly in the holdout) x8 + 2nd-release real train (real_b2) x4
         + Isaac synth2 (6000) + Isaac synth2_v (6000); synth2* are the v1 layouts re-rendered with the former
         distractor vehicles labelled.
Tune   = real frames only (real_v2/tune + real_b2/tune): early stopping never looks at Isaac images.
Holdout= real_v2/holdout + real_b2/holdout, evaluated once afterwards by eval2.py; never in a training list.
"""
import glob
import os
import random

import yaml
from ultralytics import YOLO

from common import CLASSES, ROOT

D = ROOT / "dataset"
REAL_REPEAT, B2_REPEAT = 8, 4
NAME = os.environ.get("NAME", "yolo26s_v2")


EXCLUDE = set((D / "exclude_v2.txt").read_text(encoding="utf-8").splitlines())  # fused-object frames (make_exclude_v2.py)


def imgs(sub):
    return [p for p in sorted(glob.glob(str(D / sub / "images" / "*.jpg"))) if f"{sub}/{os.path.basename(p)[:-4]}" not in EXCLUDE]


def write_lists():
    random.seed(0)
    real, b2 = imgs("real_v2/train"), imgs("real_b2/train")
    synth = imgs("synth2/train") + imgs("synth2_v/train")
    tune = imgs("real_v2/tune") + imgs("real_b2/tune")
    holdout = imgs("real_v2/holdout") + imgs("real_b2/holdout")
    assert len(synth) >= 10000, len(synth)
    train = real * REAL_REPEAT + b2 * B2_REPEAT + synth
    leak = (set(train) & set(tune)) | (set(train) & set(holdout)) | (set(tune) & set(holdout))
    assert not leak, list(leak)[:5]
    random.shuffle(train)
    (D / "train_v2.txt").write_text("\n".join(train), encoding="utf-8")
    (D / "tune_v2.txt").write_text("\n".join(tune), encoding="utf-8")
    (D / "holdout_v2.txt").write_text("\n".join(holdout), encoding="utf-8")
    yaml.safe_dump(dict(path=str(D), train="train_v2.txt", val="tune_v2.txt", test="holdout_v2.txt", names=dict(enumerate(CLASSES))),
                   open(D / "data_v2.yaml", "w", encoding="utf-8"), allow_unicode=True)
    print(f"train {len(train)} (real {len(real)} x{REAL_REPEAT} + b2 {len(b2)} x{B2_REPEAT} + synth {len(synth)}), "
          f"tune {len(tune)}, holdout {len(holdout)}, classes {len(CLASSES)}", flush=True)


if __name__ == "__main__":
    write_lists()
    m = YOLO("yolo26s.pt")
    m.train(data=str(D / "data_v2.yaml"), project=str(ROOT / "runs"), name=NAME, exist_ok=True,
            imgsz=960, batch=12, epochs=int(os.environ.get("EPOCHS", 40)), patience=10, workers=8, device=0, cache=False, seed=0,
            optimizer="auto", cos_lr=True, close_mosaic=8, amp=True, plots=True,
            mosaic=1.0, mixup=0.1, copy_paste=0.1, hsv_h=0.02, hsv_s=0.7, hsv_v=0.5, degrees=2.0, translate=0.1, scale=0.6,
            shear=1.0, perspective=0.0002, fliplr=0.5, erasing=0.2)
