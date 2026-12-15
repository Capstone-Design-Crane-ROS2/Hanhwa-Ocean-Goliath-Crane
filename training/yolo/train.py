"""YOLO26s, single holdout. Train = original train bags (oversampled) + Isaac GT. Early stopping looks at the tune set only;
the holdout is evaluated once at the end by eval_holdout.py."""
import glob
import os
import random
from pathlib import Path

import yaml
from ultralytics import YOLO

from common import CLASSES, ROOT

D = ROOT / "dataset"
MODE = os.environ.get("MODE", "real_synth")  # real_synth or real_only; both are judged on the same original holdout
REAL_REPEAT = 8  # few real images, so each counts several times per epoch (mosaic/colour jitter make the copies differ)


def write_lists():
    random.seed(0)
    real = sorted(glob.glob(str(D / "real" / "train" / "images" / "*.jpg")))
    synth = sorted(glob.glob(str(D / "synth" / "train" / "images" / "*.jpg")))
    # early stopping looks at original frames only: Isaac images differ from the originals, so they must not decide it
    tune = sorted(glob.glob(str(D / "real" / "tune" / "images" / "*.jpg")))
    if MODE == "real_only":
        synth = []
    elif MODE == "real_synth_v":
        synth += sorted(glob.glob(str(D / "synth_v" / "train" / "images" / "*.jpg")))
    train = real * REAL_REPEAT + synth
    random.shuffle(train)
    (D / "train.txt").write_text("\n".join(train), encoding="utf-8")
    (D / "tune.txt").write_text("\n".join(tune), encoding="utf-8")
    holdout = sorted(glob.glob(str(D / "real" / "holdout" / "images" / "*.jpg")))
    (D / "holdout.txt").write_text("\n".join(holdout), encoding="utf-8")
    yaml.safe_dump(dict(path=str(D), train="train.txt", val="tune.txt", test="holdout.txt", names=dict(enumerate(CLASSES))),
                   open(D / "data.yaml", "w", encoding="utf-8"), allow_unicode=True)
    print(f"train {len(train)} (real {len(real)} x{REAL_REPEAT} + synth {len(synth)}), tune {len(tune)}, holdout {len(holdout)}", flush=True)


if __name__ == "__main__":
    write_lists()
    m = YOLO("yolo26s.pt")
    m.train(data=str(D / "data.yaml"), project=str(ROOT / "runs"), name=f"yolo26s_{MODE}", exist_ok=True,
            imgsz=960, batch=12, epochs=int(os.environ.get("EPOCHS", 40)), patience=10, workers=8, device=0, cache=False, seed=0,
            optimizer="auto", cos_lr=True, close_mosaic=8, amp=True, plots=True,
            mosaic=1.0, mixup=0.1, copy_paste=0.1, hsv_h=0.02, hsv_s=0.7, hsv_v=0.5, degrees=2.0, translate=0.1, scale=0.6,
            shear=1.0, perspective=0.0002, fliplr=0.5, erasing=0.2)
