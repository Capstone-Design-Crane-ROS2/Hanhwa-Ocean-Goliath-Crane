"""Sim-to-real gap measurement (2026-11-29), camera side. Three small models on the 11/19 site, same everything except the
training images:
  R  : real19/train   (1,096 real frames of S01-S05, S08, teacher labels)
  S  : isaac19/train  (1,092 Isaac-twin frames of the same scenarios, other instants, exact render labels)
  SR : both
From yolo26s.pt (COCO), imgsz 960, batch 12, the v3 augmentation, epochs <= 60, early stopping on real19/tune only
(S09 real frames, patience 15, best checkpoint kept). Scored by simreal_eval.py on the S06/S07 real holdout and its
Isaac twins (never trained on).

  set PYTHONPATH=<repo>\\training\\lidar\\pylibs
  venv\\Scripts\\python.exe simreal_train.py R S SR
"""
import glob
import os
import sys

import yaml
from ultralytics import YOLO

from common import CLASSES, ROOT

D = ROOT / "dataset"
SETS = {"R": ["real19/train"], "S": ["isaac19/train"], "SR": ["real19/train", "isaac19/train"]}


def imgs(sub):
    return sorted(glob.glob(str(D / sub / "images" / "*.jpg")))


def run(tag):
    train = [f for s in SETS[tag] for f in imgs(s)]
    tune = imgs("real19/tune")
    hold = imgs("real19/holdout") + imgs("isaac19/holdout_sim")
    sc = lambda L: {os.path.basename(p).split("_")[0] for p in L}
    assert sc(train) <= {"S01", "S02", "S03", "S04", "S05", "S08"} and sc(tune) == {"S09"} and sc(hold) == {"S06", "S07"}
    (D / f"simreal_{tag}_train.txt").write_text("\n".join(train), encoding="utf-8")
    (D / "simreal_tune.txt").write_text("\n".join(tune), encoding="utf-8")
    yaml.safe_dump(dict(path=str(D), train=f"simreal_{tag}_train.txt", val="simreal_tune.txt", names=dict(enumerate(CLASSES))),
                   open(D / f"simreal_{tag}.yaml", "w", encoding="utf-8"), allow_unicode=True)
    print(f"[{tag}] train {len(train)} tune {len(tune)}", flush=True)
    YOLO("yolo26s.pt").train(data=str(D / f"simreal_{tag}.yaml"), project=str(ROOT / "runs"), name=f"simreal_{tag}", exist_ok=True,
                             imgsz=960, batch=12, epochs=60, patience=15, workers=8, device=0, cache=False, seed=0,
                             optimizer="auto", cos_lr=True, close_mosaic=8, amp=True, plots=False,
                             mosaic=1.0, mixup=0.1, copy_paste=0.1, hsv_h=0.02, hsv_s=0.7, hsv_v=0.5, degrees=2.0, translate=0.1,
                             scale=0.6, shear=1.0, perspective=0.0002, fliplr=0.5, erasing=0.2)


if __name__ == "__main__":
    for t in sys.argv[1:]:
        run(t)
