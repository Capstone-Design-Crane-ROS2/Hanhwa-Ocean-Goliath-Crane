"""v3 YOLO26s (2026-11-28): v2.1 data + the 11/19 real-sensor bags (D435i 1280x720, people in the Manhae plaza) and their
Isaac twins (sim-to-real), built by build_real19.py. Same 23 classes, model, schedule and augmentation as v2.

v3 = v3c (final), after two superseded runs:
  v3a (runs/yolo26s_v3a_superseded): pooled ultralytics fitness, patience 10; stopped at epoch 22 (best 12).
  v3b (runs/yolo26s_v3b_superseded): + 3-epoch mean, patience 15; stopped at epoch 29 (best 14).
  Both lost large_vehicle/bicycle on the 2nd-release site (holdout_2nd mAP50 0.787 / 0.908 vs v2.1 0.995). Per-source tune
  scoring showed the same collapse in real_b2/tune for v3a, hidden by the pooled fitness.
  v3c: fitness = mean of per-source mAP50-95 over the three real tune sources (3-epoch mean, patience 15), and the
  real/b2 repeats raised 8->11 / 4->6 so the new data does not dilute the existing real sources.

New in v3:
  train  += real19/train x3 (S01 S02 S03 S04 S05 S08 real frames, teacher labels) + isaac19/train x1 (Isaac twins of the
            same scenarios at other instants, exact render labels)
  tune   += real19/tune (S09, real only)
  holdout+= real19/holdout (S06 S07, real); isaac19/holdout_sim is scored separately by eval3.py, never trained on.

--- v2 notes ---
v2 YOLO26s (2026-11-25), 23 classes (CLASSES + large_vehicle). Same model, schedule and augmentation as train.py.

Train  = 1st-release real train (real_v2, S7 now wholly in the holdout) x8 + 2nd-release real train (real_b2) x4
         + Isaac synth2 (6000) + Isaac synth2_v (6000); synth2* are the v1 layouts re-rendered with the former
         distractor vehicles labelled.
Tune   = real frames only (real_v2/tune + real_b2/tune): early stopping never looks at Isaac images.
Holdout= real_v2/holdout + real_b2/holdout, evaluated once afterwards by eval2.py; never in a training list.
"""
import glob
import os
import random

import json
from copy import deepcopy

import numpy as np
import yaml
from ultralytics import YOLO

from common import CLASSES, ROOT

D = ROOT / "dataset"
# v2 had real 8 / b2 4 over 11,640 images. The 4,380 new images would cut both real sources' share of an epoch by 27 %
# (v3b lost large_vehicle/bicycle on the 2nd-release site), so their repeats are raised to keep the v2 share.
REAL_REPEAT, B2_REPEAT, R19_REPEAT, I19_REPEAT = 11, 6, 3, 1
NAME = os.environ.get("NAME", "yolo26s_v3")
SMOOTH = int(os.environ.get("SMOOTH", 3))  # early stopping / best.pt on the mean tune fitness of the last SMOOTH epochs


TUNE_SOURCES = ["real_v2/tune", "real_b2/tune", "real19/tune"]


def source_fitness(trainer):
    """Early stopping / best.pt fitness = mean over the three real tune sources of each source's mAP50-95 (eval3.evaluate,
    the same scorer as the holdout report), then the running mean over the last SMOOTH epochs.
    Why: the pooled ultralytics fitness hid a per-source collapse. v3a's best epoch had large_vehicle AP 0.0 on
    real_b2/tune while the pooled tune score said 0.995. A single epoch also jumps by +-0.05 on this small tune set
    (v3a stopped on such a spike at epoch 12). The pooled value is still printed and logged."""
    import eval3
    orig, hist = trainer.validate, []
    wrap = YOLO("yolo26s.pt")
    files = {s: imgs(s) for s in TUNE_SOURCES}

    def validate():
        best = trainer.best_fitness
        metrics, pooled = orig()
        if pooled is None:
            return metrics, pooled
        wrap.model = deepcopy(trainer.ema.ema).float().eval()
        wrap.predictor = None
        nm = {i: CLASSES.index(n) for i, n in wrap.names.items()}
        per = {s: eval3.evaluate(wrap, f, nm)["mAP50_95"] for s, f in files.items()}
        hist.append(float(np.mean(list(per.values()))))
        s = float(np.mean(hist[-SMOOTH:]))
        trainer.best_fitness = s if best is None or best < s else best
        print(f"[fitness] epoch pooled {pooled:.4f} per-source {json.dumps(per)} mean {hist[-1]:.4f} mean{SMOOTH} {s:.4f} best {trainer.best_fitness:.4f}", flush=True)
        return metrics, s
    trainer.validate = validate


EXCLUDE = set((D / "exclude_v2.txt").read_text(encoding="utf-8").splitlines())  # fused-object frames (make_exclude_v2.py)


def imgs(sub):
    return [p for p in sorted(glob.glob(str(D / sub / "images" / "*.jpg"))) if f"{sub}/{os.path.basename(p)[:-4]}" not in EXCLUDE]


def write_lists():
    random.seed(0)
    real, b2 = imgs("real_v2/train"), imgs("real_b2/train")
    synth = imgs("synth2/train") + imgs("synth2_v/train")
    r19, i19 = imgs("real19/train"), imgs("isaac19/train")
    tune = imgs("real_v2/tune") + imgs("real_b2/tune") + imgs("real19/tune")
    holdout = imgs("real_v2/holdout") + imgs("real_b2/holdout") + imgs("real19/holdout")
    assert len(synth) >= 10000, len(synth)
    assert len(r19) > 1000 and len(i19) > 1000 and len(imgs("real19/tune")) > 80 and len(imgs("real19/holdout")) > 150, (len(r19), len(i19))
    for f in r19 + i19 + imgs("real19/tune") + imgs("real19/holdout"):  # every image has its label file
        assert os.path.exists(f.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep)[:-4] + ".txt"), f
    sc = lambda L: {os.path.basename(p).split("_")[0] for p in L}
    assert not (sc(r19 + i19) & sc(imgs("real19/tune") + imgs("real19/holdout"))) and not (sc(imgs("real19/tune")) & sc(imgs("real19/holdout")))
    train = real * REAL_REPEAT + b2 * B2_REPEAT + synth + r19 * R19_REPEAT + i19 * I19_REPEAT
    leak = (set(train) & set(tune)) | (set(train) & set(holdout)) | (set(tune) & set(holdout))
    assert not leak, list(leak)[:5]
    random.shuffle(train)
    (D / "train_v3.txt").write_text("\n".join(train), encoding="utf-8")
    (D / "tune_v3.txt").write_text("\n".join(tune), encoding="utf-8")
    (D / "holdout_v3.txt").write_text("\n".join(holdout), encoding="utf-8")
    yaml.safe_dump(dict(path=str(D), train="train_v3.txt", val="tune_v3.txt", test="holdout_v3.txt", names=dict(enumerate(CLASSES))),
                   open(D / "data_v3.yaml", "w", encoding="utf-8"), allow_unicode=True)
    print(f"train {len(train)} (real {len(real)} x{REAL_REPEAT} + b2 {len(b2)} x{B2_REPEAT} + synth {len(synth)} + real19 {len(r19)} x{R19_REPEAT} + isaac19 {len(i19)}), "
          f"tune {len(tune)}, holdout {len(holdout)}, classes {len(CLASSES)}", flush=True)


if __name__ == "__main__":
    write_lists()
    m = YOLO("yolo26s.pt")
    m.add_callback("on_train_start", source_fitness)
    m.train(data=str(D / "data_v3.yaml"), project=str(ROOT / "runs"), name=NAME, exist_ok=True,
            imgsz=960, batch=12, epochs=int(os.environ.get("EPOCHS", 40)), patience=int(os.environ.get("PATIENCE", 15)), workers=8, device=0, cache=False, seed=0,
            optimizer="auto", cos_lr=True, close_mosaic=8, amp=True, plots=True,
            mosaic=1.0, mixup=0.1, copy_paste=0.1, hsv_h=0.02, hsv_s=0.7, hsv_v=0.5, degrees=2.0, translate=0.1, scale=0.6,
            shear=1.0, perspective=0.0002, fliplr=0.5, erasing=0.2)
