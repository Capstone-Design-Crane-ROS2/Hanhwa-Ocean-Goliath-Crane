r"""v3 (2026-11-28): one evaluation of the released v2.1 model and the v3 model on the same sets: the v2 holdouts, the
Isaac vtest, the 11/19 real holdout (S06 S07, teacher labels, person only) and the Isaac twins of S06/S07 (exact labels;
sim set, never trained on). Image size is read per image (the 11/19 camera is 1280x720).
  venv\Scripts\python.exe eval3.py [--v3 runs\yolo26s_v3\weights\best.pt]

--- eval2 notes ---
One evaluation of the released 22-class model (v1) and the v2 model on the SAME v2 holdout and Isaac vtest.

Sets: real_v2/holdout (1st release, S7 whole), real_b2/holdout (2nd release S06 S10; split in b2_data.SPLIT), synth2_v/vtest (Isaac only).
Metrics per set: mAP50, mAP50-95 over the classes present (COCO-style 101-point AP, ultralytics ap_per_class), recall
and precision at conf 0.25 / IoU 0.5, and per class AP50. For large_vehicle also the class-agnostic recall (any box of any
class at IoU >= 0.5), so the 22-class model gets credit if it boxes a bus as a truck. Images in a set are never in a
training or tune list (checked against train_v2.txt / tune_v2.txt before scoring).

  venv\\Scripts\\python.exe eval2.py [--v2 runs\\yolo26s_v2\\weights\\best.pt]
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class, box_iou

from common import CLASSES, ROOT

D = ROOT / "dataset"
V1 = ROOT / "release_model" / "yolo26s_capstone_varied_20261104.pt"
SETS = {"holdout_1st": "real_v2/holdout", "holdout_2nd": "real_b2/holdout", "vtest_isaac": "synth2_v/vtest",
        "holdout_1119_real": "real19/holdout", "holdout_1119_isaac_twin": "isaac19/holdout_sim"}
IOUV = np.linspace(0.5, 0.95, 10)


def load_labels(img):
    f = img.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep).rsplit(".", 1)[0] + ".txt"
    rows = [list(map(float, l.split())) for l in open(f).read().split("\n") if l.strip()] if os.path.exists(f) else []
    a = np.array(rows, np.float64).reshape(-1, 5)
    hh, ww = cv2.imread(img).shape[:2]
    xyxy = np.column_stack([(a[:, 1] - a[:, 3] / 2) * ww, (a[:, 2] - a[:, 4] / 2) * hh, (a[:, 1] + a[:, 3] / 2) * ww, (a[:, 2] + a[:, 4] / 2) * hh])
    return a[:, 0].astype(int), xyxy


def evaluate(model, files, names_map):
    stats, lv_any, lv_n = [], 0, 0
    agn = dict(tp=0, n=0, fp=0)
    per_scen = {}
    for f in files:
        gcls, gbox = load_labels(f)
        p = model.predict(f, imgsz=960, conf=0.001, iou=0.7, device=0 if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu", verbose=False)[0]
        pb = p.boxes.xyxy.cpu().numpy().astype(np.float64)
        pc = np.array([names_map[int(c)] for c in p.boxes.cls.cpu().numpy()], int)
        ps = p.boxes.conf.cpu().numpy().astype(np.float64)
        tp = np.zeros((len(pb), len(IOUV)), bool)
        if len(pb) and len(gbox):
            iou = box_iou(torch.tensor(gbox), torch.tensor(pb)).numpy()  # (n_gt, n_pred)
            correct = gcls[:, None] == pc[None, :]
            for k, t in enumerate(IOUV):
                x = np.argwhere((iou >= t) & correct)
                if len(x):
                    m = np.column_stack([x, iou[x[:, 0], x[:, 1]]])
                    m = m[m[:, 2].argsort()[::-1]]
                    m = m[np.unique(m[:, 1], return_index=True)[1]]
                    m = m[m[:, 2].argsort()[::-1]]
                    m = m[np.unique(m[:, 0], return_index=True)[1]]
                    tp[m[:, 1].astype(int), k] = True
            # class-agnostic recall of large_vehicle GT at conf 0.25
            strong = ps >= 0.25
            for j in np.flatnonzero(gcls == CLASSES.index("large_vehicle")):
                lv_n += 1
                lv_any += bool((iou[j, strong] >= 0.5).any()) if strong.any() else False
        else:
            lv_n += int((gcls == CLASSES.index("large_vehicle")).sum())
        stats.append((tp, ps, pc, gcls))
        # recall / precision at conf 0.25, IoU 0.5, right class
        s = ps >= 0.25
        scen = os.path.basename(f).split("_")[1] if os.path.basename(f).startswith("b2_") else os.path.basename(f).rsplit("_", 1)[0]
        r = per_scen.setdefault(scen, dict(tp=0, n=0, fp=0))
        tp50 = tp[s, 0]
        r["tp"] += int(tp50.sum()); r["fp"] += int((~tp50).sum()); r["n"] += len(gcls)
        agn["tp"] += int(tp50.sum()); agn["fp"] += int((~tp50).sum()); agn["n"] += len(gcls)
    tp, conf, pcls, tcls = (np.concatenate([x[i] for x in stats]) for i in range(4))
    res = dict(images=len(files), objects=int(len(tcls)))
    if len(tcls):
        out = ap_per_class(tp, conf, pcls, tcls, names={i: c for i, c in enumerate(CLASSES)})
        ap, ucls = out[5], out[6]
        res.update(mAP50=round(float(ap[:, 0].mean()), 4), mAP50_95=round(float(ap.mean()), 4),
                   per_class_ap50={CLASSES[int(c)]: round(float(ap[i, 0]), 3) for i, c in enumerate(ucls)},
                   per_class_gt={CLASSES[int(c)]: int((tcls == c).sum()) for c in np.unique(tcls)})
    res.update(recall_at_025=round(agn["tp"] / max(agn["n"], 1), 4), precision_at_025=round(agn["tp"] / max(agn["tp"] + agn["fp"], 1), 4),
               large_vehicle_gt=lv_n, large_vehicle_any_class_recall=round(lv_any / lv_n, 3) if lv_n else None,
               per_scenario={k: dict(recall=round(v["tp"] / max(v["n"], 1), 3), precision=round(v["tp"] / max(v["tp"] + v["fp"], 1), 3), objects=v["n"])
                             for k, v in per_scen.items()})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2", default=str(ROOT / "runs" / "yolo26s_v2" / "weights" / "best.pt"))
    ap.add_argument("--v3", default=str(ROOT / "runs" / "yolo26s_v3" / "weights" / "best.pt"))
    a = ap.parse_args()
    seen = set()
    for lst in ("train_v3.txt", "tune_v3.txt"):
        seen |= set((D / lst).read_text(encoding="utf-8").split("\n"))
    out = {}
    for tag, w in (("v2.1", a.v2), ("v3", a.v3)):
        m = YOLO(str(w))
        names_map = {i: CLASSES.index(n) for i, n in m.names.items()}
        out[tag] = {}
        for sname, sub in SETS.items():
            ex = set((D / "exclude_v2.txt").read_text(encoding="utf-8").splitlines())
            files = [p for p in sorted(glob.glob(str(D / sub / "images" / "*.jpg"))) if f"{sub}/{os.path.basename(p)[:-4]}" not in ex]
            assert files and not (set(files) & seen), (sname, len(files))
            out[tag][sname] = evaluate(m, files, names_map)
            r = out[tag][sname]
            print(tag, sname, json.dumps({k: r.get(k) for k in ("images", "objects", "mAP50", "mAP50_95", "recall_at_025", "precision_at_025", "large_vehicle_any_class_recall")}), flush=True)
    json.dump(out, open(ROOT / "results" / "eval_v3.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
