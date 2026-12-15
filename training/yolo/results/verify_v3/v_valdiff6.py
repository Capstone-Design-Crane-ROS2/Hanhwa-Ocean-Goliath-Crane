"""Capture the validator's per-image stats (tp matrix, conf, pred_cls, target_cls) and re-score them with
ultralytics.utils.metrics.ap_per_class (what eval3 calls). Same predictions -> is the gap in the AP step?"""
import json, os, sys
import numpy as np
# paths: folders of this repository unless set in the environment (see README)
_YOLO_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _YOLO_DIR)
import v_eval as ve
from ultralytics import YOLO
from ultralytics.utils import metrics as um
from ultralytics.utils.metrics import ap_per_class
if __name__ == "__main__":
    res = json.load(open(ve.OUT + r"\val_vs_predict.json"))
    for sname in ["holdout_1119_real", "holdout_1119_isaac_twin"]:
        rec = []
        orig = um.DetMetrics.update_stats
        def patched(self, stat):
            rec.append({k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in stat.items()})
            return orig(self, stat)
        um.DetMetrics.update_stats = patched
        m = YOLO(ve.MODELS["v3"])
        mt = m.val(data=ve.OUT + rf"\valdata\{sname}.yaml", split="val", imgsz=960, batch=8, conf=0.001, iou=0.7, device=0, plots=False,
                   verbose=False, workers=0, project=ve.OUT + r"\valruns", name=f"v3w0_{sname}", exist_ok=True)
        um.DetMetrics.update_stats = orig
        tp = np.concatenate([r["tp"] for r in rec]); conf = np.concatenate([r["conf"] for r in rec])
        pc = np.concatenate([r["pred_cls"] for r in rec]); tc = np.concatenate([r["target_cls"] for r in rec])
        out = ap_per_class(tp, conf, pc, tc)
        ap = out[5]
        n_pred = len(conf); n_pred_person = int((pc == 0).sum())
        res[sname]["val_stats_rescored_ap_per_class"] = dict(mAP50=round(float(ap[:, 0].mean()), 4), mAP50_95=round(float(ap.mean()), 4),
                                                              n_pred=n_pred, n_pred_person=n_pred_person, val_reported=[round(float(mt.box.map50), 4), round(float(mt.box.map), 4)],
                                                              stat_keys=sorted(rec[0].keys()))
        print(sname, res[sname]["val_stats_rescored_ap_per_class"], flush=True)
    json.dump(res, open(ve.OUT + r"\val_vs_predict.json", "w"), indent=1)
