"""Why does ultralytics model.val score higher than eval3? Take val's own predictions (save_json) and score them with
the independent matcher from v_eval.py: (a) all predictions (multi-label NMS), (b) one class per box (argmax, as predict)."""
import glob, json, os, sys
import numpy as np
# paths: folders of this repository unless set in the environment (see README)
_YOLO_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(_YOLO_DIR, "results", "verify_v3")); sys.path.insert(0, _YOLO_DIR)
import v_eval as ve
from ultralytics import YOLO
OUT = ve.OUT; res = {}
for sname in ["holdout_1119_real", "holdout_1119_isaac_twin", "holdout_2nd"]:
    m = YOLO(ve.MODELS["v3"])
    mt = m.val(data=OUT + rf"\valdata\{sname}.yaml", split="val", imgsz=960, batch=8, conf=0.001, iou=0.7, device=0, plots=False, verbose=False,
               save_json=True, project=OUT + r"\valruns", name=f"v3json_{sname}", exist_ok=True)
    pj = json.load(open(OUT + rf"\valruns\v3json_{sname}\predictions.json"))
    files = sorted(glob.glob(OUT + rf"\valdata\{sname}\images\*.jpg"))
    by = {}
    for d in pj: by.setdefault(str(d["image_id"]), []).append(d)
    out = {"val_reported": dict(mAP50=round(float(mt.box.map50), 4), mAP50_95=round(float(mt.box.map), 4))}
    for mode in ("multilabel", "argmax_per_box"):
        per = []
        for f in files:
            L = by.get(os.path.basename(f)[:-4], [])
            if mode == "argmax_per_box":
                best = {}
                for d in L:
                    k = tuple(round(v, 2) for v in d["bbox"])
                    if k not in best or d["score"] > best[k]["score"]: best[k] = d
                L = list(best.values())
            b = np.array([[d["bbox"][0], d["bbox"][1], d["bbox"][0] + d["bbox"][2], d["bbox"][1] + d["bbox"][3]] for d in L], float).reshape(-1, 4)
            c = np.array([d["category_id"] - 1 for d in L], int); s = np.array([d["score"] for d in L], float)
            gc, gb = ve.gt(f)
            per.append(ve.per_image_match(gc, gb, c, b, s))
        r = ve.score(per); out[mode] = dict(mAP50=round(r["mAP50"], 4), mAP50_95=round(r["mAP50_95"], 4), per_class_ap50=r["per_class_ap50"])
        out[mode + "_n_pred"] = int(sum(len(by.get(os.path.basename(f)[:-4], [])) for f in files)) if mode == "multilabel" else None
    res[sname] = out; print(sname, json.dumps(out), flush=True)
json.dump(res, open(OUT + r"\val_vs_predict.json", "w"), indent=1)
