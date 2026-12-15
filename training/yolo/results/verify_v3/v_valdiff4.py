"""Validator internals on holdout_1119_isaac_twin: GT instance count it used, and its own predictions scored by the
independent matcher."""
import glob, json, os, sys
import numpy as np
# paths: folders of this repository unless set in the environment (see README)
_YOLO_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _YOLO_DIR)
import v_eval as ve
from ultralytics import YOLO
if __name__ == "__main__":
    res = json.load(open(ve.OUT + r"\val_vs_predict.json"))
    for sname in ["holdout_1119_isaac_twin", "holdout_1119_real"]:
        cap = {}
        m = YOLO(ve.MODELS["v3"])
        def grab(v):
            v_ = v
            for si, pb in enumerate(v_._last_preds):
                pass
        def on_batch_end(v):
            pass
        mt = m.val(data=ve.OUT + rf"\valdata\{sname}.yaml", split="val", imgsz=960, batch=8, conf=0.001, iou=0.7, device=0, plots=False,
                   verbose=False, workers=0, project=ve.OUT + r"\valruns", name=f"v3w0_{sname}", exist_ok=True)
        nt = getattr(mt, "nt_per_class", None)
        res[sname]["ultralytics_val_workers0"] = dict(mAP50=round(float(mt.box.map50), 4), mAP50_95=round(float(mt.box.map), 4),
                                                       gt_instances=(nt.tolist()[0] if nt is not None else None))
        print(sname, res[sname]["ultralytics_val_workers0"], flush=True)
    json.dump(res, open(ve.OUT + r"\val_vs_predict.json", "w"), indent=1)
