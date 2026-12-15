"""Isolate why ultralytics model.val scores above eval3/own scorer: rerun predict with the validator's NMS settings
(multi_label=True) and, separately, with the validator's rect padding (image letterboxed to 960x576), score each with the
independent matcher of v_eval.py."""
import glob, json, os, sys
import numpy as np, cv2
# paths: folders of this repository unless set in the environment (see README)
_YOLO_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _YOLO_DIR)
import v_eval as ve
from common import CLASSES
import ultralytics.models.yolo.detect.predict as dp
from ultralytics import YOLO

def run(sname, multilabel):
    orig = dp.nms.non_max_suppression
    if multilabel:
        def patched(*a, **k):
            k["multi_label"] = True
            return orig(*a, **k)
        dp.nms.non_max_suppression = patched
    try:
        m = YOLO(ve.MODELS["v3"]); nm = {i: CLASSES.index(n) for i, n in m.names.items()}
        files = sorted(glob.glob(ve.OUT + rf"\valdata\{sname}\images\*.jpg")); per = []
        for f in files:
            r = m.predict(f, imgsz=960, conf=0.001, iou=0.7, device=0, verbose=False)[0]
            gc, gb = ve.gt(f)
            per.append(ve.per_image_match(gc, gb, np.array([nm[int(c)] for c in r.boxes.cls.cpu().numpy()], int),
                                          r.boxes.xyxy.cpu().numpy().astype(float).reshape(-1, 4), r.boxes.conf.cpu().numpy().astype(float)))
        s = ve.score(per)
        return dict(mAP50=round(s["mAP50"], 4), mAP50_95=round(s["mAP50_95"], 4), per_class_ap50=s["per_class_ap50"])
    finally:
        dp.nms.non_max_suppression = orig

if __name__ == "__main__":
    res = {}
    for sname in ["holdout_1119_real", "holdout_1119_isaac_twin", "holdout_2nd", "holdout_1st"]:
        res[sname] = {"predict_single_label": run(sname, False), "predict_multi_label": run(sname, True)}
        print(sname, json.dumps(res[sname]), flush=True)
    json.dump(res, open(ve.OUT + r"\val_vs_predict.json", "w"), indent=1)
