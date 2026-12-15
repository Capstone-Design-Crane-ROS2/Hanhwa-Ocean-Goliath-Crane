"""Person-only 11/19 sets: does the validator's rect letterbox (960x576 instead of predict's 960x544) explain the gap?"""
import glob, json, os, sys
import numpy as np
# paths: folders of this repository unless set in the environment (see README)
_YOLO_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _YOLO_DIR)
import v_eval as ve
from common import CLASSES
from ultralytics import YOLO
if __name__ == "__main__":
    res = json.load(open(ve.OUT + r"\val_vs_predict.json"))
    m = YOLO(ve.MODELS["v3"]); nm = {i: CLASSES.index(n) for i, n in m.names.items()}
    for sname in ["holdout_1119_real", "holdout_1119_isaac_twin"]:
        for tag, isz in (("predict_imgsz_576x960", (576, 960)), ("predict_imgsz_1280", 1280)):
            files = sorted(glob.glob(ve.OUT + rf"\valdata\{sname}\images\*.jpg")); per = []
            for f in files:
                r = m.predict(f, imgsz=isz, conf=0.001, iou=0.7, device=0, verbose=False)[0]
                gc, gb = ve.gt(f)
                per.append(ve.per_image_match(gc, gb, np.array([nm[int(c)] for c in r.boxes.cls.cpu().numpy()], int),
                                              r.boxes.xyxy.cpu().numpy().astype(float).reshape(-1, 4), r.boxes.conf.cpu().numpy().astype(float)))
            s = ve.score(per); res[sname][tag] = dict(mAP50=round(s["mAP50"], 4), mAP50_95=round(s["mAP50_95"], 4))
            print(sname, tag, res[sname][tag], flush=True)
    json.dump(res, open(ve.OUT + r"\val_vs_predict.json", "w"), indent=1)
