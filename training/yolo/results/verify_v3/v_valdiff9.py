"""Confirm: the validator's canvas is 992x576 for a 960x540 image (16 px grey border on every side, rect pad=0.5).
Predict on the same padded canvas and score with the independent matcher."""
import glob, json, os, sys
import numpy as np, cv2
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
        files = sorted(glob.glob(ve.OUT + rf"\valdata\{sname}\images\*.jpg")); per = []
        for f in files:
            im = cv2.imread(f); small = cv2.resize(im, (960, 540), interpolation=cv2.INTER_LINEAR)
            can = cv2.copyMakeBorder(small, 18, 18, 16, 16, cv2.BORDER_CONSTANT, value=(114, 114, 114))  # 992x576
            r = m.predict(can, imgsz=992, conf=0.001, iou=0.7, device=0, verbose=False)[0]
            b = r.boxes.xyxy.cpu().numpy().astype(float).reshape(-1, 4); b[:, [0, 2]] -= 16; b[:, [1, 3]] -= 18
            b = np.clip(b, 0, [960, 540, 960, 540]) * (1280 / 960)
            gc, gb = ve.gt(f)
            per.append(ve.per_image_match(gc, gb, np.array([nm[int(c)] for c in r.boxes.cls.cpu().numpy()], int), b, r.boxes.conf.cpu().numpy().astype(float)))
        s = ve.score(per); res[sname]["predict_on_val_canvas_992x576"] = dict(mAP50=round(s["mAP50"], 4), mAP50_95=round(s["mAP50_95"], 4))
        print(sname, res[sname]["predict_on_val_canvas_992x576"], flush=True)
    json.dump(res, open(ve.OUT + r"\val_vs_predict.json", "w"), indent=1, default=str)
