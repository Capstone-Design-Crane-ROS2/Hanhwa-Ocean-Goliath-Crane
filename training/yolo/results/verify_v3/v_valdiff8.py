"""Capture the validator's own predictions + GT (letterbox space) per image and score them with the independent
matcher; also log image tensor shapes and compare per-image prediction counts with predict()."""
import json, os, sys
import numpy as np, torch
# paths: folders of this repository unless set in the environment (see README)
_YOLO_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _YOLO_DIR)
import v_eval as ve
from ultralytics import YOLO
from ultralytics.models.yolo.detect import val as dv
if __name__ == "__main__":
    res = json.load(open(ve.OUT + r"\val_vs_predict.json"))
    for sname in ["holdout_1119_real"]:
        cap = []
        orig = dv.DetectionValidator.update_metrics
        def patched(self, preds, batch):
            for si, pred in enumerate(preds):
                pb = self._prepare_batch(si, batch); pn = self._prepare_pred(pred)
                cap.append(dict(im=os.path.basename(pb["im_file"]), shape=list(pb["imgsz"]), gc=pb["cls"].cpu().numpy().astype(int), gb=pb["bboxes"].cpu().numpy().astype(float),
                                pc=pn["cls"].cpu().numpy().astype(int), pbx=pn["bboxes"].cpu().numpy().astype(float), ps=pn["conf"].cpu().numpy().astype(float),
                                half=str(batch["img"].dtype)))
            return orig(self, preds, batch)
        dv.DetectionValidator.update_metrics = patched
        m = YOLO(ve.MODELS["v3"])
        mt = m.val(data=ve.OUT + rf"\valdata\{sname}.yaml", split="val", imgsz=960, batch=8, conf=0.001, iou=0.7, device=0, plots=False,
                   verbose=False, workers=0, project=ve.OUT + r"\valruns", name=f"v3w0_{sname}", exist_ok=True)
        dv.DetectionValidator.update_metrics = orig
        per = [ve.per_image_match(c["gc"], c["gb"], c["pc"], c["pbx"].reshape(-1, 4), c["ps"]) for c in cap]
        s = ve.score(per)
        P = json.load(open(ve.OUT + r"\preds_conf0001.json"))["v3|" + sname]
        cnt_pred = dict(zip(P["files"], [len(p["s"]) for p in P["preds"]]))
        diffs = [(c["im"], len(c["ps"]), cnt_pred.get(c["im"])) for c in cap][:8]
        res[sname]["val_own_preds_independent_matcher"] = dict(mAP50=round(s["mAP50"], 4), mAP50_95=round(s["mAP50_95"], 4), shapes=sorted({tuple(c["shape"]) for c in cap}),
                                                                dtype=sorted({c["half"] for c in cap}), first_images_val_vs_predict_counts=diffs,
                                                                max_score_val=float(max(c["ps"].max() for c in cap if len(c["ps"]))))
        print(sname, res[sname]["val_own_preds_independent_matcher"], flush=True)
    json.dump(res, open(ve.OUT + r"\val_vs_predict.json", "w"), indent=1, default=str)
