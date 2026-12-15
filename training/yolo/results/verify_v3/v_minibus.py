"""Per-frame class scores on the large_vehicle GT boxes of holdout_2nd (v2.1 vs v3, .pt, conf 0.001)."""
import json, os, sys
import numpy as np
# paths: folders of this repository unless set in the environment (see README)
_YOLO_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _YOLO_DIR)
import v_eval as ve
from common import CLASSES
P = json.load(open(ve.OUT + r"\preds_conf0001.json")); LV = CLASSES.index("large_vehicle")
out = {}
for tag in ("v2.1", "v3"):
    d = P[tag + "|holdout_2nd"]; rows = []
    for f, p in zip(d["files"], d["preds"]):
        gc, gb = ve.gt(os.path.join(ve.D, "real_b2", "holdout", "images", f))
        b = np.array(p["b"]).reshape(-1, 4); c = np.array(p["c"]); s = np.array(p["s"])
        for j in np.flatnonzero(gc == LV):
            I = ve.iou_m(gb[j:j + 1], b)[0]; k = np.flatnonzero(I >= 0.5); k = k[np.argsort(-s[k])]
            lv = [s[i] for i in k if c[i] == LV]
            rows.append(dict(img=f, top=[(CLASSES[c[i]], round(float(s[i]), 3)) for i in k[:2]], lv_best=round(float(max(lv)), 3) if lv else 0.0))
    out[tag] = rows
for a, b in zip(out["v2.1"], out["v3"]):
    print(a["img"][:24], "v2.1", a["top"], "| v3", b["top"], "lv", b["lv_best"])
json.dump(out, open(ve.OUT + r"\minibus_holdout2nd.json", "w"), indent=1)
