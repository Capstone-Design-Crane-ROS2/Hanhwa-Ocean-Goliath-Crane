"""lag_quick.py Sxx <isaac frames dir> -> horizontal lag (s) of Isaac people vs the original (verify/camera dets 'o'),
regression of box-centre offset on the original box velocity; YOLO26m-seg on the Isaac frames (GPU)."""
import json, os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diag_people as dp
from ultralytics import YOLO
S, fdir = sys.argv[1], sys.argv[2]
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dets = json.load(open(os.path.join(D, "verify", "camera", "dets", S + ".json")))["frames"]
T = {k: v for k, v in dp.load_tracks(S).items() if not k.startswith("L")}
m = YOLO(os.path.join(D, "tracks", "models", "yolo26m-seg.pt"))
prev, L = {}, []
for f in dets:
    fp = os.path.join(fdir, f"{f['stamp']}.png")
    if not os.path.exists(fp):
        continue
    r = m.predict(np.asarray(Image.open(fp).convert("RGB"))[..., ::-1].copy(), imgsz=1280, conf=0.4, classes=[0], verbose=False, half=True)[0]
    bi = [list(b) + [0] for b in r.boxes.xyxy.cpu().numpy()] if r.boxes is not None else []
    pb = dp.people_boxes(T, f["stamp"])
    ao, ai = dp.assign(f["o"], pb), dp.assign(bi, pb)
    bo = {p: b for p, b in zip(ao, f["o"]) if p}; bis = {p: b for p, b in zip(ai, bi) if p}
    for p in bo:
        co = (bo[p][0] + bo[p][2]) / 2
        if p in prev and 0 < f["stamp"] - prev[p][0] < 0.25e9 and p in bis:
            v = (co - prev[p][1]) / ((f["stamp"] - prev[p][0]) / 1e9)
            if abs(v) > 60 and 0 < bo[p][0] and bo[p][2] < 1280:
                L.append(((bis[p][0] + bis[p][2]) / 2 - co, v))
        prev[p] = (f["stamp"], co)
L = np.array(L)
lag = np.sum(L[:, 0] * L[:, 1]) / np.sum(L[:, 1] ** 2)
print(S, fdir[-30:], "n", len(L), "lag ms (LS)", round(1000 * lag, 1), "median ms", round(1000 * np.median(L[:, 0] / L[:, 1]), 1))
