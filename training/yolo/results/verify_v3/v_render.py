"""Audit renders on RAW 11/19 frames (un-greyed, from the bags).
 audit/: 48 holdout instants (24 S06 + 24 S07, evenly spaced). green = GT matched by v3 (IoU>=0.5), orange thick = GT
         that v3 missed, magenta thick = v3 box (conf>=0.25) not matching any GT, yellow thin = teacher ignore region
         (greyed in the dataset copy). Class tag only when v3 says something other than person.
 other/: 25 other instants of S06/S07 (never in any set), v3 at conf 0.25, red boxes + class tag.
Two frames per sheet, stacked."""
import glob, json, os, sys
import cv2, numpy as np
from ultralytics import YOLO
# paths: folders of this repository unless set in the environment (see README)
_ISAAC_DIR = os.environ.get("CAPSTONE_ISAAC", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "simulation", "isaac")))
_YOLO_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(_ISAAC_DIR, "real")); sys.path.insert(0, _YOLO_DIR)
import build_real19 as br
from common import CLASSES
ROOT = _YOLO_DIR; D = ROOT + r"\dataset"; OUT = ROOT + r"\results\verify_v3"
m = YOLO(ROOT + r"\runs\yolo26s_v3\weights\best.pt"); nm = {i: n for i, n in m.names.items()}
raw = json.load(open(D + r"\real19_teacher_raw.json"))
def gtb(name):
    rows = [list(map(float, l.split())) for l in open(D + rf"\real19\holdout\labels\{name}.txt").read().split("\n") if l.strip()]
    a = np.array(rows, float).reshape(-1, 5)
    return np.column_stack([(a[:, 1] - a[:, 3] / 2) * 1280, (a[:, 2] - a[:, 4] / 2) * 720, (a[:, 1] + a[:, 3] / 2) * 1280, (a[:, 2] + a[:, 4] / 2) * 720])
def iou_m(a, b):
    if not len(a) or not len(b): return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    i = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None); ar = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return i / (ar(a)[:, None] + ar(b)[None, :] - i)
def R(im, b, col, t, tag=None):
    b = [int(round(v)) for v in b]; cv2.rectangle(im, (b[0], b[1]), (b[2], b[3]), col, t)
    if tag: cv2.putText(im, tag, (b[0], max(b[1] - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
def sheets(ims, folder, prefix):
    os.makedirs(folder, exist_ok=True)
    for k in range(0, len(ims), 2):
        pair = ims[k:k + 2]
        if len(pair) == 1: pair.append(np.zeros_like(pair[0]))
        cv2.imwrite(os.path.join(folder, f"{prefix}_{k // 2:02d}.jpg"), np.vstack([pair[0], np.full((8, 1280, 3), 255, np.uint8), pair[1]]), [cv2.IMWRITE_JPEG_QUALITY, 92])
# audit sample
allh = sorted(glob.glob(OUT + r"\raw19\holdout_same\images\*.jpg"))
pick = []
for sc in ("S06", "S07"):
    L = [p for p in allh if os.path.basename(p).startswith(sc)]
    pick += [L[int(i)] for i in np.linspace(0, len(L) - 1, 24)]
rec, ims = [], []
for p in pick:
    name = os.path.basename(p)[:-4]; im = cv2.imread(p)
    G = gtb(name)
    r = m.predict(p, imgsz=960, conf=0.25, device=0, verbose=False)[0]
    P = r.boxes.xyxy.cpu().numpy(); C = [nm[int(c)] for c in r.boxes.cls.cpu().numpy()]; S = r.boxes.conf.cpu().numpy()
    fz = br.fuse(raw[f"real19/holdout/images/{name}.jpg"])
    keep = [b for b, mc, n, bc in fz if mc >= 0.45 or (n >= 2 and bc >= 0.5)]
    ign = [b for b, mc, n, bc in fz if bc >= 0.25 and b not in keep]
    I = iou_m(G, P); used = set(); gm = np.zeros(len(G), bool)
    for j in np.argsort(-S):
        if not len(G): break
        cand = [(I[g, j], g) for g in range(len(G)) if g not in used and C[j] == "person"]
        if cand:
            v, g = max(cand)
            if v >= 0.5: used.add(g); gm[g] = True; continue
        R(im, P[j], (255, 0, 255), 3, None if C[j] == "person" else C[j])
        rec.append(dict(img=name, kind="v3_FP", box=[round(float(x)) for x in P[j]], cls=C[j], conf=round(float(S[j]), 3)))
    for b in ign: R(im, b, (0, 255, 255), 1)
    for g in range(len(G)):
        if gm[g]: R(im, G[g], (0, 200, 0), 1)
        else:
            R(im, G[g], (0, 140, 255), 3); rec.append(dict(img=name, kind="v3_FN", box=[round(float(x)) for x in G[g]]))
    ims.append(im)
sheets(ims, OUT + r"\audit", "audit")
json.dump(dict(images=[os.path.basename(p) for p in pick], disagreements=rec), open(OUT + r"\audit\auto_disagreements.json", "w"), indent=1)
print("audit", len(pick), "FN", sum(r["kind"] == "v3_FN" for r in rec), "FP", sum(r["kind"] == "v3_FP" for r in rec))
# other instants
ims, rec2 = [], []
for p in sorted(glob.glob(OUT + r"\raw19\other\images\*.jpg")):
    im = cv2.imread(p); r = m.predict(p, imgsz=960, conf=0.25, device=0, verbose=False)[0]
    for b, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
        R(im, b, (0, 0, 255), 2, None if nm[int(c)] == "person" else nm[int(c)])
        rec2.append(dict(img=os.path.basename(p), cls=nm[int(c)], conf=round(float(s), 3), box=[round(float(x)) for x in b]))
    ims.append(im)
sheets(ims, OUT + r"\other", "other")
json.dump(rec2, open(OUT + r"\other\v3_preds_conf025.json", "w"), indent=1)
from collections import Counter
print("other", Counter(r["cls"] for r in rec2))
