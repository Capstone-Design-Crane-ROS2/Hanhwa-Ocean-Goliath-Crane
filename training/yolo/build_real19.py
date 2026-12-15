"""11/19 real-sensor bags (D435i 1280x720, Manhae plaza, 13 people) + their Isaac twins -> YOLO person data (v3, 2026-11-28).

Split by whole scenario (the same 13 people and the same plaza in every bag, so a scenario is the largest unit that
does not leak):
  train   S01 S02 S03 S04 S05 S08   real frames (teacher labels)  +  Isaac-twin frames (exact render labels)
  tune    S09                       real frames only (early stopping never sees Isaac)
  holdout S06 S07                   real frames (scored once); the Isaac twins of S06/S07 go to a separate sim set

Labels
  real : the bags have no ground truth. Pseudo labels from a 3-model teacher ensemble (yolo11x-seg with TTA,
         yolo26m-seg, yolo26m-pose; imgsz 1280, conf >= 0.1): boxes of different models with IoU >= 0.55 are fused
         (confidence-weighted). Kept as a label when the mean of the per-model best confidences >= 0.45, or when two
         models agree with a best confidence >= 0.5. Clusters with a best confidence >= 0.25 that are not kept are
         greyed out as ignore regions (build_real.ignore_regions: the surrounding median), never used as background.
  isaac: labels_isaac.json written by capstone_isaac/real/make_bag.py: each Isaac person's visible pixels in the final
         image. Boxes with < 150 visible px or < 14 px height are greyed out (too small to call). Teacher boxes
         (conf >= 0.5) that touch no Isaac box are greyed too (a recorded person left in the moving-rig background).
Frames: train stride 6 (real) and stride 6 offset 3 (Isaac, other instants), tune stride 12, holdout stride 3.

  set PYTHONPATH=<repo>\\training\\lidar\\pylibs
  venv\\Scripts\\python.exe build_real19.py extract      (CPU: images from the bags)
  venv\\Scripts\\python.exe build_real19.py teacher      (GPU: teacher on real + Isaac images, raw json)
  venv\\Scripts\\python.exe build_real19.py labels       (CPU: labels + ignore regions -> real19/, isaac19/)
"""
import glob
import json
import os
import re
import sys

import cv2
import numpy as np

from build_real import ignore_regions
from common import ROOT
# paths: folders of this repository unless set in the environment (see README)
_ISAAC_DIR = os.environ.get("CAPSTONE_ISAAC", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "simulation", "isaac")))

sys.path.insert(0, os.path.join(_ISAAC_DIR, "real"))
import bagio_real as bio  # noqa: E402

D = ROOT / "dataset"
ISAAC_BAGS = os.path.join(_ISAAC_DIR, "out", "real_bags")
MODELS = [(os.path.join(_ISAAC_DIR, "real", "site", "models", "yolo11x-seg.pt"), True),
          (os.path.join(_ISAAC_DIR, "real", "tracks", "models", "yolo26m-seg.pt"), False),
          (os.path.join(_ISAAC_DIR, "real", "tracks", "models", "yolo26m-pose.pt"), False)]
SPLIT = {"train": ["S01", "S02", "S03", "S04", "S05", "S08"], "tune": ["S09"], "holdout": ["S06", "S07"]}
STRIDE = {"train": (6, 0), "tune": (12, 0), "holdout": (3, 0)}
ISAAC_STRIDE = {"train": (6, 3), "holdout_sim": (3, 0)}
W, H = 1280, 720
RAW = D / "real19_teacher_raw.json"


def scen_dirs():
    """S0x -> (original bag dir, Isaac bag dir, Isaac labels json)"""
    out = {}
    for name, d in bio.bag_dirs().items():
        sc = "S" + re.search(r"_s(\d\d)_", name).group(1)
        idir = glob.glob(os.path.join(ISAAC_BAGS, sc + "_*", name))
        out[sc] = (d, os.path.join(idir[0], "bag") if idir else None, os.path.join(idir[0], "labels_isaac.json") if idir else None)
    return out


def extract(which=("real", "isaac")):
    sd = scen_dirs()
    n = {}
    for split, scs in SPLIT.items():
        for sc in scs:
            od, idir, _ = sd[sc]
            st, off = STRIDE[split]
            jobs = [("real19/" + split, od, st, off)]
            isplit = "train" if split == "train" else ("holdout_sim" if split == "holdout" else None)
            if isplit:
                jobs.append(("isaac19/" + isplit, idir, *ISAAC_STRIDE[isplit]))
            for sub, bdir, st, off in jobs:
                if sub.split("19")[0] not in which:
                    continue
                os.makedirs(D / sub / "images", exist_ok=True)
                k = 0
                for _, topic, _, _, b in bio.iter_messages(bdir, [bio.T_IMAGE]):
                    if k % st == off:
                        im = bio.decode_image(b)
                        assert im["image"].shape == (H, W, 3), im["image"].shape
                        cv2.imwrite(str(D / sub / "images" / f"{sc}_{im['stamp_ns']}.jpg"), im["image"][..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
                        n[sub] = n.get(sub, 0) + 1
                    k += 1
                print(sub, sc, n.get(sub), flush=True)
    print(n)


def teacher():
    from ultralytics import YOLO
    files = sorted(glob.glob(str(D / "real19" / "*" / "images" / "*.jpg")) + glob.glob(str(D / "isaac19" / "*" / "images" / "*.jpg")))
    raw = {}
    for mp, tta in MODELS:
        m = YOLO(mp)
        key = os.path.basename(mp)
        for i, f in enumerate(files):
            r = m.predict(f, imgsz=1280, conf=0.1, classes=[0], augment=tta, verbose=False, device=0)[0]
            raw.setdefault(os.path.relpath(f, D).replace(os.sep, "/"), {})[key] = \
                [[round(float(v), 1) for v in b] + [round(float(c), 3)] for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())]
            if i % 500 == 0:
                print(key, i, len(files), flush=True)
    json.dump(raw, open(RAW, "w"))


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i, 1e-6)


def fuse(per_model):
    """per_model {model: [[x0,y0,x1,y1,conf],..]} -> [(box, mean_best_conf, n_models, best_conf)]"""
    allb = sorted([(c, k, b) for k, L in per_model.items() for *b, c in L], key=lambda x: -x[0])
    cl = []
    for c, k, b in allb:
        for g in cl:
            if iou(g["box"], b) >= 0.55 and k not in g["m"]:
                g["m"][k] = (b, c)
                w = np.array([v[1] for v in g["m"].values()])
                g["box"] = list((np.array([v[0] for v in g["m"].values()]) * w[:, None]).sum(0) / w.sum())
                break
            if iou(g["box"], b) >= 0.55:
                break  # a second box of the same model on the same person: absorbed
        else:
            cl.append(dict(box=list(b), m={k: (b, c)}))
    out = []
    for g in cl:
        cs = [v[1] for v in g["m"].values()]
        out.append((g["box"], sum(cs) / len(MODELS), len(cs), max(cs)))
    return out


def yl(b):
    x0, y0, x1, y1 = max(b[0], 0), max(b[1], 0), min(b[2], W), min(b[3], H)
    return f"0 {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}"


def labels():
    raw = json.load(open(RAW))
    sd = scen_dirs()
    isaac_lab = {}
    for sc, (_, _, lj) in sd.items():
        if lj and os.path.exists(lj):
            isaac_lab[sc] = json.load(open(lj))["frames"]
    stats = {}
    for rel, pm in sorted(raw.items()):
        f = D / rel
        sub = rel.split("/images/")[0]
        sc, stamp = os.path.basename(rel)[:-4].split("_")
        img = cv2.imread(str(f))[..., ::-1]
        fz = fuse(pm)
        if sub.startswith("real19"):
            keep = [b for b, mc, n, bc in fz if mc >= 0.45 or (n >= 2 and bc >= 0.5)]
            ign = [b for b, mc, n, bc in fz if bc >= 0.25 and b not in keep]
        else:
            L = isaac_lab[sc].get(stamp)
            assert L is not None, (sc, stamp)
            keep = [r[1:5] for r in L if r[5] >= 150 and r[4] - r[2] >= 14]
            ign = [r[1:5] for r in L if not (r[5] >= 150 and r[4] - r[2] >= 14)]
            ign += [b for b, mc, n, bc in fz if bc >= 0.5 and not any(iou(b, g) > 0 or (min(b[2], g[2]) > max(b[0], g[0]) and min(b[3], g[3]) > max(b[1], g[1])) for g in [r[1:5] for r in L])]
        img2 = ignore_regions(img, [(None, b) for b in ign], keep)
        if img2 is not img:
            cv2.imwrite(str(f), img2[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        os.makedirs(D / sub / "labels", exist_ok=True)
        (D / sub / "labels" / (os.path.basename(rel)[:-4] + ".txt")).write_text("\n".join(yl(b) for b in keep), encoding="utf-8")
        s = stats.setdefault(sub, dict(images=0, boxes=0, ignored=0))
        s["images"] += 1; s["boxes"] += len(keep); s["ignored"] += len(ign)
    json.dump(stats, open(D / "real19_stats.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "extract":
        extract(tuple(sys.argv[2:]) or ("real", "isaac"))
    else:
        {"teacher": teacher, "labels": labels}[sys.argv[1]]()
