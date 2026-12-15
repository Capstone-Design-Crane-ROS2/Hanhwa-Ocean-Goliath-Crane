"""Sim-to-real gap of the Isaac twins of the 11/19 bags (camera), 2026-11-29. Writes results/simreal.json.

Test images: the 189 real S06/S07 holdout frames and the Isaac twins of the very same instants (never trained on).
  real_hold     real19/holdout              teacher-ensemble labels (the real rule)
  twin_teacher  simreal/twin_teacher        the same teacher and rule run on the twin images
  twin_exact    isaac19/holdout_sim         exact Isaac render labels (visible_px >= 150)

1. Transfer matrix: mAP of COCO yolo26s (person only, no training), R (real19/train), S (isaac19/train; best on the
   real tune set and its last epoch), SR (both) and YOLO v3 on each test set.
   Sim-to-real gap of a detector = its real_hold score minus its twin_teacher score (same instants, same label rule).
   Transfer ratio = S on real / R on real (Isaac training data in place of the same amount of real data).
2. Paired agreement: detections (conf 0.25) on each real frame vs its twin, matched at IoU 0.5.
3. Appearance: KID (x1000, Inception-v3 pool features) and a logistic real-vs-Isaac classifier (5-fold, folds by frame)
   on whole frames and on person crops, with a real-vs-real baseline (S06/S07 real vs S09 real, other scenario).
   Sharpness (Laplacian variance) and colour of the paired person crops.
"""
import glob
import json
import os
from functools import partial

import cv2
import numpy as np
import torch

import eval3
from common import CLASSES, ROOT
from ultralytics import YOLO
from ultralytics.utils.metrics import box_iou

D = ROOT / "dataset"
SETS = {"real_hold": "real19/holdout", "twin_teacher": "simreal/twin_teacher", "twin_exact": "isaac19/holdout_sim"}
MODELS = {"coco_zero_shot": "yolo26s.pt", "R_real_only": "runs/simreal_R/weights/best.pt",
          "S_isaac_only": "runs/simreal_S/weights/best.pt", "S_isaac_only_last": "runs/simreal_S/weights/last.pt",
          "SR_real_isaac": "runs/simreal_SR/weights/best.pt", "yolo_v3": "runs/yolo26s_v3/weights/best.pt"}
OUT = ROOT / "results" / "simreal.json"


def files(sub):
    return sorted(glob.glob(str(D / sub / "images" / "*.jpg")))


def load(tag):
    m = YOLO(MODELS[tag])
    if tag == "coco_zero_shot":  # COCO class 0 is person = CLASSES[0]; other COCO classes are not scored
        m.predict = partial(m.predict, classes=[0])
        nm = {i: 0 for i in m.names}
    else:
        nm = {i: CLASSES.index(n) for i, n in m.names.items()}
    return m, nm


def transfer():
    res = {}
    for tag in MODELS:
        m, nm = load(tag)
        res[tag] = {}
        for s, sub in SETS.items():
            r = eval3.evaluate(m, files(sub), nm)
            res[tag][s] = {k: r[k] for k in ("images", "objects", "mAP50", "mAP50_95", "recall_at_025", "precision_at_025")}
        print(tag, json.dumps(res[tag]), flush=True)
    return res


def paired():
    out = {}
    real, twin = files(SETS["real_hold"]), files(SETS["twin_teacher"])
    assert [os.path.basename(p) for p in real] == [os.path.basename(p) for p in twin]
    for tag in ("coco_zero_shot", "yolo_v3"):
        m, _ = load(tag)
        tp = nr = nt = 0
        for a, b in zip(real, twin):
            pa = m.predict(a, imgsz=960, conf=0.25, verbose=False)[0].boxes.xyxy.cpu()
            pb = m.predict(b, imgsz=960, conf=0.25, verbose=False)[0].boxes.xyxy.cpu()
            nr += len(pa); nt += len(pb)
            if len(pa) and len(pb):
                iou = box_iou(pa, pb).numpy()
                while iou.size and iou.max() >= 0.5:  # greedy one-to-one
                    i, j = np.unravel_index(iou.argmax(), iou.shape)
                    tp += 1; iou[i, :] = -1; iou[:, j] = -1
        out[tag] = dict(real_dets=nr, twin_dets=nt, matched=tp, twin_recall_of_real=round(tp / max(nr, 1), 4), twin_precision=round(tp / max(nt, 1), 4))
        print("paired", tag, out[tag], flush=True)
    return out


# ---------------------------------------------------------------- appearance
_inc = {}


def feats(images):
    """Inception-v3 (torchvision ImageNet weights, cached locally) 2048-d pool features of RGB uint8 images"""
    if "m" not in _inc:
        from torchvision.models import Inception_V3_Weights, inception_v3
        m = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, aux_logits=True)
        m.fc = torch.nn.Identity()
        _inc["m"] = m.eval().cuda()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda()
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
    out = []
    with torch.no_grad():
        for i in range(0, len(images), 32):
            x = torch.stack([torch.from_numpy(cv2.resize(im, (299, 299), interpolation=cv2.INTER_AREA)) for im in images[i:i + 32]])
            x = (x.permute(0, 3, 1, 2).float().cuda() / 255 - mean) / std
            out.append(_inc["m"](x).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def kid(X, Y, n_sub=50, size=None, seed=0):
    """unbiased KID (cubic polynomial kernel), mean over random subsets, x1000"""
    rng = np.random.default_rng(seed)
    d = X.shape[1]
    size = size or min(len(X), len(Y), 150)
    k = lambda a, b: (a @ b.T / d + 1) ** 3
    v = []
    for _ in range(n_sub):
        x, y = X[rng.choice(len(X), size, False)], Y[rng.choice(len(Y), size, False)]
        kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
        m = size
        v.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())
    return round(float(np.mean(v)) * 1000, 3), round(float(np.std(v)) * 1000, 3)


def domain_clf(X, Y, gx, gy, folds=5, seed=0):
    """logistic regression real (0) vs other (1), folds split by group (frame), standardised features; accuracy, AUC"""
    Z = np.concatenate([X, Y]); t = np.r_[np.zeros(len(X)), np.ones(len(Y))]
    g = np.r_[gx, gy]
    ug = np.unique(g); rng = np.random.default_rng(seed); rng.shuffle(ug)
    fold = {u: i % folds for i, u in enumerate(ug)}
    f = np.array([fold[u] for u in g])
    pred = np.zeros(len(t))
    for k in range(folds):
        tr, te = f != k, f == k
        mu, sd = Z[tr].mean(0), Z[tr].std(0) + 1e-6
        A = torch.tensor((Z[tr] - mu) / sd, dtype=torch.float32); b = torch.tensor(t[tr], dtype=torch.float32)
        w = torch.zeros(A.shape[1], requires_grad=True); c = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([w, c], max_iter=200)

        def step():
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(A @ w + c, b) + 1e-2 * (w ** 2).sum()
            loss.backward()
            return loss
        opt.step(step)
        with torch.no_grad():
            pred[te] = torch.sigmoid(torch.tensor((Z[te] - mu) / sd, dtype=torch.float32) @ w + c).numpy()
    acc = float(((pred > 0.5) == t).mean())
    pos, neg = pred[t == 1], pred[t == 0]
    auc = float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())
    return dict(accuracy=round(acc, 3), auc=round(auc, 3), n=[int(len(X)), int(len(Y))])


def crops(sub, min_h=48):
    """person crops (labels of that set) with their frame name; boxes cut by the image border are skipped"""
    out, grp = [], []
    for f in files(sub):
        im = cv2.imread(f)[..., ::-1]
        hh, ww = im.shape[:2]
        _, B = eval3.load_labels(f)
        for x0, y0, x1, y1 in B:
            if y1 - y0 < min_h or x0 < 2 or y0 < 2 or x1 > ww - 2 or y1 > hh - 2:
                continue
            out.append(np.ascontiguousarray(im[int(y0):int(y1), int(x0):int(x1)])); grp.append(os.path.basename(f))
    return out, np.array(grp)


def appearance():
    res = {}
    img = {s: [cv2.imread(f)[..., ::-1].copy() for f in files(sub)] for s, sub in (("real", SETS["real_hold"]), ("twin", SETS["twin_teacher"]), ("real_s09", "real19/tune"))}
    grp = {s: np.array([os.path.basename(f) for f in files(sub)]) for s, sub in (("real", SETS["real_hold"]), ("twin", SETS["twin_teacher"]), ("real_s09", "real19/tune"))}
    F = {s: feats(v) for s, v in img.items()}
    res["frames"] = dict(
        kid_real_vs_twin=kid(F["real"], F["twin"], size=90), kid_real_vs_real_other_scenario=kid(F["real"], F["real_s09"], size=90),
        kid_twin_vs_real_other_scenario=kid(F["twin"], F["real_s09"], size=90),
        clf_real_vs_twin=domain_clf(F["real"], F["twin"], grp["real"], grp["twin"]),
        clf_real_vs_real_other_scenario=domain_clf(F["real"], F["real_s09"], grp["real"], np.char.add("s09_", grp["real_s09"])))
    print("frames", res["frames"], flush=True)
    cr, gr = crops(SETS["real_hold"])
    ct, gt = crops(SETS["twin_exact"])
    c9, g9 = crops("real19/tune")
    Fc = {"real": feats(cr), "twin": feats(ct), "real_s09": feats(c9)}
    res["person_crops"] = dict(
        n=dict(real=len(cr), twin=len(ct), real_s09=len(c9)),
        kid_real_vs_twin=kid(Fc["real"], Fc["twin"]), kid_real_vs_real_other_scenario=kid(Fc["real"], Fc["real_s09"], size=min(150, len(c9))),
        clf_real_vs_twin=domain_clf(Fc["real"], Fc["twin"], gr, gt),
        clf_real_vs_real_other_scenario=domain_clf(Fc["real"], Fc["real_s09"], gr, np.char.add("s09_", g9)))
    lap = lambda L: [float(cv2.Laplacian(cv2.cvtColor(c, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()) for c in L]
    mean_rgb = lambda L: np.array([c.reshape(-1, 3).mean(0) for c in L])
    res["person_crops"].update(
        sharpness_laplacian_var_median=dict(real=round(float(np.median(lap(cr))), 1), twin=round(float(np.median(lap(ct))), 1)),
        mean_rgb_median=dict(real=np.median(mean_rgb(cr), 0).round(1).tolist(), twin=np.median(mean_rgb(ct), 0).round(1).tolist()),
        box_height_px_median=dict(real=float(np.median([c.shape[0] for c in cr])), twin=float(np.median([c.shape[0] for c in ct]))))
    fl = lambda L: [float(cv2.Laplacian(cv2.cvtColor(c, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()) for c in L]
    res["frames"]["sharpness_laplacian_var_median"] = dict(real=round(float(np.median(fl(img["real"]))), 1), twin=round(float(np.median(fl(img["twin"]))), 1))
    print("crops", res["person_crops"], flush=True)
    return res


if __name__ == "__main__":
    R = dict(transfer=transfer(), paired=paired(), appearance=appearance())
    json.dump(R, open(OUT, "w", encoding="utf-8"), indent=1)
    print("wrote", OUT)
