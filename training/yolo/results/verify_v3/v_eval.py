"""Independent re-evaluation (read-only on dataset/runs):
 A) ultralytics model.val on copies of the eval sets (own yaml, own folders under verify_v3/valdata)
 B) own predictions (model.predict, conf 0.001) scored with an independent COCO-style matcher
    (confidence-greedy, best-IoU unmatched GT, 101-point interpolated AP) + image bootstrap for v3 - v2.1."""
import glob, json, os, shutil, sys
import numpy as np, cv2, yaml, torch
from ultralytics import YOLO
# paths: folders of this repository unless set in the environment (see README)
_YOLO_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, _YOLO_DIR)
from common import CLASSES
ROOT = _YOLO_DIR; D = ROOT + r"\dataset"; OUT = ROOT + r"\results\verify_v3"
EX = set(open(D + r"\exclude_v2.txt", encoding="utf-8").read().splitlines())
SETS = {"holdout_1st": "real_v2/holdout", "holdout_2nd": "real_b2/holdout", "vtest_isaac": "synth2_v/vtest",
        "holdout_1119_real": "real19/holdout", "holdout_1119_isaac_twin": "isaac19/holdout_sim"}
MODELS = {"v2.1": ROOT + r"\runs\yolo26s_v2\weights\best.pt", "v3": ROOT + r"\runs\yolo26s_v3\weights\best.pt"}

def files_of(sub):
    return [p for p in sorted(glob.glob(D + "\\" + sub.replace("/", "\\") + r"\images\*.jpg")) if f"{sub}/{os.path.basename(p)[:-4]}" not in EX]

def lab_of(img):
    return img.replace("\\images\\", "\\labels\\")[:-4] + ".txt"

def gt(img, lab=None):
    lab = lab or lab_of(img)
    h, w = cv2.imread(img).shape[:2]
    rows = [list(map(float, l.split())) for l in open(lab).read().split("\n") if l.strip()] if os.path.exists(lab) else []
    a = np.array(rows, float).reshape(-1, 5)
    b = np.column_stack([(a[:, 1] - a[:, 3] / 2) * w, (a[:, 2] - a[:, 4] / 2) * h, (a[:, 1] + a[:, 3] / 2) * w, (a[:, 2] + a[:, 4] / 2) * h])
    return a[:, 0].astype(int), b

def iou_m(a, b):
    if not len(a) or not len(b): return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    i = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    ar = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return i / (ar(a)[:, None] + ar(b)[None, :] - i)

THR = np.round(np.arange(0.5, 0.96, 0.05), 2)

def per_image_match(gc, gb, pc, pb, ps):
    """-> per class: list of (score, tp[10]) and n_gt; COCO greedy by score."""
    out = {}
    for c in set(gc.tolist()) | set(pc.tolist()):
        G = gb[gc == c]; idx = np.flatnonzero(pc == c); idx = idx[np.argsort(-ps[idx], kind="stable")]
        P = pb[idx]; I = iou_m(P, G)
        tps = np.zeros((len(idx), len(THR)), bool)
        for k, t in enumerate(THR):
            used = np.zeros(len(G), bool)
            for j in range(len(idx)):
                if not len(G): break
                cand = np.where(~used, I[j], -1)
                g = int(cand.argmax())
                if cand[g] >= t: used[g] = True; tps[j, k] = True
        out[c] = (ps[idx], tps, len(G))
    return out

def ap_from(scores, tps, ngt):
    if ngt == 0: return None
    if not len(scores): return np.zeros(len(THR))
    o = np.argsort(-scores, kind="stable"); tps = tps[o]
    res = []
    for k in range(len(THR)):
        tp = np.cumsum(tps[:, k]); fp = np.cumsum(~tps[:, k])
        rec = tp / ngt; prec = tp / np.maximum(tp + fp, 1e-9)
        prec = np.maximum.accumulate(prec[::-1])[::-1]
        rs = np.linspace(0, 1, 101); q = np.zeros(101)
        ii = np.searchsorted(rec, rs, side="left")
        for r_i, pi in enumerate(ii):
            if pi < len(prec): q[r_i] = prec[pi]
        res.append(q.mean())
    return np.array(res)

def score(per_img, sel=None):
    sel = range(len(per_img)) if sel is None else sel
    acc = {}
    for i in sel:
        for c, (s, t, n) in per_img[i].items():
            a = acc.setdefault(c, [[], [], 0]); a[0].append(s); a[1].append(t); a[2] += n
    aps = {}
    for c, (s, t, n) in acc.items():
        if n == 0: continue
        aps[CLASSES[c]] = ap_from(np.concatenate(s), np.concatenate(t), n)
    if not aps: return {}
    A = np.stack(list(aps.values()))
    return dict(mAP50=float(A[:, 0].mean()), mAP50_95=float(A.mean()), per_class_ap50={k: round(float(v[0]), 4) for k, v in aps.items()},
                per_class_ap5095={k: round(float(v.mean()), 4) for k, v in aps.items()}, per_class_gt={CLASSES[c]: int(a[2]) for c, a in acc.items() if a[2]})

def predict(m, files):
    nm = {i: CLASSES.index(n) for i, n in m.names.items()}
    preds = []
    for f in files:
        r = m.predict(f, imgsz=960, conf=0.001, iou=0.7, device=0, verbose=False)[0]
        preds.append(dict(b=r.boxes.xyxy.cpu().numpy().astype(float).tolist(), c=[nm[int(c)] for c in r.boxes.cls.cpu().numpy()],
                          s=r.boxes.conf.cpu().numpy().astype(float).tolist()))
    return preds

def main():
    res = {"ultralytics_val": {}, "own": {}, "bootstrap": {}}
    allsets = dict(SETS)
    raw = sorted(glob.glob(OUT + r"\raw19\holdout_same\images\*.jpg"))
    # A) ultralytics val on copies
    for sname, sub in SETS.items():
        dst = OUT + rf"\valdata\{sname}"
        if not os.path.exists(dst + r"\labels"):
            os.makedirs(dst + r"\images"); os.makedirs(dst + r"\labels")
            for f in files_of(sub):
                shutil.copy2(f, dst + r"\images"); 
                if os.path.exists(lab_of(f)): shutil.copy2(lab_of(f), dst + r"\labels")
    dst = OUT + r"\valdata\holdout_1119_real_RAWFRAMES"
    if not os.path.exists(dst + r"\labels"):
        os.makedirs(dst + r"\images"); os.makedirs(dst + r"\labels")
        for f in raw:
            shutil.copy2(f, dst + r"\images"); shutil.copy2(D + r"\real19\holdout\labels\\" + os.path.basename(f)[:-4] + ".txt", dst + r"\labels")
    names = ["holdout_1st", "holdout_2nd", "vtest_isaac", "holdout_1119_real", "holdout_1119_isaac_twin", "holdout_1119_real_RAWFRAMES"]
    for sname in names:
        y = OUT + rf"\valdata\{sname}.yaml"
        yaml.safe_dump(dict(path=OUT + r"\valdata", train=f"{sname}/images", val=f"{sname}/images", names=dict(enumerate(CLASSES))), open(y, "w"))
        for tag, w in MODELS.items():
            if tag == "v2.1" and "1119" in sname: continue
            m = YOLO(w)
            mt = m.val(data=y, split="val", imgsz=960, batch=8, conf=0.001, iou=0.7, device=0, plots=False, verbose=False, project=OUT + r"\valruns", name=f"{tag}_{sname}", exist_ok=True)
            pc = {CLASSES[int(c)]: round(float(mt.box.maps[int(c)]), 4) for c in mt.ap_class_index}
            pc50 = {CLASSES[int(c)]: round(float(mt.box.ap50[i]), 4) for i, c in enumerate(mt.ap_class_index)}
            res["ultralytics_val"].setdefault(tag, {})[sname] = dict(mAP50=round(float(mt.box.map50), 4), mAP50_95=round(float(mt.box.map), 4), per_class_ap50=pc50, per_class_ap5095=pc)
            print("VAL", tag, sname, res["ultralytics_val"][tag][sname], flush=True)
    # B) own matcher
    preds = {}
    for tag, w in MODELS.items():
        m = YOLO(w)
        for sname, sub in list(SETS.items()) + [("holdout_1119_real_RAWFRAMES", None)]:
            fs = files_of(sub) if sub else raw
            preds[(tag, sname)] = (fs, predict(m, fs))
    json.dump({f"{t}|{s}": dict(files=[os.path.basename(f) for f in v[0]], preds=v[1]) for (t, s), v in preds.items()}, open(OUT + r"\preds_conf0001.json", "w"))
    leak = json.load(open(OUT + r"\leak.json"))
    near = {r["img"] for r in leak["temporal"]["real19/holdout"]["closest"]}
    per_img_cache = {}
    for (tag, sname), (fs, P) in preds.items():
        labs = [D + r"\real19\holdout\labels\\" + os.path.basename(f)[:-4] + ".txt" for f in fs] if sname.endswith("RAW") or sname.endswith("RAWFRAMES") else [lab_of(f) for f in fs]
        per = []
        for f, l, p in zip(fs, labs, P):
            gc, gb = gt(f, l)
            per.append(per_image_match(gc, gb, np.array(p["c"], int), np.array(p["b"], float).reshape(-1, 4), np.array(p["s"], float)))
        per_img_cache[(tag, sname)] = (fs, per)
        r = score(per); res["own"].setdefault(tag, {})[sname] = r
        print("OWN", tag, sname, {k: r.get(k) for k in ("mAP50", "mAP50_95", "per_class_ap50")}, flush=True)
    # 1119 subsets: by scenario and excluding frames within 3 s of a train frame (scenario boundary)
    tl = json.load(open(OUT + r"\leak.json"))["temporal"]
    for sname in ("holdout_1119_real", "holdout_1119_isaac_twin", "holdout_1119_real_RAWFRAMES"):
        fs, per = per_img_cache[("v3", sname)]
        stamps = np.array([int(os.path.basename(f)[:-4].split("_")[1]) for f in fs])
        sub = {}
        for scn in ("S06", "S07"):
            sub[scn] = score(per, [i for i, f in enumerate(fs) if os.path.basename(f).startswith(scn)])
        # frames > 3 s from any train frame: S06 first 3 s follow S05 end; S07 end is 1.8 s before S08 start
        s05_end, s08_start = 1795072563312843018, 1795072591172088135
        far = [i for i, s in enumerate(stamps) if s - s05_end > 3e9 and s08_start - s > 3e9]
        sub["far_from_train_gt3s"] = score(per, far); sub["far_from_train_gt3s"]["images"] = len(far)
        res["own"]["v3"][sname + "_subsets"] = {k: {kk: v.get(kk) for kk in ("mAP50", "mAP50_95")} | ({"images": v["images"]} if "images" in v else {}) for k, v in sub.items()}
        print("SUB", sname, res["own"]["v3"][sname + "_subsets"], flush=True)
    # C) bootstrap v3 - v2.1 per class on the older sets (image resampling, 1000 draws)
    rng = np.random.default_rng(0)
    for sname in ("holdout_1st", "holdout_2nd", "vtest_isaac"):
        fs, p2 = per_img_cache[("v2.1", sname)]; _, p3 = per_img_cache[("v3", sname)]
        n = len(fs); base2, base3 = score(p2), score(p3)
        cls = list(base3["per_class_ap50"].keys())
        draws = {c: [] for c in cls}; dm = []
        for _ in range(1000):
            sel = rng.integers(0, n, n)
            a, b = score(p2, sel), score(p3, sel)
            for c in cls:
                if c in a.get("per_class_ap50", {}) and c in b.get("per_class_ap50", {}):
                    draws[c].append((b["per_class_ap50"][c] - a["per_class_ap50"][c], b["per_class_ap5095"][c] - a["per_class_ap5095"][c]))
            dm.append((b["mAP50"] - a["mAP50"], b["mAP50_95"] - a["mAP50_95"]))
        out = {}
        for c in cls:
            d = np.array(draws[c])
            out[c] = dict(gt=base3["per_class_gt"][c], v21_ap50=base2["per_class_ap50"][c], v3_ap50=base3["per_class_ap50"][c],
                          d_ap50=round(base3["per_class_ap50"][c] - base2["per_class_ap50"][c], 4), ci95_ap50=[round(float(x), 4) for x in np.percentile(d[:, 0], [2.5, 97.5])],
                          v21_ap5095=base2["per_class_ap5095"][c], v3_ap5095=base3["per_class_ap5095"][c],
                          d_ap5095=round(base3["per_class_ap5095"][c] - base2["per_class_ap5095"][c], 4), ci95_ap5095=[round(float(x), 4) for x in np.percentile(d[:, 1], [2.5, 97.5])])
        dm = np.array(dm)
        out["_mean"] = dict(d_map50=round(base3["mAP50"] - base2["mAP50"], 4), ci95_map50=[round(float(x), 4) for x in np.percentile(dm[:, 0], [2.5, 97.5])],
                            d_map5095=round(base3["mAP50_95"] - base2["mAP50_95"], 4), ci95_map5095=[round(float(x), 4) for x in np.percentile(dm[:, 1], [2.5, 97.5])])
        res["bootstrap"][sname] = out
        print("BOOT", sname, json.dumps(out), flush=True)
    json.dump(res, open(OUT + r"\eval_independent.json", "w"), indent=1)

if __name__ == "__main__":
    main()
