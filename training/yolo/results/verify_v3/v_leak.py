"""Leakage audit (read-only): path overlap, scenario prefixes, temporal distance (all 11/19 scenarios are one
continuous recording, so bag stamps are comparable), nearest-train-frame pixel distance."""
import glob, json, os, sys
import numpy as np, cv2
# paths: folders of this repository unless set in the environment (see README)
_YOLO_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
ROOT = _YOLO_DIR; D = ROOT + r"\dataset"; OUT = ROOT + r"\results\verify_v3"
rd = lambda f: [l for l in open(f, encoding="utf-8").read().split("\n") if l.strip()]
train = rd(D + r"\train_v3.txt"); tune = rd(D + r"\tune_v3.txt"); hold = rd(D + r"\holdout_v3.txt")
ut = sorted(set(train))
res = {"train_lines": len(train), "train_unique": len(ut), "tune": len(tune), "holdout": len(hold)}
norm = lambda p: os.path.normcase(os.path.abspath(p))
nt = {norm(p) for p in ut}
evalsets = {s: sorted(glob.glob(D + "\\" + s.replace("/", "\\") + r"\images\*.jpg")) for s in
            ["real_v2/holdout", "real_b2/holdout", "synth2_v/vtest", "real19/holdout", "isaac19/holdout_sim", "real19/tune", "real_v2/tune", "real_b2/tune"]}
res["path_overlap"] = {s: len({norm(p) for p in L} & nt) for s, L in evalsets.items()}
res["path_overlap_tune_holdout"] = len({norm(p) for p in tune} & {norm(p) for p in hold})
# by basename (a copy of the same frame in another folder)
bt = {}
for p in ut: bt.setdefault(os.path.basename(p), []).append(p)
res["basename_overlap"] = {s: sum(os.path.basename(p) in bt for p in L) for s, L in evalsets.items()}
# real19/isaac19 scenarios present in train
sc = {}
for p in ut:
    sub = p.replace("\\", "/").split("/dataset/")[1].split("/images/")[0]
    sc.setdefault(sub, set()).add(os.path.basename(p).split("_")[0])
res["train_subsets"] = {k: sorted(v) if len(v) < 15 else len(v) for k, v in sc.items()}
res["train_counts_by_subset"] = {}
for p in train:
    sub = p.replace("\\", "/").split("/dataset/")[1].split("/images/")[0]
    res["train_counts_by_subset"][sub] = res["train_counts_by_subset"].get(sub, 0) + 1
# temporal distance of each 11/19 eval frame to the nearest train frame (real or isaac twin)
trs = {}
for p in ut:
    b = os.path.basename(p)[:-4]
    if b[0] == "S" and "_" in b and b[1:3].isdigit():
        kind = "real" if "real19" in p else "isaac"
        trs.setdefault(kind, []).append((int(b.split("_")[1]), p))
for k in trs: trs[k].sort()
tarr = {k: np.array([s for s, _ in v]) for k, v in trs.items()}
temporal = {}
for s in ["real19/holdout", "isaac19/holdout_sim", "real19/tune"]:
    rows = []
    for p in evalsets[s]:
        b = os.path.basename(p)[:-4]; st = int(b.split("_")[1])
        r = {"img": os.path.basename(p)}
        for k in tarr:
            i = np.argmin(np.abs(tarr[k] - st)); r["dt_" + k] = abs(int(tarr[k][i]) - st) / 1e9; r["nn_" + k] = os.path.basename(trs[k][i][1])
        rows.append(r)
    dts = np.array([min(r["dt_real"], r["dt_isaac"]) for r in rows])
    temporal[s] = dict(n=len(rows), min_dt_s=float(dts.min()), n_within_0p5s=int((dts < 0.5).sum()), n_within_1s=int((dts < 1).sum()),
                       n_within_2s=int((dts < 2).sum()), n_within_3s=int((dts < 3).sum()), closest=sorted(rows, key=lambda r: min(r["dt_real"], r["dt_isaac"]))[:6])
res["temporal"] = temporal
# pixel near-duplicates: 96x54 grey thumbnails, mean abs diff to the nearest train image of the same family
def thumb(p):
    im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    return cv2.resize(im, (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
fam = {"real19": [p for p in ut if "real19" in p], "isaac19": [p for p in ut if "isaac19" in p],
       "real_b2": [p for p in ut if "real_b2" in p], "real_v2": [p for p in ut if "real_v2" in p]}
T = {k: np.stack([thumb(p) for p in v]) for k, v in fam.items()}
pairs = {"real19/holdout": "real19", "real19/tune": "real19", "isaac19/holdout_sim": "isaac19", "real_b2/holdout": "real_b2",
         "real_b2/tune": "real_b2", "real_v2/holdout": "real_v2", "real_v2/tune": "real_v2"}
pix = {}
for s, f in pairs.items():
    E = np.stack([thumb(p) for p in evalsets[s]])
    d = np.abs(E[:, None, :] - T[f][None, :, :]).mean(2)  # (n_eval, n_train)
    nn = d.argmin(1); dm = d.min(1)
    # reference: distance between consecutive eval frames (same scene, short time apart)
    cons = np.abs(E[1:] - E[:-1]).mean(1)
    pix[s] = dict(n=len(E), nn_mad_min=float(dm.min()), nn_mad_p10=float(np.percentile(dm, 10)), nn_mad_median=float(np.median(dm)),
                  consecutive_eval_mad_median=float(np.median(cons)), n_nn_below_consecutive_median=int((dm < np.median(cons)).sum()),
                  closest=[(os.path.basename(evalsets[s][i]), os.path.basename(fam[f][nn[i]]), round(float(dm[i]), 2)) for i in np.argsort(dm)[:5]])
    print(s, pix[s], flush=True)
res["pixel_nn"] = pix
json.dump(res, open(OUT + r"\leak.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ("pixel_nn",)}, indent=1)[:6000])
