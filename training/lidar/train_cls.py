"""Model A: classify every cluster the team pipeline produces as one of the 22 classes or background (PointNet).
Data = the YOLO recipe: original train frames x8 + Isaac synth + Isaac varied. Early stopping on original tune frames
only; the original holdout is evaluated once at the end (eval_cls.py). Augmentation: random yaw about the cluster centre,
scale 0.95-1.05, jitter, point dropout (the LiDAR counterpart of YOLO's flips, scale and colour jitter)."""
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import lcommon as L
# paths: folders of this repository unless set in the environment (see README)
_YOLO_DIR = os.environ.get("CAPSTONE_YOLO", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "training", "yolo")))

P = L.ROOT / "data" / "prep"
CACHE = L.ROOT / os.environ.get("CACHE_DIR", "data/cls_cache")
OUT = L.ROOT / os.environ.get("OUT_DIR", "runs/cls")
NPTS, KEEP = 128, 256
NC = L.BG + 1
REAL_REPEAT = 8
SOURCES = {"train": ["real/train", "synth/train", "synth_v/train"], "tune": ["real/tune"], "holdout": ["real/holdout"]}
V2 = os.environ.get("V2") == "1"  # 2026-11-25: distractors labelled (large_vehicle), S7 whole-bag holdout, 2nd sensor release added
if V2:
    SOURCES = {"train": ["real_v2/train", "b2/train", "synth2/train", "synth2_v/train"], "tune": ["real_v2/tune", "b2/tune"],
               "holdout": ["real_v2/holdout", "b2/holdout"]}
EXCLUDE = set(open(os.path.join(_YOLO_DIR, "dataset", "exclude_v2.txt"), encoding="utf-8").read().splitlines()) if V2 else set()  # fused-object frames
REPEAT = {"real/train": REAL_REPEAT, "real_v2/train": REAL_REPEAT, "b2/train": 4}  # few real frames count several times


def clusters_of(f):
    z = np.load(f)
    pts, cl, lab, s = z["points"], z["cluster"], z["cluster_label"], z["sensor"]
    out = []
    for i, y in enumerate(lab):
        if y == L.IGNORE:
            continue
        w = pts[cl == i].astype(np.float32)
        if len(w) > KEEP:
            w = w[np.random.default_rng(i).choice(len(w), KEEP, replace=False)]
        out.append((w, int(y), float(np.hypot(*(w[:, :2].mean(0) - s[:2])))))
    return out


def build(split):
    """One cache file per split: points padded to KEEP, count, label, range, source name."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{split}.npz"
    if path.exists():
        return dict(np.load(path))
    X, N, Y, R, S = [], [], [], [], []
    for src in SOURCES[split]:
        fl = [f for f in sorted((P / src).glob("*.npz")) if f"{src}/{f.stem}" not in EXCLUDE]
        if os.environ.get("LIMIT"):  # smoke test only
            fl = fl[:int(os.environ["LIMIT"])]
        for f in fl:
            for w, y, r in clusters_of(f):
                pad = np.zeros((KEEP, 3), np.float16)
                pad[:len(w)] = w - np.r_[w[:, :2].mean(0), 0.0]  # centred in x, y; z stays height above ground
                X.append(pad); N.append(len(w)); Y.append(y); R.append(r); S.append(src)
    d = dict(x=np.stack(X), n=np.array(N, np.int16), y=np.array(Y, np.int16), r=np.array(R, np.float32), src=np.array(S))
    np.savez(path, **d)
    return d


def sample(d, idx, train):
    """(B, NPTS, 3) points and (B, 5) global features; augmentation only when training."""
    xs, gs = [], []
    for i in idx:
        n = int(d["n"][i])
        w = d["x"][i, :n].astype(np.float32)
        if train:
            a = random.uniform(-np.pi, np.pi)
            c, s_ = np.cos(a), np.sin(a)
            w = w @ np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]], np.float32).T * random.uniform(0.95, 1.05)
            w = w + np.random.normal(0, 0.02, w.shape).astype(np.float32)
            if n > 8 and random.random() < 0.5:
                keep = np.random.rand(n) > random.uniform(0, 0.3)
                if keep.sum() >= 3:  # never drop a small cluster to nothing
                    w = w[keep]
        k = len(w)
        pick = np.random.choice(k, NPTS, replace=k < NPTS) if train else np.resize(np.arange(k), NPTS)
        p = w[pick]
        size = w.max(0) - w.min(0)
        xs.append(p)
        gs.append([size[0], size[1], size[2], np.log1p(k), d["r"][i] / 50.0])
    return torch.tensor(np.stack(xs)), torch.tensor(np.array(gs, np.float32))


class PointNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(3, 64, 1), nn.BatchNorm1d(64), nn.ReLU(), nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
                               nn.Conv1d(128, 256, 1), nn.BatchNorm1d(256), nn.ReLU())
        self.h = nn.Sequential(nn.Linear(256 + 5, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, NC))

    def forward(self, x, g):
        return self.h(torch.cat([self.f(x.transpose(1, 2)).max(2).values, g], 1))


@torch.no_grad()
def predict(model, d, dev, bs=1024):
    model.eval()
    out = []
    for i in range(0, len(d["y"]), bs):
        x, g = sample(d, range(i, min(i + bs, len(d["y"]))), False)
        out.append(model(x.to(dev), g.to(dev)).softmax(1).cpu())
    return torch.cat(out).numpy()


def macro_f1(y, p):
    f = []
    for c in np.unique(y):
        tp = ((p == c) & (y == c)).sum()
        f.append(2 * tp / max((p == c).sum() + (y == c).sum(), 1))
    return float(np.mean(f))


def main():
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr, tu = build("train"), build("tune")
    build("holdout")
    rep = np.array([REPEAT.get(s, 1) for s in tr["src"]])
    order = np.repeat(np.arange(len(rep)), rep)
    freq = np.bincount(tr["y"][order], minlength=NC).astype(np.float64)
    weight = torch.tensor((freq.max() / np.maximum(freq, 1)) ** 0.5, dtype=torch.float32, device=dev)
    print("train clusters", len(order), "per class", freq.astype(int).tolist(), "tune", len(tu["y"]), flush=True)
    model = PointNet().to(dev)
    epochs, bs, patience = int(os.environ.get("EPOCHS", 40)), 256, 8
    min_ep = epochs // 2  # OneCycle: let the learning rate come down before early stopping may end the run
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * (len(order) // bs + 1))
    OUT.mkdir(parents=True, exist_ok=True)
    best, best_ep, bad, log = -1.0, -1, 0, []
    for ep in range(epochs):
        model.train()
        np.random.shuffle(order)
        t0, tot = time.time(), 0.0
        for i in range(0, len(order), bs):
            x, g = sample(tr, order[i:i + bs], True)
            y = torch.tensor(tr["y"][order[i:i + bs]].astype(np.int64), device=dev)
            loss = F.cross_entropy(model(x.to(dev), g.to(dev)), y, weight=weight, label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(y)
        p = predict(model, tu, dev).argmax(1)
        f1, acc = macro_f1(tu["y"], p), float((p == tu["y"]).mean())
        log.append(dict(epoch=ep, loss=tot / len(order), tune_macro_f1=f1, tune_acc=acc, sec=time.time() - t0))
        print(json.dumps(log[-1]), flush=True)
        if f1 > best:
            best, best_ep, bad = f1, ep, 0
            torch.save(dict(model=model.state_dict(), classes=L.CLASSES + ["background"], npts=NPTS), OUT / "best.pt")
        else:
            bad += 1
            if bad >= patience and ep + 1 >= min_ep:
                print("early stop", ep, flush=True)
                break
    json.dump(dict(best_tune_macro_f1=best, best_epoch=best_ep, epochs_run=len(log), patience=patience, min_epochs=min_ep, log=log),
              open(OUT / "train_log.json", "w"), indent=1)
    print("CLS_TRAIN_DONE best tune macro F1", best, flush=True)


if __name__ == "__main__":
    main()
