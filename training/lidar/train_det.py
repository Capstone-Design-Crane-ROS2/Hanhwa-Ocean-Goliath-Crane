"""Train model B (det_lib.Det). Data = YOLO recipe: original train frames x8 + Isaac synth + Isaac varied.
Early stopping on the original tune frames only (mean centre-distance AP at 1 m); holdout evaluated once by eval_det.py."""
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import det_lib as D
import lcommon as L
# paths: folders of this repository unless set in the environment (see README)
_YOLO_DIR = os.environ.get("CAPSTONE_YOLO", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "training", "yolo")))

P = L.ROOT / "data" / "prep"
OUT = L.ROOT / os.environ.get("OUT_DIR", "runs/det")
REAL_REPEAT = 8


class Frames(Dataset):
    def __init__(self, files, train):
        self.files, self.train = files, train

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        rng = np.random.default_rng((i * 7919 + int(time.time() * 1000)) % 2**32) if self.train else None
        pts, boxes, cls, ign = D.load_frame(self.files[i])
        if self.train:
            pts, boxes, ign = D.augment(pts, boxes, ign, rng)
        hm, mask, ind, reg, valid = D.targets(boxes, cls, ign)
        return torch.from_numpy(pts), torch.from_numpy(hm), torch.from_numpy(mask), torch.from_numpy(ind), torch.from_numpy(reg), torch.from_numpy(valid)


def collate(b):
    return [x[0] for x in b], *[torch.stack([x[k] for x in b]) for k in range(1, 6)]


EXCLUDE = set(open(os.path.join(_YOLO_DIR, "dataset", "exclude_v2.txt"), encoding="utf-8").read().splitlines()) if os.environ.get("V2") == "1" else set()  # fused-object frames


def files(*subs):
    return [f for s in subs for f in sorted((P / s).glob("*.npz")) if f"{s}/{f.stem}" not in EXCLUDE]


@torch.no_grad()
def evaluate(model, fl, dev, score=0.05):
    model.eval()
    dets, gts = [], []
    for f in fl:
        pts, boxes, cls, _ = D.load_frame(f)
        dets += D.decode(model(D.rasterize([pts], dev)), score)
        gts.append((boxes, cls))
    aps = D.match_ap(dets, gts, 1.0)
    return float(np.mean(list(aps.values()))) if aps else 0.0, aps, dets, gts


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    dev = os.environ.get("DEV", "cuda")
    real = files("real/train")
    train = files("synth/train", "synth_v/train") + real * REAL_REPEAT
    if os.environ.get("V2") == "1":  # 2026-11-25: distractors labelled, S7 whole-bag holdout, 2nd sensor release (x4)
        real = files("real_v2/train")
        train = files("synth2/train", "synth2_v/train") + real * REAL_REPEAT + files("b2/train") * 4
    if os.environ.get("LIMIT"):  # smoke test only
        train = train[:: max(1, len(train) // int(os.environ["LIMIT"]))]
    tune = files("real_v2/tune", "b2/tune") if os.environ.get("V2") == "1" else files("real/tune")
    print("train frames", len(train), "(real", len(real), "x", REAL_REPEAT, ") tune", len(tune), flush=True)
    dl = DataLoader(Frames(train, True), batch_size=8, shuffle=True, num_workers=int(os.environ.get("WORKERS", 6)), collate_fn=collate, persistent_workers=True, drop_last=True)
    model = D.Det().to(dev)
    epochs, patience = int(os.environ.get("EPOCHS", 24)), 5
    min_ep = epochs // 2  # OneCycle: let the learning rate come down before early stopping may end the run
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * len(dl), pct_start=0.2)
    OUT.mkdir(parents=True, exist_ok=True)
    best, best_ep, bad, log = -1.0, -1, 0, []
    for ep in range(epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for it, (pts, hm, mask, ind, reg, valid) in enumerate(dl):
            x = D.rasterize(pts, dev)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                out = model(x)
            loss = D.loss_fn([o.float() for o in out], hm.to(dev), mask.to(dev), ind.to(dev), reg.to(dev), valid.to(dev))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            sched.step()
            tot += loss.item()
            if it % 200 == 0:
                print(f"ep {ep} it {it}/{len(dl)} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
        m, aps, _, _ = evaluate(model, tune, dev)
        log.append(dict(epoch=ep, loss=tot / len(dl), tune_mAP_1m=m, tune_ap=aps, sec=time.time() - t0))
        print(json.dumps(dict(epoch=ep, loss=round(tot / len(dl), 4), tune_mAP_1m=round(m, 4), sec=round(time.time() - t0))), flush=True)
        if m > best:
            best, best_ep, bad = m, ep, 0
            torch.save(dict(model=model.state_dict(), classes=L.CLASSES, range=D.RANGE, cell=D.CELL, zb=D.ZB), OUT / "best.pt")
        else:
            bad += 1
            if bad >= patience and ep + 1 >= min_ep:
                print("early stop", ep, flush=True)
                break
    json.dump(dict(best_tune_mAP_1m=best, best_epoch=best_ep, epochs_run=len(log), patience=patience, min_epochs=min_ep, log=log),
              open(OUT / "train_log.json", "w"), indent=1)
    print("DET_TRAIN_DONE best tune mAP@1m", best, flush=True)


if __name__ == "__main__":
    main()
