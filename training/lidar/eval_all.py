"""One evaluation on the original holdout (never used for training or early stopping), plus the Isaac-only vtest.
Compares on the same frames: the team pipeline as it is (clusters, no learning), model A (team clusters + classifier)
and model B (detector). Matching rules are the team evaluator's (observable = >= 3 points in the GT box; a cluster
matches when it holds >= 60 % of the box points and >= 50 % of its own points are in the box)."""
import json
import sys
from collections import defaultdict

import numpy as np
import torch

import det_lib as D
import lcommon as L
import train_cls as A

P = L.ROOT / "data" / "prep"
OUT = L.ROOT / "results"
SCEN = {"cap01a": "S1a 차량", "cap01b": "S1b 소품", "cap02": "S2 사람", "s10_": "S4 차량 방향", "cap07": "S7 트럭 횡단", "s11_": "Isaac 다양화", "s99_": "Isaac 다양화"}
SKIP = set()  # '<sub>/<stem>' frames left out (eval_v2.py: fused-object Isaac frames)
SCORE = 0.3  # detector operating point for counts (AP uses every score)


def scen(name):
    return next((v for k, v in SCEN.items() if name.startswith(k)), "기타")


def cls_inputs(world, cluster, n, sensor):
    xs, gs = [], []
    for i in range(n):
        w = world[cluster == i].astype(np.float32)
        if len(w) > A.KEEP:
            w = w[np.random.default_rng(i).choice(len(w), A.KEEP, replace=False)]
        r = float(np.hypot(*(w[:, :2].mean(0) - sensor[:2])))
        w = w - np.r_[w[:, :2].mean(0), 0.0]
        p = w[np.resize(np.arange(len(w)), A.NPTS)]
        size = w.max(0) - w.min(0)
        xs.append(p)
        gs.append([size[0], size[1], size[2], np.log1p(len(w)), r / 50.0])
    return torch.tensor(np.stack(xs)), torch.tensor(np.array(gs, np.float32))


def drop_on_ignore(d, boxes, ign, margin=0.5):
    """Detections on parked background objects or unobservable GT have no right answer, so they are not counted
    (training masks the same areas; the team count skips clusters there too). Never drops one within 1 m of a GT box."""
    if not len(d) or not len(ign):
        return d
    inside = np.zeros(len(d), bool)
    for cx, cy, _, l, w, _, yaw in ign:
        c, s = np.cos(yaw), np.sin(yaw)
        u, v = (d[:, 2] - cx) * c + (d[:, 3] - cy) * s, -(d[:, 2] - cx) * s + (d[:, 3] - cy) * c
        inside |= (np.abs(u) <= l / 2 + margin) & (np.abs(v) <= w / 2 + margin)
    if len(boxes):
        inside &= np.hypot(d[:, 2, None] - boxes[None, :, 0], d[:, 3, None] - boxes[None, :, 1]).min(1) > 1.0
    return d[~inside]


def run(split_dirs, cls_model, det_model, dev):
    rows = []  # one per observable GT object
    frames = []  # one per frame
    dets, gts = [], []
    for sub in split_dirs:
        for f in sorted((P / sub).glob("*.npz")):
            if f"{sub}/{f.stem}" in SKIP:
                continue
            z = np.load(f)
            world, cluster, lab, s = z["points"].astype(np.float64), z["cluster"], z["cluster_label"], z["sensor"]
            n = len(lab)
            pred = np.full(n, L.BG)
            if n:
                x, g = cls_inputs(world, cluster, n, s)
                with torch.no_grad():
                    pred = cls_model(x.to(dev), g.to(dev)).argmax(1).cpu().numpy()
            pts, boxes, bcls, ign = D.load_frame(f)
            with torch.no_grad():
                d0 = D.decode(det_model(D.rasterize([pts], dev)), 0.05)[0]
            d = drop_on_ignore(d0, boxes, ign)
            dets.append(d)
            gts.append((boxes, bcls))
            sc = scen(f.stem)
            # team clusters: background candidates and what the classifier keeps of them
            frames.append(dict(scen=sc, clusters=n, bg_clusters=int((lab == L.BG).sum()), bg_kept=int(((lab == L.BG) & (pred != L.BG)).sum()),
                               det=int((d[:, 1] >= SCORE).sum()), det_on_ignore=int((d0[:, 1] >= SCORE).sum() - (d[:, 1] >= SCORE).sum())))
            # detector false positives at the operating point
            used = np.zeros(len(boxes), bool)
            fp = 0
            for r in d[d[:, 1] >= SCORE]:
                if len(boxes):
                    dd = np.hypot(boxes[:, 0] - r[2], boxes[:, 1] - r[3])
                    dd[used] = 1e9
                    j = int(dd.argmin())
                    if dd[j] <= 1.0:
                        used[j] = True
                        continue
                fp += 1
            frames[-1]["det_fp"] = fp
            ctr = s[:2].astype(np.float64)
            for gi, (c, cor) in enumerate(zip(z["gt_cls"], z["gt_corners"])):
                cor = cor.astype(np.float64)
                inb = L.inside_box(world, cor)
                if inb.sum() < 3:
                    continue
                gb = D.box_params(cor)
                gb[:2] -= ctr
                row = dict(scen=sc, cls=L.CLASSES[c], range=float(np.hypot(gb[0], gb[1])))
                ids = cluster[inb]
                ids = ids[ids >= 0]
                team_ok = False
                if len(ids):
                    v, cnt = np.unique(ids, return_counts=True)
                    best = int(v[cnt.argmax()])
                    rec, pur = cnt.max() / inb.sum(), cnt.max() / (cluster == best).sum()
                    team_ok = bool(rec >= 0.6 and pur >= 0.5)
                    if team_ok:
                        cw = world[cluster == best]
                        mn, mx = cw.min(0), cw.max(0)
                        tb = np.r_[(mn + mx) / 2, mx - mn, 0.0]
                        tb[:2] -= ctr
                        row.update(team_iou=D.iou3d(tb, gb), team_err=float(np.hypot(*(tb[:2] - gb[:2]))), cls_pred=L.CLASSES[pred[best]] if pred[best] < L.BG else "background")
                row["team_matched"] = team_ok
                # detector: nearest same-class detection within 1 m at the operating point
                dd = d[(d[:, 1] >= SCORE) & (d[:, 0] == c)]
                if len(dd):
                    j = int(np.hypot(dd[:, 2] - gb[0], dd[:, 3] - gb[1]).argmin())
                    e = float(np.hypot(dd[j, 2] - gb[0], dd[j, 3] - gb[1]))
                    if e <= 1.0:
                        row.update(det_found=True, det_err=e, det_iou=D.iou3d(dd[j, 2:9], gb))
                row.setdefault("det_found", False)
                rows.append(row)
    return rows, frames, dets, gts


def summarize(rows, frames, dets, gts):
    def part(rs, fs, ds=None, gs=None):
        m = [r for r in rs if r["team_matched"]]
        out = dict(objects=len(rs), frames=len(fs),
                   team_match=round(len(m) / max(len(rs), 1), 3),
                   team_iou50=round(sum(r["team_iou"] >= 0.5 for r in m) / max(len(rs), 1), 3),
                   team_err_med=round(float(np.median([r["team_err"] for r in m])), 2) if m else None,
                   team_bg_per_frame=round(float(np.mean([f["bg_clusters"] for f in fs])), 1),
                   A_class_ok=round(sum(r.get("cls_pred") == r["cls"] for r in m) / max(len(rs), 1), 3),
                   A_dropped_as_bg=round(sum(r.get("cls_pred") == "background" for r in m) / max(len(m), 1), 3),
                   A_bg_left_per_frame=round(float(np.mean([f["bg_kept"] for f in fs])), 2),
                   B_found=round(sum(r["det_found"] for r in rs) / max(len(rs), 1), 3),
                   B_iou50=round(sum(r.get("det_iou", 0) >= 0.5 for r in rs) / max(len(rs), 1), 3),
                   B_err_med=round(float(np.median([r["det_err"] for r in rs if r["det_found"]])), 2) if any(r["det_found"] for r in rs) else None,
                   B_fp_per_frame=round(float(np.mean([f["det_fp"] for f in fs])), 2),
                   B_on_ignore_per_frame=round(float(np.mean([f["det_on_ignore"] for f in fs])), 2))
        if ds is not None:
            aps = D.match_ap(ds, gs, 1.0)
            aps2 = D.match_ap(ds, gs, 2.0)
            out.update(B_mAP_1m=round(float(np.mean(list(aps.values()))), 3), B_mAP_2m=round(float(np.mean(list(aps2.values()))), 3),
                       B_ap_1m={k: round(v, 3) for k, v in aps.items()})
        return out
    res = dict(all=part(rows, frames, dets, gts))
    for sc in sorted({r["scen"] for r in rows}):
        idx = [i for i, f in enumerate(frames) if f["scen"] == sc]
        res[sc] = part([r for r in rows if r["scen"] == sc], [frames[i] for i in idx], [dets[i] for i in idx], [gts[i] for i in idx])
    per = defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        p = per[r["cls"]]
        p[0] += 1
        p[1] += r["team_matched"]
        p[2] += r.get("cls_pred") == r["cls"]
        p[3] += r["det_found"]
    res["per_class"] = {k: dict(objects=v[0], team_match=round(v[1] / v[0], 3), A_class_ok=round(v[2] / v[0], 3), B_found=round(v[3] / v[0], 3)) for k, v in sorted(per.items())}
    return res


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ca = torch.load(L.ROOT / "runs" / "cls" / "best.pt", map_location=dev)
    cm = A.PointNet().to(dev)
    cm.load_state_dict(ca["model"])
    cm.eval()
    cb = torch.load(L.ROOT / "runs" / "det" / "best.pt", map_location=dev)
    dm = D.Det().to(dev)
    dm.load_state_dict(cb["model"])
    dm.eval()
    OUT.mkdir(exist_ok=True)
    report = {}
    for name, dirs in (("holdout", ["real/holdout"]), ("vtest", ["synth_v/vtest"])):
        if not all((P / d).exists() for d in dirs):
            continue
        rows, frames, dets, gts = run(dirs, cm, dm, dev)
        report[name] = summarize(rows, frames, dets, gts)
        json.dump(rows, open(OUT / f"{name}_rows.json", "w", encoding="utf-8"), ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        print(name, json.dumps(report[name]["all"], ensure_ascii=False), flush=True)
    json.dump(report, open(OUT / "eval.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("EVAL_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
