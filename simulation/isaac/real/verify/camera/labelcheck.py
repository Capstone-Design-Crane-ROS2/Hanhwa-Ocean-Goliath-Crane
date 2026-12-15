"""Sanity check of labels_isaac.json (per-frame Isaac person boxes [pid,x1,y1,x2,y2,visible_px,frac]).

  python labelcheck.py stats    -> out/labelcheck.json: label boxes vs YOLO boxes on the Isaac image (dets/Sxx.json)
  python labelcheck.py overlay  -> sheets/labels_overlay.jpg: ~30 sampled Isaac frames with the label boxes drawn
                                   (green frac >= 0.5, orange 0.1-0.5, red < 0.1), YOLO Isaac boxes thin white
"""
import sys, os, json, glob
sys.dont_write_bytecode = True
import numpy as np
import cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vc  # noqa
SCN = ["S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08", "S09"]


def labels(S):
    d, b, od, idir = vc.scen_info(S)
    p = os.path.join(os.path.dirname(idir), "labels_isaac.json")
    J = json.load(open(p, encoding="utf-8"))
    return {int(k): v for k, v in J["frames"].items()}


def stats():
    out = {}
    for S in SCN:
        L = labels(S); D = vc.load_dets(S)
        if D is None: continue
        e = {"det_frames": 0, "frames_with_labels": 0, "labels": 0, "labels_vis": 0, "labels_vis_matched50": 0, "labels_vis_matched30": 0,
             "yolo": 0, "yolo_matched_label50": 0, "yolo_matched_label30": 0, "occluded_labels_lt0.1": 0, "occluded_labels_matched30": 0,
             "iou": [], "dx": [], "dy_bottom": [], "unmatched_vis": [], "unlabelled_yolo": []}
        for k in sorted(D):
            f = D[k]; e["det_frames"] += 1
            lab = L.get(f["stamp"])
            if lab is None: continue
            e["frames_with_labels"] += 1
            Y = [d for d in f["i"] if d[4] >= 0.4]
            LB = [[l[1], l[2], l[3], l[4], l[0], l[5], l[6]] for l in lab]
            e["labels"] += len(LB); e["yolo"] += len(Y)
            vis = [l for l in LB if l[6] >= 0.5 and (l[3] - l[1]) >= 40]
            e["labels_vis"] += len(vis)
            m50 = vc.match(vis, Y, 0.5); m30 = vc.match(vis, Y, 0.3)
            e["labels_vis_matched50"] += len(m50); e["labels_vis_matched30"] += len(m30)
            for p, q, v in m30:
                e["iou"].append(v); e["dx"].append((q[0] + q[2] - p[0] - p[2]) / 2); e["dy_bottom"].append(q[3] - p[3])
            ms = {tuple(p[:4]) for p, q, v in m30}
            for l in vis:
                if tuple(l[:4]) not in ms: e["unmatched_vis"].append((round(f["t"], 1), l[4], [int(x) for x in l[:4]], l[6]))
            ya = vc.match(Y, LB, 0.5); yb = vc.match(Y, LB, 0.3)
            e["yolo_matched_label50"] += len(ya); e["yolo_matched_label30"] += len(yb)
            mt = {tuple(p[:4]) for p, q, v in yb}
            for y in Y:
                if tuple(y[:4]) not in mt: e["unlabelled_yolo"].append((round(f["t"], 1), [int(x) for x in y[:4]], round(y[4], 2)))
            occ = [l for l in LB if l[6] < 0.1]
            e["occluded_labels_lt0.1"] += len(occ)
            e["occluded_labels_matched30"] += len(vc.match(occ, Y, 0.3))
        r = lambda a, b: round(a / b, 3) if b else None
        res = {k: e[k] for k in ("det_frames", "frames_with_labels", "labels", "labels_vis", "yolo", "occluded_labels_lt0.1", "occluded_labels_matched30")}
        res.update({"label_recall_vis50": r(e["labels_vis_matched50"], e["labels_vis"]), "label_recall_vis30": r(e["labels_vis_matched30"], e["labels_vis"]),
                    "yolo_covered_by_label50": r(e["yolo_matched_label50"], e["yolo"]), "yolo_covered_by_label30": r(e["yolo_matched_label30"], e["yolo"]),
                    "iou_median": round(float(np.median(e["iou"])), 3) if e["iou"] else None,
                    "dx_median": round(float(np.median(e["dx"])), 1) if e["dx"] else None,
                    "dy_bottom_median": round(float(np.median(e["dy_bottom"])), 1) if e["dy_bottom"] else None,
                    "n_unmatched_vis": len(e["unmatched_vis"]), "unmatched_vis_sample": e["unmatched_vis"][:12],
                    "n_unlabelled_yolo": len(e["unlabelled_yolo"]), "unlabelled_yolo_sample": e["unlabelled_yolo"][:12]})
        out[S] = res
        print(S, json.dumps({k: v for k, v in res.items() if "sample" not in k}))
    json.dump(out, open(os.path.join(vc.OUTD, "labelcheck.json"), "w"), indent=1)


def overlay(per=4):
    tiles = []
    for S in SCN:
        L = labels(S)
        d, b, od, idir = vc.scen_info(S)
        import csv
        ts = [float(r["t_from_recording_start_s"]) for r in csv.DictReader(open(os.path.join(od, "timestamps_color.csv"), encoding="utf-8"))]
        want = list(np.linspace(ts[0] + 2, ts[-1] - 2, per))
        D = vc.load_dets(S) or {}
        for k, st, t, o, i in vc.iter_pairs(S, every=True):
            if not want or t < want[0] - 0.02: continue
            want.pop(0)
            im = i[..., ::-1].copy()
            f = D.get(k)
            if f:
                for y in f["i"]:
                    if y[4] >= 0.4: cv2.rectangle(im, (int(y[0]), int(y[1])), (int(y[2]), int(y[3])), (255, 255, 255), 1)
            for l in L.get(st, []):
                col = (0, 220, 0) if l[6] >= 0.5 else ((0, 165, 255) if l[6] >= 0.1 else (0, 0, 255))
                cv2.rectangle(im, (l[1], l[2]), (l[3], l[4]), col, 2)
                cv2.putText(im, f"{l[0]} {l[6]:.2f}", (l[1], max(12, l[2] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
            cv2.putText(im, f"{S} {t:.1f}s", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            tiles.append(cv2.resize(im, (640, 360), interpolation=cv2.INTER_AREA))
            if not want: break
    while len(tiles) % 3: tiles.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate(tiles[j:j + 3], 1) for j in range(0, len(tiles), 3)]
    cv2.imwrite(os.path.join(vc.SHD, "labels_overlay.jpg"), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("overlay", len(tiles))


if __name__ == "__main__":
    for w in sys.argv[1:]:
        {"stats": stats, "overlay": overlay}[w]()
