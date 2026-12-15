"""One evaluation on the untouched holdout, then YOLO + LiDAR distance check against GT, with overlay pictures."""
import csv
import json
import os
import statistics as st
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from common import CID, CLASSES, HOLDOUT, REAL_IGNORE, ROOT, S7, S7_HOLDOUT_FROM, Bag, bag_dirs, box2d, rb, rig_cam, sl

DEV = os.environ.get("EVAL_DEVICE", "0")
MODE = os.environ.get("MODE", "real_synth")
WEIGHTS = ROOT / "runs" / f"yolo26s_{MODE}" / "weights" / "best.pt"
OUT = ROOT / "results" / MODE
OUT.mkdir(parents=True, exist_ok=True)
ROI_LO, ROI_HI = np.array([-55.0, -35.0, -5.0]), np.array([55.0, 35.0, 15.0])  # team ROI widened: x_min -50 cut the 50 m row
GROUND_Z, GAP, VOX = 0.08, 0.5, 0.2
SHOW = {"cap01a_gallery_vehicles_25m_s01_yaw000_run01": 1, "cap01b_gallery_props_18m_s01_yaw000_run01": 1, S7: 2,
        "cap02_row_sweep_3p_1_50_s06_x007.0m_run01": 1, "cap02_row_sweep_3p_1_50_s17_x030.0m_run01": 1, "s10_yaw_sweep_vehicles_s01_yaw045_run01": 1}


def voxel(p, size=VOX):
    idx = np.floor(p / size).astype(np.int64)
    idx -= idx.min(axis=0)
    ext = idx.max(axis=0) + 1
    key = (idx[:, 0] * ext[1] + idx[:, 1]) * ext[2] + idx[:, 2]
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    return np.column_stack([np.bincount(inv, p[:, i], len(cnt)) for i in range(3)]) / cnt[:, None]


def estimate(box, u, v, z, cloud_eval, sensor_xy):
    """Median of the nearest sizeable depth cluster among the non-ground points inside the detection box."""
    x0, y0, x1, y1 = box
    m = (z > 0.1) & (u >= x0) & (u <= x1) & (v >= y0) & (v <= y1)
    if m.sum() < 2:
        return None
    sel = cloud_eval[m]
    r = np.linalg.norm(sel[:, :2] - sensor_xy, axis=1)
    o = np.argsort(r)
    groups = np.split(o, np.where(np.diff(r[o]) > GAP)[0] + 1)
    # nearest cluster with enough points: thin objects have fewer points than the wall behind them
    need = max(3, 0.1 * len(o))
    g = sel[next((k for k in groups if len(k) >= need), max(groups, key=len))]
    return float(np.median(g[:, 0])), float(np.median(g[:, 1])), float(g[:, 0].min()), len(g)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix, 1e-6)


def main():
    model = YOLO(str(WEIGHTS))
    m = model.val(data=str(ROOT / "dataset" / "data.yaml"), split="test", imgsz=960, batch=4, device=DEV, plots=True, project=str(OUT), name="holdout", exist_ok=True, verbose=False)
    per = {model.names[int(c)]: dict(ap50=round(float(m.box.ap50[i]), 3), ap=round(float(m.box.ap[i]), 3), p=round(float(m.box.p[i]), 3), r=round(float(m.box.r[i]), 3))
           for i, c in enumerate(m.box.ap_class_index)}
    summary = dict(mAP50=round(float(m.box.map50), 3), mAP50_95=round(float(m.box.map), 3), precision=round(float(m.box.mp), 3), recall=round(float(m.box.mr), 3), per_class=per)
    print("HOLDOUT", json.dumps(summary, ensure_ascii=False), flush=True)
    cam = rig_cam()
    regions = REAL_IGNORE
    rows = []
    for bag, d in sorted(bag_dirs().items()):
        if bag not in HOLDOUT and bag != S7:
            continue
        b = Bag(d)
        info = b.scene_info()
        ev = info["eval_frame"]
        boxes = {g["object_id"]: g["box_corners_world"] for g in info["ground_truth"]}
        tf = {t["child"]: t for t in rb.read_tf(bytes(b.c.execute("select data from messages where topic_id=? limit 1", (b.topics["/tf_static"],)).fetchone()[0]))}
        Rs, Ts = sl.quat_to_mat(tf["OS1_A"]["q_xyzw"]), np.array(tf["OS1_A"]["t"])
        gts = [g for g in b.gt() if g["measurement_state"] == "MEASURING"]
        if bag == S7:
            gts = gts[int(len(gts) * S7_HOLDOUT_FROM):][::6]
        else:
            gts = gts[::10]
        want = {g["camera_stamp_ns"]: g for g in gts}
        stamps = {s for g in gts for s in g["lidar_stamps_ns"]}
        scans = {t: p for t, p in b.clouds() if t in stamps}
        shown = 0
        for t, rgb in b.images():
            g = want.get(t)
            if g is None:
                continue
            pts = [scans[s] for s in g["lidar_stamps_ns"] if s in scans]
            if not pts:
                continue
            P = np.concatenate(pts).astype(np.float64)
            P = P[np.isfinite(P).all(1) & (np.abs(P).sum(1) > 0.01)]
            P = voxel(P[((P >= ROI_LO) & (P <= ROI_HI)).all(1)])
            W_ = P @ Rs.T + Ts
            W_ = W_[np.abs(W_[:, 2]) >= GROUND_Z]
            E = np.column_stack((ev["dx"] * (W_[:, 0] - ev["ox"]), ev["sy"] * (W_[:, 1] - ev["oy"])))
            u, v, z = cam.project(W_)
            sxy = np.array([ev["dx"] * (Ts[0] - ev["ox"]), ev["sy"] * (Ts[1] - ev["oy"])])
            res = model.predict(rgb[..., ::-1], imgsz=960, conf=0.25, device=DEV, verbose=False)[0]
            dets = [(int(c), float(cf), tuple(map(float, xy))) for c, cf, xy in zip(res.boxes.cls, res.boxes.conf, res.boxes.xyxy)]
            dets = [d_ for d_ in dets if not any(iou(d_[2], r_) > 0.3 for r_ in regions)]
            vis = rgb[..., ::-1].copy()
            mz = (z > 0.1) & (u >= 0) & (u < 1920) & (v >= 0) & (v < 1080)
            col = cv2.applyColorMap(np.uint8(np.clip(np.linalg.norm(E[mz] - sxy, axis=1) / 60 * 255, 0, 255)).reshape(-1, 1), cv2.COLORMAP_TURBO)[:, 0]
            for x_, y_, c_ in zip(u[mz].astype(int), v[mz].astype(int), col):
                cv2.circle(vis, (int(x_), int(y_)), 2, tuple(int(k) for k in c_), -1)
            est = {}
            for i, (c, cf, bx) in enumerate(dets):
                est[i] = estimate(bx, u, v, z, np.column_stack((E, np.zeros(len(E)))), sxy)
                p1, p2 = (int(bx[0]), int(bx[1])), (int(bx[2]), int(bx[3]))
                cv2.rectangle(vis, p1, p2, (0, 255, 0), 2)
                txt = f"{model.names[c]} {cf:.2f}" + (f" x={est[i][0]:.1f}m y={est[i][1]:.1f}m" if est[i] else " no lidar")
                cv2.putText(vis, txt, (p1[0], max(p1[1] - 6, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(vis, txt, (p1[0], max(p1[1] - 6, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)
            for o in g["objects"]:
                if o["object_class"] not in CID:
                    continue
                cw = o.get("box_corners_world") or boxes[o["object_id"]]
                gb = box2d(cw, cam)
                if gb is None:
                    continue
                ct = np.asarray(cw).mean(0)
                gx, gy = ev["dx"] * (ct[0] - ev["ox"]), ev["sy"] * (ct[1] - ev["oy"])
                best, bi = 0.3, None
                for i, (c, cf, bx) in enumerate(dets):
                    ov = iou(gb, bx)
                    if ov > best:
                        best, bi = ov, i
                row = dict(bag=bag, frame=g.get("measurement_frame_index"), cls=o["object_class"], gt_x=round(gx, 2), gt_y=round(gy, 2), found=bi is not None,
                           right_class=bi is not None and CLASSES[dets[bi][0]] == o["object_class"], iou=round(best, 3) if bi is not None else 0.0)
                if bi is not None and est[bi]:
                    row.update(est_x=round(est[bi][0], 2), est_y=round(est[bi][1], 2), err_x=round(est[bi][0] - gx, 2), err_y=round(est[bi][1] - gy, 2), near_x=round(est[bi][2], 2), n=est[bi][3])
                rows.append(row)
            if shown < SHOW.get(bag, 0):
                shown += 1
                cv2.imwrite(str(OUT / f"yolo_lidar_{bag[:28]}_{shown}.jpg"), cv2.resize(vis, (1280, 720), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print("lidar done", bag, flush=True)
    keys = sorted({k for r in rows for k in r})
    with open(OUT / "yolo_lidar.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    groups = {"S1a 차량": "cap01a", "S1b 소품": "cap01b", "S2 사람": "cap02", "S4 차량": "s10", "S7 횡단": "cap07"}
    out = {}
    for name, pre in groups.items():
        r = [x for x in rows if x["bag"].startswith(pre)]
        if not r:
            continue
        f_ = [x for x in r if x["found"]]
        e = sorted(abs(x["err_x"]) for x in f_ if "err_x" in x)
        out[name] = dict(n=len(r), found=round(len(f_) / len(r), 3), class_ok=round(sum(x["right_class"] for x in r) / len(r), 3),
                         x_err_median=round(st.median(e), 2) if e else None, x_err_p90=round(e[int(len(e) * 0.9)], 2) if e else None)
    summary["lidar"] = out
    json.dump(summary, open(OUT / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("FUSION", json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
