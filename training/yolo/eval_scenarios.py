"""Values for every scenario and all 35 bags, from original data only.
mAP comes from holdout images of each scenario. Bags used for training are marked, because their numbers say little."""
import csv
import glob
import json
import os
import statistics as st

import numpy as np
import yaml
from ultralytics import YOLO

from common import CID, CLASSES, HOLDOUT, REAL_IGNORE, ROOT, S7, S7_HOLDOUT_FROM, S7_TUNE_FROM, TUNE, Bag, bag_dirs, box2d, rb, rig_cam, sl
from eval_holdout import GROUND_Z, ROI_HI, ROI_LO, estimate, iou, voxel

MODE = os.environ["MODE"]
DEV = os.environ.get("EVAL_DEVICE", "0")
OUT = ROOT / "results" / MODE
GROUPS = {"S1a 차량": "cap01a", "S1b 소품": "cap01b", "S2 사람": "cap02", "S4 차량방향": "s10", "S7 트럭횡단": "cap07"}


def split_of(bag):
    return "홀드아웃" if bag in HOLDOUT else "검증" if bag in TUNE else "일부 학습" if bag == S7 else "학습"


def main():
    model = YOLO(str(ROOT / "runs" / f"yolo26s_{MODE}" / "weights" / "best.pt"))
    D = ROOT / "dataset"
    scen = {}
    for name, pre in GROUPS.items():
        imgs = sorted(glob.glob(str(D / "real" / "holdout" / "images" / f"{pre}*.jpg")))
        (D / "_one.txt").write_text("\n".join(imgs), encoding="utf-8")
        yaml.safe_dump(dict(path=str(D), train="_one.txt", val="_one.txt", test="_one.txt", names=dict(enumerate(CLASSES))), open(D / "_one.yaml", "w", encoding="utf-8"), allow_unicode=True)
        m = model.val(data=str(D / "_one.yaml"), split="test", imgsz=960, batch=4, device=DEV, plots=False, verbose=False, project=str(OUT), name="_tmp", exist_ok=True)
        scen[name] = dict(images=len(imgs), mAP50=round(float(m.box.map50), 3), mAP50_95=round(float(m.box.map), 3), precision=round(float(m.box.mp), 3), recall=round(float(m.box.mr), 3))
        print(name, scen[name], flush=True)
    cam = rig_cam()
    table = []
    for bag, d in sorted(bag_dirs().items()):
        b = Bag(d)
        info = b.scene_info()
        ev = info["eval_frame"]
        boxes = {g["object_id"]: g["box_corners_world"] for g in info["ground_truth"]}
        tf = {t["child"]: t for t in rb.read_tf(bytes(b.c.execute("select data from messages where topic_id=? limit 1", (b.topics["/tf_static"],)).fetchone()[0]))}
        Rs, Ts = sl.quat_to_mat(tf["OS1_A"]["q_xyzw"]), np.array(tf["OS1_A"]["t"])
        all_gts = [g for g in b.gt() if g["measurement_state"] == "MEASURING"]
        gts = all_gts[::6] if bag == S7 else all_gts[::10]
        want = {g["camera_stamp_ns"]: g for g in gts}
        stamps = {s for g in gts for s in g["lidar_stamps_ns"]}
        scans = {t: p for t, p in b.clouds() if t in stamps}
        rows = []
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
            dets = [(int(c), tuple(map(float, xy))) for c, xy in zip(res.boxes.cls, res.boxes.xyxy)]
            dets = [q for q in dets if not any(iou(q[1], r_) > 0.3 for r_ in REAL_IGNORE)]
            cloud = np.column_stack((E, np.zeros(len(E))))
            for o in g["objects"]:
                if o["object_class"] not in CID:
                    continue
                cw = o.get("box_corners_world") or boxes[o["object_id"]]
                gb = box2d(cw, cam)
                if gb is None:
                    continue
                ct = np.asarray(cw).mean(0)
                gx, gy = ev["dx"] * (ct[0] - ev["ox"]), ev["sy"] * (ct[1] - ev["oy"])
                best, hit = 0.3, None
                for q in dets:
                    ov = iou(gb, q[1])
                    if ov > best:
                        best, hit = ov, q
                row = dict(found=hit is not None, ok=hit is not None and CLASSES[hit[0]] == o["object_class"])
                if hit:
                    e = estimate(hit[1], u, v, z, cloud, sxy)
                    if e:
                        row.update(ex=abs(e[0] - gx), ey=abs(e[1] - gy))
                rows.append(row)
        ex = sorted(r["ex"] for r in rows if "ex" in r)
        ey = sorted(r["ey"] for r in rows if "ey" in r)
        n = len(rows)
        pre = next(k for k, v in GROUPS.items() if bag.startswith(v))
        table.append(dict(scenario=pre, bag=bag, split=split_of(bag), objects=n, found=round(sum(r["found"] for r in rows) / max(n, 1), 3), class_ok=round(sum(r["ok"] for r in rows) / max(n, 1), 3),
                          x_err_median=round(st.median(ex), 2) if ex else "", x_err_max=round(ex[-1], 2) if ex else "", y_err_median=round(st.median(ey), 2) if ey else ""))
        print(table[-1], flush=True)
    with open(OUT / "all_bags.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, list(table[0]))
        w.writeheader()
        w.writerows(table)
    json.dump(dict(holdout_by_scenario=scen, bags=table), open(OUT / "scenarios.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("SCENARIOS_DONE", S7_HOLDOUT_FROM, S7_TUNE_FROM, flush=True)


if __name__ == "__main__":
    main()
