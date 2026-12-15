"""Isaac-only test of conditions the originals do not contain: weather, camera angle, LiDAR angle.
Never used for training or early stopping. These numbers show robustness inside the simulator, not accuracy on real data."""
import glob
import json
import os
import statistics as st

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from common import CID, CLASSES, ROOT, Cam, box2d, sl
from eval_holdout import GROUND_Z, ROI_HI, ROI_LO, estimate, iou, voxel

D = ROOT / "dataset"
V = D / "synth_v" / "vtest"
DEV = os.environ.get("EVAL_DEVICE", "0")


def val(model, imgs, tag):
    (D / "_one.txt").write_text("\n".join(imgs), encoding="utf-8")
    yaml.safe_dump(dict(path=str(D), train="_one.txt", val="_one.txt", test="_one.txt", names=dict(enumerate(CLASSES))), open(D / "_one.yaml", "w", encoding="utf-8"), allow_unicode=True)
    m = model.val(data=str(D / "_one.yaml"), split="test", imgsz=960, batch=4, device=DEV, plots=False, verbose=False, project=str(ROOT / "results" / "_vtest"), name=tag, exist_ok=True)
    return dict(images=len(imgs), mAP50=round(float(m.box.map50), 3), mAP50_95=round(float(m.box.map), 3), recall=round(float(m.box.mr), 3))


def main():
    metas = {os.path.basename(f)[:-5]: json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(str(V / "meta" / "*.json")))}
    img = lambda n: str(V / "images" / f"{n}.jpg")  # noqa: E731
    out = {}
    for mode in ("real_only", "real_synth", "real_synth_v"):
        model = YOLO(str(ROOT / "runs" / f"yolo26s_{mode}" / "weights" / "best.pt"))
        r = {"전체": val(model, [img(n) for n in metas], mode)}
        for w in sorted({m["weather"] for m in metas.values()}):
            r[w] = val(model, [img(n) for n, m in metas.items() if m["weather"] == w], mode)
        keep = [n for n, m in metas.items() if m["rig"]["yaw"] == 0.0]
        moved = [n for n, m in metas.items() if m["rig"]["yaw"] != 0.0]
        r["원래 카메라 각도"] = val(model, [img(n) for n in keep], mode)
        r["바뀐 카메라 각도"] = val(model, [img(n) for n in moved], mode)
        out[mode] = r
        print(mode, json.dumps(r, ensure_ascii=False), flush=True)
    model = YOLO(str(ROOT / "runs" / "yolo26s_real_synth_v" / "weights" / "best.pt"))
    bins = {"0도(원래)": [], "5도 이내": [], "5~10도": [], "10~15도": []}
    for n, m in metas.items():
        r = m["rig"]
        tilt = max(abs(r["l_pitch"]), abs(r["l_roll"]))
        key = "0도(원래)" if tilt == 0 else "5도 이내" if tilt <= 5 else "5~10도" if tilt <= 10 else "10~15도"
        P = np.load(V / "lidar" / f"{n}.npz")["p"].astype(np.float64) / 100
        P = voxel(P[((P >= ROI_LO) & (P <= ROI_HI)).all(1)])
        t = np.array(r["lidar_t"])
        W = P @ sl.quat_to_mat(r["lidar_q"]).T + t
        W = W[np.abs(W[:, 2]) >= GROUND_Z]
        cam = Cam(r["cam_q"], r["cam_t"], r["K"])
        u, v, z = cam.project(W)
        res = model.predict(cv2.imread(img(n)), imgsz=960, conf=0.25, device=DEV, verbose=False)[0]
        dets = [(int(c), tuple(map(float, xy))) for c, xy in zip(res.boxes.cls, res.boxes.xyxy)]
        cloud = np.column_stack((W[:, 0], W[:, 1], np.zeros(len(W))))
        for o in m["objects"]:
            if o["cls"] not in CID:
                continue
            c = np.asarray(o["corners"])
            gb = box2d(c, cam)
            if gb is None:
                continue
            best, hit = 0.3, None
            for q in dets:
                ov = iou(gb, q[1])
                if ov > best:
                    best, hit = ov, q
            row = dict(found=hit is not None, measured=False)
            if hit:
                e = estimate(hit[1], u, v, z, cloud, t[:2])
                if e:
                    row.update(measured=True, err=float(np.hypot(e[0] - c.mean(0)[0], e[1] - c.mean(0)[1])))
            bins[key].append(row)
    tilt = {}
    for k, rows in bins.items():
        err = sorted(x["err"] for x in rows if "err" in x)
        tilt[k] = dict(objects=len(rows), found=round(sum(x["found"] for x in rows) / max(len(rows), 1), 3), measured=round(sum(x["measured"] for x in rows) / max(len(rows), 1), 3),
                       err_median=round(st.median(err), 2) if err else None, err_p90=round(err[int(len(err) * 0.9)], 2) if err else None)
    out["lidar_tilt"] = tilt
    print("TILT", json.dumps(tilt, ensure_ascii=False), flush=True)
    json.dump(out, open(ROOT / "results" / "vtest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
