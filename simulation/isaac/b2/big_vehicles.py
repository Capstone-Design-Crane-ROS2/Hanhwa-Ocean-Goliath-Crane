"""Per-object check: do the team models see the large vehicles they have no class for (bus, fire_pumper, minibus)?

  set PYTHONPATH=<repo>\\training\\lidar\\pylibs
  capstone_yolo\\venv\\Scripts\\python.exe b2\\big_vehicles.py [--side isaac|orig] [keys]   (default keys 03 07)

For every GT object in the bag, over MEASURING frames only (same rules as perception.py):
  * YOLO: found = a box at conf >= 0.25 with IoU >= 0.5 (any class); also the best IoU / class / conf of any box, and
    whether any box at conf >= 0.05 overlaps it at IoU >= 0.3 (a weak response the threshold hides)
  * LiDAR model B: found = a detection at score >= 0.3 whose centre is within 1 m (and within 3 m, for long vehicles)
  * LiDAR points (non-ground, ROI, voxelised as in the team fusion) inside the GT box: the sensor itself sees it
  * fusion: distance to the crane face from the team method when YOLO found it
Writes out/compare_b2/perception/big_vehicles_<side>.json and one sample frame per bag (big_vehicles_<key>_<side>.jpg).
"""
import argparse, collections, json, os, sys
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import perception as pc  # noqa: E402
cc, sl = pc.cc, pc.sl


def inside(Wp, c):
    """points of Wp (world) inside the GT box given by its 8 corners (z-aligned, yawed)."""
    base = c[:4, :2]
    o, ax, ay = base[0], base[1] - base[0], base[3] - base[0]
    rel = Wp[:, :2] - o
    a_ = rel @ ax / max(ax @ ax, 1e-9)
    b_ = rel @ ay / max(ay @ ay, 1e-9)
    return (a_ >= 0) & (a_ <= 1) & (b_ >= 0) & (b_ <= 1) & (Wp[:, 2] >= c[:, 2].min() - 0.1) & (Wp[:, 2] <= c[:, 2].max() + 0.1)


def run(key, side, yolo, det, L, tag=""):
    S = pc.Scene(key, side)
    names = yolo.names
    rem = L.GroundRemover()
    lks = sorted(S.lid)
    per = collections.defaultdict(lambda: dict(frames=0, y_found=0, y_weak=0, y_iou=[], y_cls=collections.Counter(), y_conf=[],
                                                revs=0, l_1m=0, l_3m=0, l_cls=collections.Counter(), l_pts=[],
                                                f_est=0, f_derr=[]))
    cls_of = {o["object_id"]: o["object_class"] for o in S.sc["objects"]}
    cache, sample, mid = {}, None, None
    meas_keys = []
    for k in sorted(S.cam):
        g = S.gt.get(min(S.gt, key=lambda s: abs(s - k * 1e9 / 30)) if S.gt else None)
        if g is not None and abs(g["camera_stamp_ns"] - k * 1e9 / 30) <= 2e7 and g["measurement_state"] == "MEASURING":
            meas_keys.append((k, g))
    mid = meas_keys[len(meas_keys) // 2][0] if meas_keys else None
    for k, g in meas_keys:
        t_cam = k / 30.0
        tf = cc.tf_at(S.B, t_cam)
        img = cc.image(S.B, S.cam[k])
        p = yolo.predict(img[:, :, ::-1].copy(), imgsz=960, conf=0.05, device=0 if pc.DEV == "cuda" else "cpu", verbose=False)[0]
        dets = [(names[int(c_)], float(s), list(map(float, b))) for b, s, c_ in
                zip(p.boxes.xyxy.cpu().numpy(), p.boxes.conf.cpu().numpy(), p.boxes.cls.cpu().numpy())]
        strong = [d for d in dets if d[1] >= pc.CONF]
        # LiDAR revolution at or before the image
        lk = max([x for x in lks if x <= round(t_cam * 10) + 0.5] or [lks[0]])
        if lk not in cache:
            cache.clear()
            ltf = cc.tf_at(S.B, lk / 10)["OS1_A"]
            P, ts, R, T = pc.lidar_world(S.B, S.lid[lk], ltf)
            rec = L.frame_record(P, tuple(ltf["q_xyzw"]), tuple(ltf["t"]), rem, [], [])
            ld = [x for x in det(rec["points"], T[:2], score=0.05) if float(x[1]) >= pc.DET_SCORE]
            Pf = pc.voxel(P[((P >= pc.ROI_LO) & (P <= pc.ROI_HI)).all(1)])
            Wf = Pf @ R.T + T
            Wf = Wf[np.abs(Wf[:, 2]) >= pc.GROUND_Z] if len(Wf) else Wf
            cache[lk] = dict(ts=ts, W=Wf, ld=ld, done=False)
        C = cache[lk]
        # fusion inputs for this image
        W = C["W"]
        if len(W):
            uu, vv, zz = cc.project(W, tf["camera_A"], S.K)
            E = S.to_eval(W, t_cam)
        else:
            uu = vv = zz = np.zeros(0)
            E = np.zeros((0, 2))
        sxy = S.to_eval(np.asarray(tf["OS1_A"]["t"], float)[None, :2], t_cam)[0]
        fest = pc.fusion(strong, W, uu, vv, zz, E, sxy, 0)
        gts = []
        for o in g["objects"]:
            c = S.corners_at(o["object_id"], t_cam)
            u_, v_, z_ = cc.project(c, tf["camera_A"], S.K)
            if (z_ <= 0.3).any():
                continue
            b = [max(u_.min(), 0), max(v_.min(), 0), min(u_.max(), 1920), min(v_.max(), 1080)]
            full = (u_.max() - u_.min()) * (v_.max() - v_.min())
            if b[2] - b[0] < 5 or b[3] - b[1] < 5 or (b[2] - b[0]) * (b[3] - b[1]) < 0.35 * full:
                continue
            gts.append((o["object_id"], b, float(S.to_eval(c, t_cam)[:, 0].min())))
        # greedy match at conf 0.25, IoU 0.5 (as perception.py)
        used, match = set(), {}
        for i in sorted(range(len(strong)), key=lambda i: -strong[i][1]):
            best, bj = pc.IOU_TP, None
            for j, (_, b, _) in enumerate(gts):
                q = pc.iou(strong[i][2], b)
                if j not in used and q >= best:
                    best, bj = q, j
            if bj is not None:
                used.add(bj)
                match[bj] = i
        for j, (oid, b, gd) in enumerate(gts):
            r = per[oid]
            r["frames"] += 1
            if dets:
                q = [pc.iou(d[2], b) for d in dets]
                bi = int(np.argmax(q))
                r["y_iou"].append(q[bi])
                if q[bi] >= 0.3:
                    r["y_weak"] += 1
            if j in match:
                i = match[j]
                r["y_found"] += 1
                r["y_cls"][strong[i][0]] += 1
                r["y_conf"].append(strong[i][1])
                if fest[i] is not None:
                    r["f_est"] += 1
                    r["f_derr"].append(fest[i][2] - gd)
        if not C["done"]:
            C["done"] = True
            for o in g["objects"]:
                c = S.corners_at(o["object_id"], C["ts"])
                r = per[o["object_id"]]
                r["revs"] += 1
                r["l_pts"].append(int(inside(C["W"], c).sum()) if len(C["W"]) else 0)
                cxy = c[:4, :2].mean(0)
                dd = [(float(np.hypot(x[2] - cxy[0], x[3] - cxy[1])), det.classes[int(x[0])]) for x in C["ld"]]
                if dd:
                    dmin, cl = min(dd)
                    r["l_1m"] += dmin <= 1.0
                    r["l_3m"] += dmin <= 3.0
                    if dmin <= 3.0:
                        r["l_cls"][cl] += 1
        if k == mid:
            sample = (img, dets, gts)
    out = {}
    for oid, r in per.items():
        n, nr = max(r["frames"], 1), max(r["revs"], 1)
        out[oid] = dict(cls=cls_of.get(oid), model_class=pc.MODEL_CLASS.get(cls_of.get(oid), cls_of.get(oid)),
                        yolo=dict(frames=r["frames"], found=round(r["y_found"] / n, 3), weak_overlap=round(r["y_weak"] / n, 3),
                                  best_iou_median=round(float(np.median(r["y_iou"])), 3) if r["y_iou"] else None,
                                  classes=dict(r["y_cls"]), conf_mean=round(float(np.mean(r["y_conf"])), 3) if r["y_conf"] else None),
                        lidar=dict(revolutions=r["revs"], found_1m=round(r["l_1m"] / nr, 3), found_3m=round(r["l_3m"] / nr, 3),
                                   classes=dict(r["l_cls"]), points_median=int(np.median(r["l_pts"])) if r["l_pts"] else 0),
                        fusion=dict(with_distance=round(r["f_est"] / n, 3),
                                    dist_err_median=round(float(np.median(np.abs(r["f_derr"]))), 3) if r["f_derr"] else None))
    if sample:
        img, dets, gts = sample
        im = Image.fromarray(img)
        d = ImageDraw.Draw(im)
        for oid, b, _ in gts:
            d.rectangle(b, outline=pc.YEL, width=3)
            d.text((b[0] + 4, b[3] + 4), f"정답 {cls_of.get(oid)}", font=pc.F(22), fill=pc.YEL)
        for c_, s, b in dets:
            col = pc.GREEN if s >= pc.CONF else pc.GREY
            d.rectangle(b, outline=col, width=3 if s >= pc.CONF else 1)
            d.text((b[0] + 4, max(b[1] - 26, 0)), f"{pc.ko(c_)} {s:.2f}", font=pc.F(20), fill=col)
        d.text((16, 12), f"{pc.LABEL[key]} · {'Isaac 재현' if side == 'isaac' else '원본 bag'} · 노랑: 정답 · 초록: YOLO ≥ 0.25 · 회색: YOLO 0.05~0.25",
               font=pc.F(26), fill=pc.WHITE)
        im.save(os.path.join(pc.OUT, f"big_vehicles_{key}_{side}{tag}.jpg"), quality=88)
    return dict(bag=S.bag, objects=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="*")
    ap.add_argument("--side", default="isaac", choices=["isaac", "orig"])
    ap.add_argument("--yolo", default=pc.YOLO_W, help="YOLO weights (default: the released 22-class model)")
    ap.add_argument("--det", default=pc.DET_W, help="LiDAR model B in release format (default: the released 22-class model)")
    ap.add_argument("--tag", default="", help="suffix of the output files, e.g. _v2")
    a = ap.parse_args()
    from ultralytics import YOLO
    import lcommon as L
    from lidar_models import Detector
    yolo = YOLO(a.yolo)
    det = Detector(a.det, device=pc.DEV)
    res = {}
    for key in a.keys or ["03", "07"]:
        res[key] = run(key, a.side, yolo, det, L, a.tag)
        for oid, r in res[key]["objects"].items():
            print(key, a.side, oid, json.dumps({k: r[k] for k in ("cls", "yolo", "lidar", "fusion")}, ensure_ascii=False), flush=True)
    json.dump(res, open(os.path.join(pc.OUT, f"big_vehicles_{a.side}{a.tag}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
