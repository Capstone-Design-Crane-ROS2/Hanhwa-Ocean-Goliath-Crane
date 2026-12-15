"""Domain gap between the Isaac re-creation and the original 2nd-release bags ("sim-to-real" with the original
bags standing in for the real side). Same frames on both sides (MEASURING stamps present in both bags).

  set PYTHONPATH=<repo>\\training\\lidar\\pylibs
  capstone_yolo\\venv\\Scripts\\python.exe b2\\sim2real.py

1. image distribution: FID and KID on Inception-v3 pool features (torchvision weights), plus an orig-vs-orig
   noise floor (two halves of the original frames)
2. camera detector: the team's YOLO26s (varied release) on both sides, AP50 against the projected GT boxes
   (class-agnostic and person only), recall and false positives per frame at conf 0.25
3. LiDAR detector: model B (CenterPoint style, lidar_det_20261108) after the team preprocessing, recall within
   1 m of a GT centre and false positives per frame at score 0.3
The gap of each number is original minus Isaac. Writes out/compare_b2/sim2real.json.
"""
import glob, json, os, sys
import numpy as np
import torch
# paths: folders of this repository unless set in the environment (see README)
_YOLO_DIR = os.environ.get("CAPSTONE_YOLO", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "training", "yolo")))
_LIDAR_DIR = os.environ.get("CAPSTONE_LIDAR", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "training", "lidar")))

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, ROOT, _LIDAR_DIR, os.path.join(_LIDAR_DIR, "release")]
import crosscheck as cc  # noqa: E402
import rosbag_io as rb  # noqa: E402
import scene_lib as sl  # noqa: E402

YOLO_W = os.path.join(_YOLO_DIR, "release_model", "yolo26s_capstone_varied_20261104.pt")
DET_W = os.path.join(_LIDAR_DIR, "release", "lidar_det_20261108.pt")
OUT = os.path.join(ROOT, "out", "compare_b2", "sim2real.json")
PER_SCEN = {"static": 12, "moving": 48}
MIN_PX, MIN_VIS = 5.0, 0.35
DEV = "cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"


def box2d(c, tf, K, W=1920, H=1080):
    u, v, z = cc.project(c, tf, K)
    if (z <= 0.3).any():
        return None
    x0, x1, y0, y1 = u.min(), u.max(), v.min(), v.max()
    full = (x1 - x0) * (y1 - y0)
    cx0, cx1, cy0, cy1 = max(x0, 0), min(x1, W), max(y0, 0), min(y1, H)
    if cx1 - cx0 < MIN_PX or cy1 - cy0 < MIN_PX or (cx1 - cx0) * (cy1 - cy0) < MIN_VIS * full:
        return None
    return [cx0, cy0, cx1, cy1]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix, 1e-9)


def ap_of(dets, n_gt):
    """dets: [(score, is_tp)] pooled over frames -> all-point AP."""
    if n_gt == 0:
        return None
    d = sorted(dets, key=lambda x: -x[0])
    tp = np.cumsum([x[1] for x in d])
    fp = np.cumsum([1 - x[1] for x in d])
    rec = tp / n_gt
    prec = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.r_[0, rec, 1]
    mpre = np.r_[0, prec, 0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(((mrec[i + 1] - mrec[i]) * mpre[i + 1]).sum())


def match(gts, dets, thr, dist=False):
    """Greedy by score. gts: list of boxes (2D) or centres (3D); dets: [(score, box_or_centre)]. -> [(score, tp)]"""
    used, out = set(), []
    for s, b in sorted(dets, key=lambda x: -x[0]):
        best, bj = None, None
        for j, g in enumerate(gts):
            if j in used:
                continue
            if dist:
                q = float(np.hypot(b[0] - g[0], b[1] - g[1]))
                if q <= thr and (best is None or q < best):
                    best, bj = q, j
            else:
                q = iou(b, g)
                if q >= thr and (best is None or q > best):
                    best, bj = q, j
        if bj is not None:
            used.add(bj)
        out.append((s, int(bj is not None)))
    return out


# --------------------------------------------------------------------------- frame selection
def select(bag_name):
    od = glob.glob(os.path.join(cc.SRC, "*", bag_name, "bag"))[0]
    nd = os.path.join(ROOT, "out", bag_name + "_isaac")
    A, B = cc.Bag(od), cc.Bag(nd, ro=False)
    sc = json.load(open(os.path.join(ROOT, "scenes", bag_name + ".json"), encoding="utf-8"))
    cc.CORNERS.clear()
    cc.CORNERS.update({g["object_id"]: g["box_corners_world"] for g in sc["objects"]})
    ga = {g["camera_stamp_ns"]: g for g in (json.loads(rb.read_string(b)) for b in A.all("/eval/ground_truth"))}
    ca, cb = cc.stamps(A, "/rgb", 30), cc.stamps(B, "/rgb", 30)
    la, lb = cc.stamps(A, "/point_cloud_A", 10), cc.stamps(B, "/point_cloud_A", 10)
    meas = [t for t, g in sorted(ga.items()) if g["measurement_state"] == "MEASURING" and round(t * 30 / 1e9) in ca and round(t * 30 / 1e9) in cb]
    moving = any(o.get("motion") for o in sc["objects"])
    n = PER_SCEN["moving" if moving else "static"]
    pick = [meas[i] for i in np.linspace(0, len(meas) - 1, min(n, len(meas))).astype(int)]
    K = list(rb.read_caminfo(A.all("/camera_info")[0])["K"])
    return A, B, ga, ca, cb, la, lb, pick, K, sc


# --------------------------------------------------------------------------- 1. FID / KID
class Incep:
    def __init__(self):
        import torchvision
        m = torchvision.models.inception_v3(weights=torchvision.models.Inception_V3_Weights.IMAGENET1K_V1)
        m.fc = torch.nn.Identity()
        self.m = m.eval().to(DEV)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, img):
        x = torch.as_tensor(img, device=DEV).permute(2, 0, 1)[None].float() / 255
        x = torch.nn.functional.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        return self.m((x - self.mean) / self.std)[0].double().cpu().numpy()


def fid(a, b):
    a, b = np.asarray(a), np.asarray(b)
    mu = a.mean(0) - b.mean(0)
    ca, cb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    # trace sqrt(ca cb) via the eigenvalues of sqrt(ca) cb sqrt(ca)
    w, V = np.linalg.eigh(ca)
    sa = (V * np.sqrt(np.clip(w, 0, None))) @ V.T
    ev = np.linalg.eigvalsh(sa @ cb @ sa)
    return float(mu @ mu + np.trace(ca) + np.trace(cb) - 2 * np.sqrt(np.clip(ev, 0, None)).sum())


def kid(a, b, n_sub=50, size=None, seed=0):
    a, b = np.asarray(a), np.asarray(b)
    d = a.shape[1]
    size = size or min(len(a), len(b), 200)
    rng = np.random.default_rng(seed)
    k = lambda x, y: (x @ y.T / d + 1) ** 3
    vals = []
    for _ in range(n_sub):
        x, y = a[rng.choice(len(a), size, replace=False)], b[rng.choice(len(b), size, replace=False)]
        kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
        m = size
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())
    return float(np.mean(vals)), float(np.std(vals))


def main():
    from ultralytics import YOLO
    import lcommon as L
    from lidar_models import Detector
    yolo = YOLO(YOLO_W)
    det = Detector(DET_W, device=DEV)
    inc = Incep()
    names = yolo.names
    pid = next(k for k, v in names.items() if v == "person")
    keys = sys.argv[1:] or ["01", "02", "03", "04", "06", "07", "08", "09", "10", "12"]
    feats = {"orig": [], "isaac": []}
    pooled = {s: dict(all=[], person=[], n_all=0, n_person=0, tp25=0, fp25=0, frames=0, l_tp=0, l_fp=0, l_gt=0, l_dets=[]) for s in ("orig", "isaac")}
    per = {}
    for key in keys:
        sc_path = glob.glob(os.path.join(ROOT, "scenes", f"capstone_b2_{key}_*.json"))[0]
        bag = os.path.basename(sc_path)[:-5]
        A, B, ga, ca, cb, la, lb, pick, K, sc = select(bag)
        res = {s: dict(all=[], person=[], n_all=0, n_person=0, tp25=0, fp25=0, frames=0, l_tp=0, l_fp=0, l_gt=0, l_dets=[], feats=[]) for s in ("orig", "isaac")}
        removers = {"orig": L.GroundRemover(), "isaac": L.GroundRemover()}
        for t in pick:
            g = ga[t]
            k30 = round(t * 30 / 1e9)
            tf = cc.tf_at(A, t * 1e-9)
            boxes = [(o["object_class"], box2d(cc.corners(o), tf["camera_A"], K)) for o in g["objects"]]
            boxes = [(c, b) for c, b in boxes if b is not None]
            centres = [np.asarray(cc.corners(o), float)[:4, :2].mean(0) for o in g["objects"]]
            lid = (g.get("lidar_stamps_ns") or [None])[0]
            for side, bagobj, cam, lmap in (("orig", A, ca, la), ("isaac", B, cb, lb)):
                r = res[side]
                img = cc.image(bagobj, cam[k30])
                r["feats"].append(inc(img))
                p = yolo.predict(img[:, :, ::-1].copy(), imgsz=960, conf=0.001, device=0 if DEV == "cuda" else "cpu", verbose=False)[0]
                xyxy, conf, cls = p.boxes.xyxy.cpu().numpy(), p.boxes.conf.cpu().numpy(), p.boxes.cls.cpu().numpy().astype(int)
                r["all"] += match([b for _, b in boxes], [(float(s), list(b)) for b, s in zip(xyxy, conf)], 0.5)
                r["person"] += match([b for c, b in boxes if c == "person"], [(float(s), list(b)) for b, s, c in zip(xyxy, conf, cls) if c == pid], 0.5)
                r["n_all"] += len(boxes)
                r["n_person"] += sum(c == "person" for c, _ in boxes)
                m25 = match([b for _, b in boxes], [(float(s), list(b)) for b, s in zip(xyxy, conf) if s >= 0.25], 0.5)
                r["tp25"] += sum(x[1] for x in m25)
                r["fp25"] += sum(1 - x[1] for x in m25)
                r["frames"] += 1
                # LiDAR model B
                if lid is not None and round(lid * 10 / 1e9) in lmap:
                    a, ts = cc.pc_grid(bagobj, lmap[round(lid * 10 / 1e9)])
                    P = a[np.einsum("ij,ij->i", a, a) > 1e-4]
                    lt = cc.tf_at(A, ts)["OS1_A"]
                    rec = L.frame_record(P, tuple(lt["q_xyzw"]), tuple(lt["t"]), removers[side], [], [])
                    d = det(rec["points"], np.asarray(lt["t"])[:2], score=0.05)
                    dd = [(float(x[1]), (float(x[2]), float(x[3]))) for x in d]
                    r["l_dets"] += match(centres, dd, 1.0, dist=True)
                    m3 = match(centres, [x for x in dd if x[0] >= 0.3], 1.0, dist=True)
                    r["l_tp"] += sum(x[1] for x in m3)
                    r["l_fp"] += sum(1 - x[1] for x in m3)
                    r["l_gt"] += len(centres)
        out = {}
        for side in ("orig", "isaac"):
            r = res[side]
            out[side] = dict(frames=r["frames"], gt_boxes=r["n_all"],
                             ap50_all=ap_of(r["all"], r["n_all"]), ap50_person=ap_of(r["person"], r["n_person"]),
                             recall_25=r["tp25"] / max(r["n_all"], 1), fp_per_frame_25=r["fp25"] / max(r["frames"], 1),
                             lidar_ap_1m=ap_of(r["l_dets"], r["l_gt"]), lidar_recall_03=r["l_tp"] / max(r["l_gt"], 1),
                             lidar_fp_per_frame_03=r["l_fp"] / max(r["frames"], 1))
            feats[side] += r["feats"]
            P_ = pooled[side]
            for kk in ("all", "person", "l_dets"):
                P_[kk] += r[kk]
            for kk in ("n_all", "n_person", "tp25", "fp25", "frames", "l_tp", "l_fp", "l_gt"):
                P_[kk] += r[kk]
        if len(res["orig"]["feats"]) >= 8:
            out["kid"] = kid(res["orig"]["feats"], res["isaac"]["feats"], size=min(len(res["orig"]["feats"]), 40))[0]
        per[key] = dict(bag=bag, **out)
        print(key, json.dumps(per[key], ensure_ascii=False), flush=True)
    tot = {}
    for side in ("orig", "isaac"):
        P_ = pooled[side]
        tot[side] = dict(frames=P_["frames"], ap50_all=ap_of(P_["all"], P_["n_all"]), ap50_person=ap_of(P_["person"], P_["n_person"]),
                         recall_25=P_["tp25"] / max(P_["n_all"], 1), fp_per_frame_25=P_["fp25"] / max(P_["frames"], 1),
                         lidar_ap_1m=ap_of(P_["l_dets"], P_["l_gt"]), lidar_recall_03=P_["l_tp"] / max(P_["l_gt"], 1),
                         lidar_fp_per_frame_03=P_["l_fp"] / max(P_["frames"], 1))
    fo, fi = np.array(feats["orig"]), np.array(feats["isaac"])
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(fo))
    h1, h2 = fo[idx[: len(fo) // 2]], fo[idx[len(fo) // 2:]]
    tot["fid"] = dict(orig_vs_isaac=fid(fo, fi), orig_half_vs_half=fid(h1, h2), n=len(fo))
    tot["kid"] = dict(orig_vs_isaac=kid(fo, fi), orig_half_vs_half=kid(h1, h2, size=min(len(h1), len(h2), 200)))
    tot["gap"] = {k: (tot["orig"][k] - tot["isaac"][k]) if tot["orig"][k] is not None and tot["isaac"][k] is not None else None
                  for k in tot["orig"] if k != "frames"}
    json.dump(dict(per_scenario=per, pooled=tot), open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("POOLED", json.dumps(tot, ensure_ascii=False))


if __name__ == "__main__":
    main()
