"""Team perception on a 2nd-release bag (Isaac or original), drawn and scored against the ground truth.

  set PYTHONPATH=<repo>\\training\\lidar\\pylibs
  capstone_yolo\\venv\\Scripts\\python.exe b2\\perception.py [--side isaac|orig] [--no-video] [keys]

Per camera frame (LiDAR results come from the newest revolution at or before the image):
  * camera, YOLO (team YOLO26s varied release, conf 0.25): box, class, confidence; matched to the projected GT box
    (IoU >= 0.5) -> green with IoU, unmatched -> red (false positive), GT box nobody found -> yellow dashed
  * LiDAR, model B (lidar_det_20261108, score 0.3): bird's-eye boxes; matched to a GT centre within 1 m; the distance
    to the crane face (eval x of the nearest box edge) next to the GT one and the error
  * sensor fusion, the team's rt_yolo_lidar method: LiDAR points inside each YOLO box, nearest cluster with enough
    points; its position and distance to the crane face against the GT; risk level from that distance
    (경고 <= 2 m, 주의 <= 5 m) against the level from the GT distance
Scores use MEASURING frames only. Writes out/compare_b2/perception/<n>_Sxx_<side>.mp4 and perception_<side>.json.
"""
import argparse, glob, json, os, subprocess, sys
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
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
OUT = os.path.join(ROOT, "out", "compare_b2", "perception")
VID = {"01": "1_S01", "02": "2_S02", "03": "3_S03", "04": "4_S04", "06": "5_S05", "07": "6_S06", "08": "7_S07", "09": "8_S08", "10": "9_S09", "12": "10_S10"}
LABEL = {"01": "S1 거리 스윕 · 사람 6명", "02": "S2 거리 스윕 · 차량 3대", "03": "S3 사람·차량 혼합", "04": "S4 사람 다가옴·멀어짐",
         "06": "S5 승용차 6종", "07": "S6 대형 차량 4종", "08": "S7 사람 방향", "09": "S8 사람 횡단", "10": "S9 지게차 다가옴",
         "12": "S10 크레인 이동"}
DEV = "cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"
CONF, DET_SCORE, IOU_TP, DIST_TP = 0.25, 0.3, 0.5, 1.0
# team rt_yolo_lidar.py fusion constants
ROI_LO, ROI_HI = np.array([-55.0, -35.0, -5.0]), np.array([55.0, 35.0, 15.0])
GROUND_Z, GAP, VOX = 0.08, 0.5, 0.2
# GT class -> class the team models know (None: no such class in the models)
MODEL_CLASS = {"person": "person", "bicycle": "bicycle", "car_sedan": "car", "sedan_mid": "car", "suv_sportage": "car", "suv_sorento": "car",
               "van_starex": "car", "van_staria": "car", "ambulance_staria": "car", "forklift": "forklift", "forklift_electric": "forklift",
               "truck_flatbed": "truck_empty", "minibus": None, "bus": None, "fire_pumper": None}
KO = {"person": "사람", "car": "승용차", "truck_empty": "트럭", "truck_loaded": "적재 트럭", "forklift": "지게차", "bicycle": "자전거",
      "excavator": "굴착기", "telehandler": "텔레핸들러", "scissor_lift": "시저리프트", "air_compressor": "공기압축기", "gas_cylinder_cart": "가스통 수레",
      "drum_hand_truck": "드럼 운반차", "ibc_tank": "IBC 탱크", "industrial_drum": "드럼통", "pallet": "팰릿", "traffic_cone": "콘",
      "hand_cart": "손수레", "storage_rack": "선반", "keel_block": "킬 블록", "cargo_pile": "화물 더미", "palletized_wood_crate": "팰릿 상자",
      "wood_crate": "나무상자"}
F = lambda s: ImageFont.truetype(r"C:\Windows\Fonts\malgunbd.ttf", s)
FR = lambda s: ImageFont.truetype(r"C:\Windows\Fonts\malgun.ttf", s)
GREEN, RED, YEL, CYAN, WHITE, GREY = (40, 220, 90), (240, 60, 50), (250, 210, 40), (60, 200, 250), (255, 255, 255), (150, 150, 150)


def ko(c):
    return KO.get(c, c)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix, 1e-9)


def ap_of(dets, n_gt):
    if n_gt == 0:
        return None
    d = sorted(dets, key=lambda x: -x[0])
    tp = np.cumsum([x[1] for x in d])
    fp = np.cumsum([1 - x[1] for x in d])
    rec, prec = tp / n_gt, tp / np.maximum(tp + fp, 1e-9)
    mrec, mpre = np.r_[0, rec, 1], np.r_[0, prec, 0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(((mrec[i + 1] - mrec[i]) * mpre[i + 1]).sum())


def voxel(p, size=VOX):
    if len(p) == 0:
        return p
    idx = np.floor(p / size).astype(np.int64)
    idx -= idx.min(axis=0)
    ext = idx.max(axis=0) + 1
    key = (idx[:, 0] * ext[1] + idx[:, 1]) * ext[2] + idx[:, 2]
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    return np.column_stack([np.bincount(inv, p[:, i], len(cnt)) for i in range(3)]) / cnt[:, None]


def level_of(d):
    return 2 if d <= 2.0 else 1 if d <= 5.0 else 0


class Scene:
    def __init__(self, key, side):
        self.key = key
        self.bag = os.path.basename(glob.glob(os.path.join(ROOT, "scenes", f"capstone_b2_{key}_*.json"))[0])[:-5]
        self.sc = sl.load_scene(os.path.join(ROOT, "scenes", self.bag + ".json"))
        self.ef = self.sc["eval_frame"]
        self.A = cc.Bag(glob.glob(os.path.join(cc.SRC, "*", self.bag, "bag"))[0])
        self.B = cc.Bag(os.path.join(ROOT, "out", self.bag + "_isaac"), ro=False) if side == "isaac" else self.A
        self.K = list(rb.read_caminfo(self.A.all("/camera_info")[0])["K"])
        self.gt = {g["camera_stamp_ns"]: g for g in (json.loads(rb.read_string(b)) for b in self.A.all("/eval/ground_truth"))}
        self.cam = cc.stamps(self.B, "/rgb", 30)
        self.lid = cc.stamps(self.B, "/point_cloud_A", 10)
        self.obj = {o["object_id"]: o for o in self.sc["objects"]}

    def corners_at(self, oid, t_s):
        o = self.obj[oid]
        c = np.asarray(o["box_corners_world"], float).copy()
        if o.get("motion"):
            dx, dy = sl.motion_offset(o, t_s, self.sc)
            c[:, 0] += dx
            c[:, 1] += dy
        return c

    def to_eval(self, W, t_s):
        """world xy -> eval frame (x: out from the crane face, which moves with the crane in S10)."""
        tr = sl.crane_travel(self.sc, t_s)
        return np.column_stack([self.ef["dx"] * (W[:, 0] - self.ef["ox"] - tr), self.ef["sy"] * (W[:, 1] - self.ef["oy"])])


def lidar_world(bag, rid, tf):
    a, ts = cc.pc_grid(bag, rid)
    P = a[np.isfinite(a).all(1) & (np.abs(a).sum(1) > 0.01)]
    R, T = sl.quat_to_mat(tf["q_xyzw"]), np.asarray(tf["t"], float)
    return P, ts, R, T


def fusion(dets, W, u, v, z, E, sxy, d_off):
    """team rt_yolo_lidar estimate per YOLO box: (x, y, d) in the eval frame or None."""
    out = []
    for (_, _, b) in dets:
        x0, y0, x1, y1 = b
        m = (z > 0.1) & (u >= x0) & (u <= x1) & (v >= y0) & (v <= y1)
        if m.sum() < 2:
            out.append(None)
            continue
        sel = E[m]
        r = np.linalg.norm(sel - sxy, axis=1)
        o = np.argsort(r)
        groups = np.split(o, np.where(np.diff(r[o]) > GAP)[0] + 1)
        need = max(3, 0.1 * len(o))
        g = sel[next((k for k in groups if len(k) >= need), max(groups, key=len))]
        out.append((float(np.median(g[:, 0])), float(np.median(g[:, 1])), float(np.percentile(g[:, 0], 5))))
    return out


_BG = {}


def background(yolo, det, L):
    """Unlabelled yard objects (parked vehicles, stacked props): YOLO on the empty-site camera plate and model B on the
    empty-site LiDAR (per-beam median ranges of b2/lidar_bg.npz). Detections on them are drawn grey and not scored,
    as in the team's LiDAR evaluation (detections where no GT label exists are not counted)."""
    if _BG:
        return _BG
    plate = np.asarray(Image.open(os.path.join(ROOT, "a", "env_b2", "plate.png")).convert("RGB"))
    p = yolo.predict(plate[:, :, ::-1].copy(), imgsz=960, conf=0.1, device=0 if DEV == "cuda" else "cpu", verbose=False)[0]
    _BG["cam"] = [list(map(float, b)) for b in p.boxes.xyxy.cpu().numpy()]
    z = np.load(os.path.join(HERE, "lidar_bg.npz"))
    valid, ret = z["valid"].astype(np.int64).sum(0), z["ret"].astype(np.int64).sum(0)
    med = np.nanmedian(np.where(z["ret"] > 0, z["med"], np.nan), 0)
    keep = (valid > 0) & (ret > 0.5 * valid) & np.isfinite(med)
    P = (z["dirs"] * np.nan_to_num(med)[:, None])[keep]
    rig = json.load(open(os.path.join(HERE, "rig_b2.json")))
    q, t = rig["lidar"]["q_xyzw"], rig["lidar"]["t"]
    rec = L.frame_record(P, tuple(q), tuple(t), L.GroundRemover(), [], [])
    d = det(rec["points"], np.asarray(t)[:2], score=0.1)
    _BG["lidar"] = np.array([[x[2], x[3]] for x in d]) if len(d) else np.zeros((0, 2))
    # 3D anchor of every plate detection (nearest LiDAR cluster inside its box), so a moving camera can re-project it
    R, T = sl.quat_to_mat(q), np.asarray(t, float)
    Wb = P @ R.T + T
    Wb = Wb[np.abs(Wb[:, 2]) >= GROUND_Z]
    cam = rig["camera"]
    tfc = dict(q_xyzw=cam["q_xyzw"], t=cam["t"])
    Kc = list(np.asarray(cam["K"], float).reshape(-1))
    uu, vv, zz = cc.project(Wb, tfc, Kc)
    anchors = []
    for b in _BG["cam"]:
        m = (zz > 0.5) & (uu >= b[0]) & (uu <= b[2]) & (vv >= b[1]) & (vv <= b[3])
        if m.sum() < 3:
            anchors.append(None)
            continue
        sel, r = Wb[m], zz[m]
        o = np.argsort(r)
        groups = np.split(o, np.where(np.diff(r[o]) > GAP)[0] + 1)
        need = max(3, 0.1 * len(o))
        anchors.append(sel[next((k for k in groups if len(k) >= need), max(groups, key=len))])
    _BG["anchors"] = anchors
    print(f"background: {len(_BG['cam'])} camera detections on the empty plate, {len(_BG['lidar'])} LiDAR detections on the empty site", flush=True)
    return _BG


def run(key, side, yolo, det, L, video=True):
    S = Scene(key, side)
    BG = background(yolo, det, L)
    names = yolo.names
    rem = L.GroundRemover()
    ks = sorted(S.cam)
    lks = sorted(S.lid)
    cache = {}
    acc = dict(y_dets=[], y_gt=0, y_tp=0, y_fp=0, y_bg=0, l_bg=0, y_iou=[], y_conf_tp=[], y_cls_ok=0, y_cls_n=0, frames=0,
               l_dets=[], l_gt=0, l_tp=0, l_fp=0, l_derr=[], l_cerr=[], l_cls_ok=0, l_cls_n=0, l_frames=0,
               f_gt=0, f_found=0, f_est=0, f_derr=[], f_perr=[], f_lv_ok=0, f_lv_n=0)
    tmp = os.path.join(OUT, f"_tmp_{key}_{side}")
    if video:
        os.makedirs(tmp, exist_ok=True)
        for f in glob.glob(os.path.join(tmp, "*.jpg")):
            os.remove(f)
    n_img = 0
    for k in ks:
        t_cam = k / 30.0
        g = S.gt.get(min(S.gt, key=lambda s: abs(s - k * 1e9 / 30)) if S.gt else None)
        if g is None or abs(g["camera_stamp_ns"] - k * 1e9 / 30) > 2e7:
            continue
        state = g["measurement_state"]
        if state == "FINISHED":
            continue
        meas = state == "MEASURING"
        tf = cc.tf_at(S.B, t_cam)
        img = cc.image(S.B, S.cam[k])
        # ---- YOLO
        p = yolo.predict(img[:, :, ::-1].copy(), imgsz=960, conf=0.001 if meas else CONF, device=0 if DEV == "cuda" else "cpu", verbose=False)[0]
        xyxy, conf, cls = p.boxes.xyxy.cpu().numpy(), p.boxes.conf.cpu().numpy(), p.boxes.cls.cpu().numpy().astype(int)
        gts = []
        for o in g["objects"]:
            c = S.corners_at(o["object_id"], t_cam)
            uu, vv, zz = cc.project(c, tf["camera_A"], S.K)
            if (zz <= 0.3).any():
                continue
            b = [max(uu.min(), 0), max(vv.min(), 0), min(uu.max(), 1920), min(vv.max(), 1080)]
            full = (uu.max() - uu.min()) * (vv.max() - vv.min())
            if b[2] - b[0] < 5 or b[3] - b[1] < 5 or (b[2] - b[0]) * (b[3] - b[1]) < 0.35 * full:
                continue
            E = S.to_eval(c, t_cam)
            gts.append(dict(id=o["object_id"], cls=o["object_class"], box=b, x=float(E[:, 0].mean()), y=float(E[:, 1].mean()), d=float(E[:, 0].min())))
        dets = [(names[int(c_)], float(s), list(map(float, b))) for b, s, c_ in zip(xyxy, conf, cls) if s >= CONF]
        cam_static = not S.sc.get("crane_motion") or sl.crane_travel(S.sc, t_cam) < 0.2
        if cam_static:
            bg_boxes = BG["cam"]
        else:  # moving camera: the plate detections re-projected from their LiDAR anchors
            bg_boxes = []
            ct = tf["camera_A"]
            rest = dict(q_xyzw=ct["q_xyzw"], t=[ct["t"][0] - sl.crane_travel(S.sc, t_cam)] + list(ct["t"][1:]))
            for b0, A_ in zip(BG["cam"], BG["anchors"]):
                if A_ is None:
                    continue
                u1, v1, z1 = cc.project(A_, ct, S.K)
                u0, v0, z0 = cc.project(A_, rest, S.K)
                if (z1 <= 0.5).any():
                    continue
                k_ = float(np.median(z0 / z1))  # nearer now -> bigger
                du, dv = float(np.median(u1 - u0)), float(np.median(v1 - v0))
                cx_, cy_ = (b0[0] + b0[2]) / 2 + du, (b0[1] + b0[3]) / 2 + dv
                hw, hh = k_ * (b0[2] - b0[0]) / 2, k_ * (b0[3] - b0[1]) / 2
                bg_boxes.append([cx_ - hw, cy_ - hh, cx_ + hw, cy_ + hh])
        on_plate = lambda b: any(iou(b, q) >= 0.3 for q in bg_boxes)
        if meas:
            # AP over all scores, the rest at conf 0.25
            used = set()
            for s, b in sorted([(float(s), list(map(float, b))) for b, s in zip(xyxy, conf)], key=lambda x: -x[0]):
                best, bj = IOU_TP, None
                for j, gg in enumerate(gts):
                    if j not in used and iou(b, gg["box"]) >= best:
                        best, bj = iou(b, gg["box"]), j
                if bj is not None:
                    used.add(bj)
                elif on_plate(b):
                    continue  # unlabelled yard object
                acc["y_dets"].append((s, int(bj is not None)))
            acc["y_gt"] += len(gts)
        # match at conf 0.25 (drawn and scored)
        ymatch, used = [None] * len(dets), set()
        for i in sorted(range(len(dets)), key=lambda i: -dets[i][1]):
            best, bj = IOU_TP, None
            for j, gg in enumerate(gts):
                q = iou(dets[i][2], gg["box"])
                if j not in used and q >= best:
                    best, bj = q, j
            if bj is not None:
                used.add(bj)
                ymatch[i] = (bj, best)
        ybg = [False] * len(dets)  # filled after the fusion step

        def score_yolo():
            acc["frames"] += 1
            for i, mm in enumerate(ymatch):
                if mm is None:
                    if ybg[i]:
                        acc["y_bg"] += 1
                    else:
                        acc["y_fp"] += 1
                    continue
                acc["y_tp"] += 1
                acc["y_iou"].append(mm[1])
                acc["y_conf_tp"].append(dets[i][1])
                want = MODEL_CLASS.get(gts[mm[0]]["cls"])
                if want:
                    acc["y_cls_n"] += 1
                    acc["y_cls_ok"] += dets[i][0] == want
        # ---- LiDAR revolution at or before the image
        lk = max([x for x in lks if x <= round(t_cam * 10) + 0.5] or [lks[0]])
        if lk not in cache:
            cache.clear()
            ltf = cc.tf_at(S.B, lk / 10)["OS1_A"]
            P, ts, R, T = lidar_world(S.B, S.lid[lk], ltf)
            rec = L.frame_record(P, tuple(ltf["q_xyzw"]), tuple(ltf["t"]), rem, [], [])
            ld = det(rec["points"], T[:2], score=0.05)
            Pf = voxel(P[((P >= ROI_LO) & (P <= ROI_HI)).all(1)])
            Wf = Pf @ R.T + T
            Wf = Wf[np.abs(Wf[:, 2]) >= GROUND_Z] if len(Wf) else Wf
            lgt = []
            for o in g["objects"]:
                c = S.corners_at(o["object_id"], ts)
                E = S.to_eval(c, ts)
                lgt.append(dict(id=o["object_id"], cls=o["object_class"], cxy=c[:4, :2].mean(0), x=float(E[:, 0].mean()), y=float(E[:, 1].mean()), d=float(E[:, 0].min()), E=E))
            ldets = []
            for x in ld:
                cxy = np.array([x[2], x[3]])
                l_, w_, yaw = float(x[5]), float(x[6]), float(x[8])
                ca, sa = np.cos(yaw), np.sin(yaw)
                cw = np.array([[cxy[0] + ca * a_ * l_ / 2 - sa * b_ * w_ / 2, cxy[1] + sa * a_ * l_ / 2 + ca * b_ * w_ / 2] for a_, b_ in ((1, 1), (1, -1), (-1, -1), (-1, 1))])
                E = S.to_eval(cw, ts)
                ldets.append(dict(cls=det.classes[int(x[0])], s=float(x[1]), cxy=cxy, E=E, d=float(E[:, 0].min()), x=float(E[:, 0].mean()), y=float(E[:, 1].mean())))
            # match (score >= 0.3) to GT centres within 1 m
            lm_, used = {}, set()
            for i in sorted(range(len(ldets)), key=lambda i: -ldets[i]["s"]):
                if ldets[i]["s"] < DET_SCORE:
                    continue
                best, bj = DIST_TP, None
                for j, gg in enumerate(lgt):
                    q = float(np.hypot(*(ldets[i]["cxy"] - gg["cxy"])))
                    if j not in used and q <= best:
                        best, bj = q, j
                if bj is not None:
                    used.add(bj)
                    lm_[i] = bj
            for i, dd in enumerate(ldets):
                dd["bg"] = i not in lm_ and len(BG["lidar"]) > 0 and float(np.min(np.hypot(*(BG["lidar"] - dd["cxy"]).T))) <= 1.5
            cache[lk] = dict(ts=ts, W=Wf, ldets=ldets, lgt=lgt, lm=lm_, R=R, T=T, scored=False)
        C = cache[lk]
        if meas and not C["scored"]:
            C["scored"] = True
            acc["l_frames"] += 1
            acc["l_gt"] += len(C["lgt"])
            # AP over all scores
            used = set()
            for i in sorted(range(len(C["ldets"])), key=lambda i: -C["ldets"][i]["s"]):
                best, bj = DIST_TP, None
                for j, gg in enumerate(C["lgt"]):
                    q = float(np.hypot(*(C["ldets"][i]["cxy"] - gg["cxy"])))
                    if j not in used and q <= best:
                        best, bj = q, j
                if bj is not None:
                    used.add(bj)
                elif C["ldets"][i]["bg"]:
                    continue
                acc["l_dets"].append((C["ldets"][i]["s"], int(bj is not None)))
            for i, dd in enumerate(C["ldets"]):
                if dd["s"] < DET_SCORE:
                    continue
                if i in C["lm"]:
                    gg = C["lgt"][C["lm"][i]]
                    acc["l_tp"] += 1
                    acc["l_derr"].append(dd["d"] - gg["d"])
                    acc["l_cerr"].append(float(np.hypot(dd["x"] - gg["x"], dd["y"] - gg["y"])))
                    want = MODEL_CLASS.get(gg["cls"])
                    if want:
                        acc["l_cls_n"] += 1
                        acc["l_cls_ok"] += dd["cls"] == want
                elif dd["bg"]:
                    acc["l_bg"] += 1
                else:
                    acc["l_fp"] += 1
        # ---- fusion on this image
        W = C["W"]
        Rc, Tc = sl.quat_to_mat(tf["camera_A"]["q_xyzw"]), np.asarray(tf["camera_A"]["t"], float)
        if len(W):
            uu, vv, zz = cc.project(W, tf["camera_A"], S.K)
            E = S.to_eval(W, t_cam)
        else:
            uu = vv = zz = np.zeros(0)
            E = np.zeros((0, 2))
        Ts = np.asarray(tf["OS1_A"]["t"], float)
        sxy = S.to_eval(Ts[None, :2], t_cam)[0]
        fest = fusion(dets, W, uu, vv, zz, E, sxy, 0)
        far_d = max([gg["d"] for gg in gts] + [0.0]) + 10.0
        far_y = max([abs(gg["y"]) for gg in gts] + [0.0]) + 10.0
        for i in range(len(dets)):
            if ymatch[i] is None:
                fe = fest[i]
                ybg[i] = on_plate(dets[i][2]) or (fe is not None and (fe[2] > far_d or abs(fe[1]) > far_y))
        if meas:
            score_yolo()
            for j, gg in enumerate(gts):
                acc["f_gt"] += 1
                i = next((i for i, mm in enumerate(ymatch) if mm and mm[0] == j), None)
                if i is None:
                    continue
                acc["f_found"] += 1
                if fest[i] is None:
                    continue
                acc["f_est"] += 1
                acc["f_derr"].append(fest[i][2] - gg["d"])
                acc["f_perr"].append(float(np.hypot(fest[i][0] - gg["x"], fest[i][1] - gg["y"])))
                acc["f_lv_n"] += 1
                acc["f_lv_ok"] += level_of(fest[i][2]) == level_of(gg["d"])
        if video:
            draw_frame(os.path.join(tmp, f"f_{n_img:05d}.jpg"), S, key, side, g, img, dets, ymatch, gts, fest, C, t_cam, acc, ybg)
            n_img += 1
    res = summarize(acc)
    res.update(bag=S.bag, side=side)
    if video and n_img:
        mp4 = os.path.join(OUT, f"{VID[key]}_{side}.mp4")
        ff = subprocess.run(["python", "-c", "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())"], capture_output=True, text=True).stdout.strip()
        subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", "30", "-i", os.path.join(tmp, "f_%05d.jpg"), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "23", mp4], check=True)
        for f in glob.glob(os.path.join(tmp, "*.jpg")):
            os.remove(f)
        os.rmdir(tmp)
        res["video"] = mp4
    return res


def summarize(a):
    md = lambda x: round(float(np.median(np.abs(x))), 3) if len(x) else None
    mn = lambda x: round(float(np.mean(x)), 3) if len(x) else None
    w50 = lambda x: round(float(np.mean(np.abs(np.asarray(x)) <= 0.5)), 3) if len(x) else None
    return dict(
        yolo=dict(frames=a["frames"], gt=a["y_gt"], ap50=ap_of(a["y_dets"], a["y_gt"]), recall=round(a["y_tp"] / max(a["y_gt"], 1), 3),
                  precision=round(a["y_tp"] / max(a["y_tp"] + a["y_fp"], 1), 3), fp_per_frame=round(a["y_fp"] / max(a["frames"], 1), 2),
                  background_per_frame=round(a["y_bg"] / max(a["frames"], 1), 2),
                  mean_iou=mn(a["y_iou"]), mean_conf_tp=mn(a["y_conf_tp"]), class_acc=round(a["y_cls_ok"] / a["y_cls_n"], 3) if a["y_cls_n"] else None),
        lidar=dict(revolutions=a["l_frames"], gt=a["l_gt"], ap_1m=ap_of(a["l_dets"], a["l_gt"]), recall=round(a["l_tp"] / max(a["l_gt"], 1), 3),
                   fp_per_rev=round(a["l_fp"] / max(a["l_frames"], 1), 2), background_per_rev=round(a["l_bg"] / max(a["l_frames"], 1), 2), dist_err_median=md(a["l_derr"]), dist_err_mean_signed=mn(a["l_derr"]),
                   dist_within_0_5m=w50(a["l_derr"]), centre_err_median=md(a["l_cerr"]),
                   class_acc=round(a["l_cls_ok"] / a["l_cls_n"], 3) if a["l_cls_n"] else None),
        fusion=dict(gt=a["f_gt"], found=round(a["f_found"] / max(a["f_gt"], 1), 3), with_distance=round(a["f_est"] / max(a["f_gt"], 1), 3),
                    dist_err_median=md(a["f_derr"]), dist_err_mean_signed=mn(a["f_derr"]), dist_within_0_5m=w50(a["f_derr"]),
                    pos_err_median=md(a["f_perr"]), risk_level_agree=round(a["f_lv_ok"] / a["f_lv_n"], 3) if a["f_lv_n"] else None))


LV_KO = {0: ("정상", GREEN), 1: ("주의", (255, 150, 30)), 2: ("경고", RED)}


def draw_frame(path, S, key, side, g, img, dets, ymatch, gts, fest, C, t_cam, acc, ybg):
    W_, H_ = 1920, 1080
    can = Image.new("RGB", (W_, H_), (18, 20, 24))
    cam = Image.fromarray(img).resize((1280, 720))
    d = ImageDraw.Draw(cam)
    s = 1280 / 1920
    matched = {mm[0] for mm in ymatch if mm}
    for j, gg in enumerate(gts):  # GT boxes nobody found
        if j in matched:
            continue
        b = [v * s for v in gg["box"]]
        for x in range(int(b[0]), int(b[2]), 12):
            d.line([(x, b[1]), (min(x + 6, b[2]), b[1])], fill=YEL, width=2)
            d.line([(x, b[3]), (min(x + 6, b[2]), b[3])], fill=YEL, width=2)
        for y in range(int(b[1]), int(b[3]), 12):
            d.line([(b[0], y), (b[0], min(y + 6, b[3]))], fill=YEL, width=2)
            d.line([(b[2], y), (b[2], min(y + 6, b[3]))], fill=YEL, width=2)
        d.text((b[0], b[3] + 2), "놓침", font=FR(14), fill=YEL)
    for i, (c_, cf, b) in enumerate(dets):
        mm = ymatch[i]
        bb = [v * s for v in b]
        if mm is None and ybg[i]:  # unlabelled yard object: thin grey, not scored
            d.rectangle(bb, outline=GREY, width=1)
            continue
        col = GREEN if mm else RED
        d.rectangle(bb, outline=col, width=2)
        t1 = f"{ko(c_)} {cf:.2f}" + (f" · IoU {mm[1]:.2f}" if mm else " · 오검출")
        fe = fest[i]
        t2 = None
        if fe is not None:
            t2 = f"거리 {fe[2]:.1f} m"
            if mm:
                gd = gts[mm[0]]["d"]
                t2 += f" (정답 {gd:.1f}, {fe[2] - gd:+.1f})"
        y0 = max(bb[1] - (38 if t2 else 20), 0)
        tw = max(d.textlength(t1, font=F(15)), d.textlength(t2, font=FR(14)) if t2 else 0)
        d.rectangle([bb[0], y0, bb[0] + tw + 6, bb[1]], fill=(0, 0, 0))
        d.text((bb[0] + 3, y0), t1, font=F(15), fill=col)
        if t2:
            d.text((bb[0] + 3, y0 + 19), t2, font=FR(14), fill=WHITE)
    can.paste(cam, (0, 60))
    # ---- bird's-eye view (eval frame): x up (away from the crane), y left
    bev = Image.new("RGB", (640, 720), (12, 14, 18))
    b = ImageDraw.Draw(bev)
    xs = [gg["x"] for gg in C["lgt"]] + [10.0]
    xmax = min(max(max(xs) + 6, 14), 60)
    sc = 680 / (xmax + 4)
    ox, oy = 320, 700 - 4 * sc

    def P(x, y):
        return (ox - y * sc, oy - x * sc)
    for x_, lab, col in ((0, "크레인 면", WHITE), (2, "2 m 경고", RED), (5, "5 m 주의", (255, 150, 30))):
        b.line([P(x_, -30), P(x_, 30)], fill=col, width=2 if x_ == 0 else 1)
        b.text((6, P(x_, 0)[1] - 18), lab, font=FR(13), fill=col)
    for x_ in range(10, int(xmax) + 1, 10):
        b.line([P(x_, -30), P(x_, 30)], fill=(45, 48, 55), width=1)
        b.text((6, P(x_, 0)[1] - 16), f"{x_} m", font=FR(12), fill=GREY)
    if len(C["W"]):
        E = S.to_eval(C["W"], C["ts"])
        for (x_, y_) in E[::2]:
            px, py = P(x_, y_)
            if 0 <= px < 640 and 0 <= py < 720:
                bev.putpixel((int(px), int(py)), (110, 115, 125))
    for gg in C["lgt"]:
        E = gg["E"][:4]
        b.polygon([P(*e) for e in E], outline=WHITE)
    for i, dd in enumerate(C["ldets"]):
        if dd["s"] < DET_SCORE:
            continue
        if dd.get("bg"):
            b.polygon([P(*e) for e in dd["E"]], outline=GREY)
            continue
        col = CYAN if i in C["lm"] else RED
        b.polygon([P(*e) for e in dd["E"]], outline=col, width=2)
        txt = f"{ko(dd['cls'])} {dd['s']:.2f} · {dd['d']:.1f} m"
        if i in C["lm"]:
            gd = C["lgt"][C["lm"][i]]["d"]
            txt += f" ({dd['d'] - gd:+.2f})"
        px, py = P(dd["x"], dd["y"])
        b.text((min(px + 8, 470), py - 8), txt, font=FR(13), fill=col)
    for fe in fest:
        if fe is not None:
            px, py = P(fe[0], fe[1])
            b.ellipse([px - 4, py - 4, px + 4, py + 4], fill=GREEN)
    can.paste(bev, (1280, 60))
    # ---- header and running scores
    d = ImageDraw.Draw(can)
    st = {"STABILIZING": "안정화", "MEASURING": "측정 중", "SKIPPED": "건너뜀"}.get(g["measurement_state"], g["measurement_state"])
    d.text((16, 12), f"{LABEL[key]}  ·  {'Isaac 재현' if side == 'isaac' else '원본 bag'}  ·  {st} {g['measurement_frame_index']}  ·  t={t_cam:.2f}",
           font=F(26), fill=WHITE)
    d.text((1296, 18), "LiDAR 위에서 본 모습 (위: 크레인에서 멀어지는 방향)", font=FR(16), fill=GREY)
    r = summarize(acc)
    y, l, f = r["yolo"], r["lidar"], r["fusion"]
    pc = lambda v: "-" if v is None else f"{v * 100:.0f}%"
    nm = lambda v, u="": "-" if v is None else f"{v:.2f}{u}"
    lines = [
        ("카메라 YOLO", GREEN, f"재현율 {pc(y['recall'])} · 정밀도 {pc(y['precision'])} · 평균 IoU {nm(y['mean_iou'])} · "
                              f"평균 신뢰도 {nm(y['mean_conf_tp'])} · 종류 맞힘 {pc(y['class_acc'])}"),
        ("LiDAR 검출기", CYAN, f"재현율 {pc(l['recall'])} · 회전당 오검출 {l['fp_per_rev']} · 거리 오차 중앙값 {nm(l['dist_err_median'], ' m')} · "
                              f"0.5 m 이내 {pc(l['dist_within_0_5m'])} · 종류 맞힘 {pc(l['class_acc'])}"),
        ("센서융합", WHITE, f"찾음 {pc(f['found'])} · 거리 구함 {pc(f['with_distance'])} · 거리 오차 중앙값 {nm(f['dist_err_median'], ' m')} · "
                           f"0.5 m 이내 {pc(f['dist_within_0_5m'])} · 위험 단계 일치 {pc(f['risk_level_agree'])}"),
    ]
    for n, (h, col, txt) in enumerate(lines):
        d.text((16, 800 + n * 38), h, font=F(22), fill=col)
        d.text((190, 802 + n * 38), txt, font=FR(20), fill=WHITE)
    d.text((16, 930), "초록: 맞힌 검출(신뢰도·IoU) · 빨강: 잘못된 검출 · 회색: 라벨 없는 야적장 물체(점수에서 뺌) · 노랑 점선: 놓친 물체 · 거리: 크레인 면까지, 괄호는 정답과 오차 (측정 중 프레임 누적)",
           font=FR(17), fill=GREY)
    d.text((16, 960), "LiDAR 그림: 흰 상자 정답, 하늘색 맞힌 LiDAR 검출(점수·거리·오차), 빨강 잘못된 검출, 초록 점 센서융합 위치", font=FR(17), fill=GREY)
    can.save(path, quality=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="*")
    ap.add_argument("--side", default="isaac", choices=["isaac", "orig"])
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    from ultralytics import YOLO
    import lcommon as L
    from lidar_models import Detector
    yolo = YOLO(YOLO_W)
    det = Detector(DET_W, device=DEV)
    os.makedirs(OUT, exist_ok=True)
    jp = os.path.join(OUT, f"perception_{a.side}.json")
    allr = json.load(open(jp, encoding="utf-8")) if os.path.exists(jp) else {}
    for key in a.keys or list(VID):
        r = run(key, a.side, yolo, det, L, video=not a.no_video)
        allr[key] = r
        json.dump(allr, open(jp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(key, json.dumps({k: r[k] for k in ("yolo", "lidar", "fusion")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
