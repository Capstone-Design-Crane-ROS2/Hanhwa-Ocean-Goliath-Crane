"""refine_tracks.py [S0x ...] -> real/tracks_refined/<Sxx>.json (+ refine_report.json)

Checks every track sample that the LiDAR did not confirm (src 'cam' or 'interp') against the ORIGINAL LiDAR scan
closest in time, and adds explicit presence segments so that nothing is interpolated across gaps:
  * free-space test: original rays that pass the person's body column (z 0.35 .. 0.8 H, within 0.22 m sideways).
    If most of them reach beyond the person (or return nothing) the real sensor saw empty space there.
  * such a sample is snapped to the real person the LiDAR sees within 1.3 m (median of the body points, not
    claimed by another tracked person; src -> 'snap'); if there is none, an 'interp' sample is dropped and a 'cam'
    sample is kept (the camera sees the person; make_bag leaves the recorded LiDAR untouched near unconfirmed people);
  * long 'interp' runs (> 1 s) that cannot be tested are dropped unless the person stands still;
  * presence segments = runs of kept samples on the 20 Hz grid (a gap > 75 ms ends a segment). Isaac shows a person
    only inside its segments (run_real / people_isaac.Crowd, make_bag.people_at).
Samples with src 'lidar' / 'both' are kept as they are.
"""
import glob
import json
import os
import sys

import numpy as np

D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
import bagio_real as bio  # noqa: E402

rig = json.load(open(os.path.join(D, "rig_real.json")))
R_wl0 = np.array(rig["R_wl"]); t_wl0 = np.array(rig["t_wl"])
rp = json.load(open(os.path.join(D, "rig_pose.json")))
rp_t = np.array([p["t_ns"] for p in rp["poses"]], float)
rp_v = np.array([[p["yaw_deg"], p["dx"], p["dy"]] for p in rp["poses"]], float)
OUT = os.path.join(D, "tracks_refined")
os.makedirs(OUT, exist_ok=True)


def rig_pose(t):
    if t > rp_t[-1]:
        return 0.0, 0.0, 0.0
    return tuple(float(np.interp(t, rp_t, rp_v[:, i])) for i in range(3))


def Rz(a):
    a = np.radians(a)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def load_scans(bag_dir):
    scans = []
    for mid, topic, typ, ts, b in bio.iter_messages(bag_dir, ["/livox/lidar"]):
        c = bio.decode_custom(b)
        dirs, rng, off = bio.scan_rays(c["points"], fill_missing=True)
        t_mid = c["timebase"] + int(np.median(off))
        yaw, dx, dy = rig_pose(t_mid)
        R = Rz(yaw) @ R_wl0
        o = Rz(yaw) @ t_wl0 + [dx, dy, 0]
        ok = np.isfinite(dirs).all(1)
        dw = dirs[ok] @ R.T
        r = rng[ok]
        hn = np.hypot(dw[:, 0], dw[:, 1])
        az = np.arctan2(dw[:, 1], dw[:, 0])
        pw = o + dw * r[:, None]
        body = (r > 0) & (pw[:, 2] > 0.3) & (pw[:, 2] < 2.2)
        scans.append(dict(t=t_mid, o=o, dw=dw, r=r, hn=hn, az=az, pw_body=pw[body]))
    scans.sort(key=lambda s: s["t"])
    return scans


def free_test(sc, x, y, H):
    """-> 'free' | 'occupied' | None (untestable)"""
    o = sc["o"]
    vx, vy = x - o[0], y - o[1]
    dh = np.hypot(vx, vy)
    if dh < 0.6:
        return None
    a = np.arctan2(vy, vx)
    da = np.abs((sc["az"] - a + np.pi) % (2 * np.pi) - np.pi)
    sel = (da < np.arctan2(0.22, dh)) & (sc["hn"] > 0.05)
    if not sel.any():
        return None
    s = dh / sc["hn"][sel]  # ray length at the person's horizontal distance
    z = o[2] + sc["dw"][sel, 2] * s
    body = (z > 0.35) & (z < H - 0.08)  # near the rig the LiDAR only reaches the head
    if body.sum() < 3:
        return None
    r = sc["r"][sel][body]
    s = s[body]
    through = (r > s + 0.5).sum() + 0.5 * (r == 0).sum()
    hit = (np.abs(r - s) <= 0.5).sum()
    if through + hit < 3:
        return None  # blocked by something closer
    return "free" if (through >= 3 and through >= 0.75 * (through + hit)) else "occupied"


def snap(sc, x, y, H, others):
    P = sc["pw_body"]
    if len(P) == 0:
        return None
    d = np.hypot(P[:, 0] - x, P[:, 1] - y)
    C = P[(d < 1.3) & (P[:, 2] < H + 0.2)]
    for ox, oy in others:
        if len(C):
            C = C[np.hypot(C[:, 0] - ox, C[:, 1] - oy) > 0.45]
    if len(C) < 4:
        return None
    m = np.median(C[:, :2], 0)
    C = C[np.hypot(C[:, 0] - m[0], C[:, 1] - m[1]) < 0.5]
    if len(C) < 4 or C[:, 2].max() < min(1.0, 0.75 * H):
        return None
    m = np.median(C[:, :2], 0)
    v = m - sc["o"][:2]
    return m + 0.08 * v / max(np.linalg.norm(v), 1e-6)  # surface points sit ~8 cm in front of the body centre


# ------------------------------------------------------------------ camera evidence (original YOLO detections, every frame)
CAM = rig["camera"]
K_ = np.array(CAM["K"]); R_wc_ = np.array(CAM["R_wc"]); C_w_ = np.array(CAM["centre_world"])
_DETS = None


def all_dets():
    global _DETS
    if _DETS is None:
        import pickle
        rows = pickle.load(open(os.path.join(D, "tracks", "cache", "dets.pkl"), "rb"))
        t = np.array([r["t"] for r in rows], np.int64)
        b = np.array([r["box"] for r in rows], float)
        c = np.array([r["conf"] for r in rows], float)
        # plus the camera verifier's YOLO26m-seg boxes (sampled frames): far / small people the pose model misses
        vt, vb = [], []
        for f_ in sorted(glob.glob(os.path.join(D, "verify", "camera", "dets", "S0*.json"))):
            for fr in json.load(open(f_))["frames"]:
                for o_ in fr["o"]:
                    vt.append(fr["stamp"]); vb.append(o_[:4])
        if vt:
            t = np.concatenate([t, np.array(vt, np.int64)]); b = np.concatenate([b, np.array(vb, float)])
            c = np.concatenate([c, np.ones(len(vt))])
        o = np.argsort(t, kind="stable")
        _DETS = (t[o], b[o], c[o])
    return _DETS


def cam_frames(bag):
    s = bio.load_schedule(bag)
    return np.array(sorted(m["stamp"] for m in s["messages"] if m["topic"] == "/camera/camera/color/image_raw"), np.int64)


def boxes_at(tf):
    t, b, c = all_dets()
    i0, i1 = np.searchsorted(t, tf - 2_000_000), np.searchsorted(t, tf + 2_000_000)
    return b[i0:i1][c[i0:i1] >= 0.3]


def proj_box(x, y, z0, z1, t, half=0.25):
    """projected bounding box [u0, v0, u1, v1] and depth of a body column at world (x, y), or None behind the camera"""
    yaw, dx, dy = rig_pose(t)
    P = np.array([[x + ox, y + oy, z] for ox, oy in ((half, 0), (-half, 0), (0, half), (0, -half)) for z in (z0, z1)])
    P = (P - [dx, dy, 0]) @ Rz(yaw)  # world -> static rig frame
    pc = (P - C_w_) @ R_wc_
    if (pc[:, 2] < 0.5).any():
        return None, None
    u = K_[0, 0] * pc[:, 0] / pc[:, 2] + K_[0, 2]
    v = K_[1, 1] * pc[:, 1] / pc[:, 2] + K_[1, 2]
    return np.array([u.min(), v.min(), u.max(), v.max()]), float(pc[:, 2].mean())


def head_ground(u, v, zh, t):
    """world (x, y) of the point at height zh on the camera ray through pixel (u, v)"""
    d = R_wc_ @ np.linalg.solve(K_, [u, v, 1.0])
    if abs(d[2]) < 1e-6:
        return None
    s = (zh - C_w_[2]) / d[2]
    if s <= 0:
        return None
    p = C_w_ + s * d
    yaw, dx, dy = rig_pose(t)
    return Rz(yaw)[:2, :2] @ p[:2] + [dx, dy]


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy, 1e-6)


def _inter(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy


# static occluder of the final rig pose: the white basketball stand at the top left (site/hoop_mask.png, base ~ (16, 9.3) m)
from PIL import Image as _Image  # noqa: E402
HOOP = np.asarray(_Image.open(os.path.join(D, "site", "hoop_mask.png"))) > 0
HOOP_DEPTH = 15.3  # camera (optical-axis) depth of the stand's base
T_FINAL = rp.get("move_end_ns", 0)


class CamEvidence:
    """per-sample camera tests against the original detections; others = positions of every tracked person"""

    def __init__(self, bag, people):
        self.ft = cam_frames(bag)
        self.pos = {}
        for p in people:
            S = np.array([s[:3] for s in p["samples"]], float)
            self.pos[p["id"]] = (S[:, 0], S[:, 1], S[:, 2], float(p.get("height_m", 1.7)))

    def frame(self, t):
        k = int(np.searchsorted(self.ft, t))
        best = min((kk for kk in (k - 1, k) if 0 <= kk < len(self.ft)), key=lambda kk: abs(self.ft[kk] - t))
        return self.ft[best] if abs(self.ft[best] - t) <= 30_000_000 else None

    def nearer_boxes(self, pid, t, depth):
        out = []
        for q, (tt, xx, yy, hh) in self.pos.items():
            if q == pid or t < tt[0] or t > tt[-1]:
                continue
            b, d = proj_box(np.interp(t, tt, xx), np.interp(t, tt, yy), 0.0, hh, t)
            if b is not None and d < depth - 0.3:
                out.append(b)
        return out

    def presence(self, pid, t, x, y, Hp, hoop_tag=False):
        """'present' | 'absent' | None (out of view, too small or occluded); 'hoop' (with hoop_tag) behind the stand"""
        tf = self.frame(t)
        if tf is None:
            return None
        b, d = proj_box(x, y, 0.0, Hp, t)
        if b is None:
            return None
        cl = np.clip(b, [0, 0, 0, 0], [1280, 720, 1280, 720])
        area = (b[2] - b[0]) * (b[3] - b[1])
        if (cl[2] - cl[0]) * (cl[3] - cl[1]) < 0.6 * area or cl[3] - cl[1] < 35:
            return None
        if any(_inter(cl, q) > 0.35 * area for q in self.nearer_boxes(pid, t, d)):
            return None
        if d > HOOP_DEPTH - 1.0 and t > T_FINAL:  # behind the basketball stand (final rig pose): YOLO misses them there
            u0, v0, u1, v1 = (int(v) for v in cl)
            if HOOP[v0:v1, u0:u1].sum() > 0.08 * area:
                return "hoop" if hoop_tag else None
        for db in boxes_at(tf):
            if _iou(db, cl) >= 0.25 or (_inter(db, cl) >= 0.6 * (db[2] - db[0]) * (db[3] - db[1]) and db[3] - db[1] >= 0.4 * (cl[3] - cl[1])):
                return "present"
        return "absent"

    def standing_check(self, pid, t, x, y, H, pose_h):
        """for a squat/bend sample: ('stand' | 'low' | None, head-based ground position if the feet are hidden)"""
        tf = self.frame(t)
        if tf is None:
            return None, None, None
        bs, d = proj_box(x, y, 0.0, H, t)
        if bs is None:
            return None, None, None
        bl, _ = proj_box(x, y, 0.0, pose_h, t)
        near = self.nearer_boxes(pid, t, d)
        best, bi = None, 0.15
        for db in boxes_at(tf):
            if abs((db[0] + db[2]) / 2 - (bs[0] + bs[2]) / 2) > 0.6 * (bs[2] - bs[0]):
                continue
            v = max(_iou(db, bs), _iou(db, bl))
            if v > bi and not any(_iou(db, q) > v for q in near):
                best, bi = db, v
        if best is None or best[1] < 3:
            return None, None, None
        top = best[1]
        feet_hidden = best[3] < 712 and any(q[1] < best[3] < q[3] and q[0] < (best[0] + best[2]) / 2 < q[2] for q in near)
        if feet_hidden:
            # legs hidden behind a nearer person: the position came from the cut-off box bottom (too far) and the
            # pose cue from the short box. A squat needs visible legs; take the standing reading from the head.
            g = head_ground((best[0] + best[2]) / 2, top, 0.97 * H, t)
            return "stand", g, "hidden"
        return ("stand" if abs(top - bs[1]) < abs(top - bl[1]) else "low"), None, ("visible" if best[3] < 712 else None)


def lidar_height(sc, x, y):
    P = sc["pw_body"]
    if len(P) == 0:
        return None
    C = P[np.hypot(P[:, 0] - x, P[:, 1] - y) < 0.35]
    return float(C[:, 2].max()) if len(C) >= 5 else None


# identity fixes found by the camera verification (verify/camera): track id -> person id
# S08: the person standing at the bottom-right edge next to the rig from ~29 s to the end is P09 (black hooded
# padded jacket, hood up, white trim: the v7 camera check saw the hood and the white trim from behind). The tracker
# labelled him P10 at 36-44 s while P09's own track drifted away as an untested interp squat. Track P10 of S08 is
# merged into P09 (v7 had merged the other way and rendered a front-facing character there).
ID_MERGE = {"S08": [("P10", "P09")]}
# a later stretch of one track that is another person: {scen: [(from_id, t0_s, t1_s, to_id)]} (s from the first sample)
# S08 81.9 s+: the person in front of the rig on the right was tracked as P02 (grey-green), the original shows the
# light-blue puffer of P11 there (v7b camera check, 330 s)
SEG_RELABEL = {"S08": [("P02", 80.0, 1e9, "P11")]}


def _seg_relabel(tr, scen, t_rec):
    for a, t0, t1, b in SEG_RELABEL.get(scen, []):
        pa = next((q for q in tr["people"] if q["id"] == a), None)
        pb = next((q for q in tr["people"] if q["id"] == b), None)
        if pa is None or pb is None:
            continue
        mv = [x for x in pa["samples"] if t0 <= (x[0] - t_rec) / 1e9 <= t1]
        pa["samples"] = [x for x in pa["samples"] if not t0 <= (x[0] - t_rec) / 1e9 <= t1]
        pb["samples"] = sorted(pb["samples"] + mv, key=lambda x: x[0])
# stationary people whose facing the camera contradicts the track heading (stand samples have no velocity heading):
# scenario -> person -> (t_from_s, t_to_s, centre_xy, radius_m); in that window the person faces away from the rig
# (the original shows the back of the hood all the time)
# Camera-only samples there are also moved by (dx, dy): his feet are below the image, so the head-ray placement put
# him ~0.4 m too far left in the image (offset fitted to the original silhouette at 45 s, v7 check).
FACE_AWAY = {"S08": {"P09": (29.5, 1e9, (1.3, -1.1), 1.0, (0.0, 0.0))}}  # small shuffles (< 0.8 m/s) included
# v8: the fixed (0, -0.4) camera-only offset fitted at 45 s put him too far right at 66-81 s (Isaac's figure slid out of
# the frame, 86 frames where YOLO found only the original). His camera-only / interp samples are now fitted per frame
# to the original detection box instead (BOX_FIT, after the LiDAR tests).

# untested camera-only / interpolated stretches placed beside an occluder the original frames show the person behind:
# {scen: {pid: (t0, t1, (dx, dy), ramp_s)}}, moved after the LiDAR tests (ramped in and out over ramp_s seconds).
# S06 P12 (226.6-231.6 s): an interp hold beside the stand's main pole; the original shows him behind the pole (v7b
# check: Isaac drew him left of it, YOLO found him in 61/62 Isaac frames and in none of the original ones).
POS_FIX = {"S06": {"P12": (7.4, 12.6, (0.0, -0.3), 0.5)}}


# {scen: {pid: (t0, t1, H, half)}}: camera-only / interp samples of a person whose feet are below the image are placed by
# a grid search (+-1.2 m, 5 cm) for the body column (radius `half`, height H) whose clipped projected box best overlaps
# the original YOLO box at that frame (IoU >= 0.6, head inside the box), median-smoothed over 1 s; samples farther than 0.3 s from an
# accepted fit (1.5 s) get the fallback offset.
BOX_FIT = {"S08": {"P09": (29.5, 1e9, 1.78, 0.28, (0.0, -0.4))}}  # last: offset where no fit is near (v7b value)


def _grid_boxes(X, Y, H, t, half):
    """clipped boxes of body columns: width from 4 side points at the feet and at 0.75 H, top from the head-top centre
    (an Isaac person's head is narrow: the column's far top corner sat 50-70 px above the rendered head at 2 m)"""
    yaw, dx, dy = rig_pose(t)
    pts = [(ox, oy, z) for ox, oy in ((half, 0), (-half, 0), (0, half), (0, -half)) for z in (0.0, 0.75 * H)] + [(0, 0, H)]
    P = np.stack([np.stack([X + ox, Y + oy, np.full_like(X, z)], -1) for ox, oy, z in pts], -2)
    pc = ((P - [dx, dy, 0]) @ Rz(yaw) - C_w_) @ R_wc_
    ok = (pc[..., 2] > 0.3).all(-1)
    u = K_[0, 0] * pc[..., 0] / pc[..., 2] + K_[0, 2]
    v = K_[1, 1] * pc[..., 1] / pc[..., 2] + K_[1, 2]
    return np.clip(np.stack([u.min(-1), v.min(-1), u.max(-1), v.max(-1)], -1), [0, 0, 0, 0], [1280, 720, 1280, 720]), ok & (u[..., -1] > -1e5), u[..., -1]


def _iou_many(B, b):
    ix = np.clip(np.minimum(B[:, 2], b[2]) - np.maximum(B[:, 0], b[0]), 0, None)
    iy = np.clip(np.minimum(B[:, 3], b[3]) - np.maximum(B[:, 1], b[1]), 0, None)
    I = ix * iy
    return I / np.maximum((B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) + (b[2] - b[0]) * (b[3] - b[1]) - I, 1.0)


def _box_fit(tr, scen, t_rec):
    fr = None
    for pid, (ta, tb, H, half, fb) in BOX_FIT.get(scen, {}).items():
        if fr is None:
            fr = cam_frames(tr["bag"])
        q = next((q for q in tr["people"] if q["id"] == pid), None)
        if q is None:
            continue
        g = np.arange(-1.2, 1.2 + 1e-6, 0.05)
        fits = []
        for x in q["samples"]:
            t = (x[0] - t_rec) / 1e9
            if not (ta <= t <= tb and x[6] in ("cam", "interp")):
                continue
            tf = fr[np.argmin(np.abs(fr - x[0]))]
            if abs(tf - x[0]) > 30e6:
                continue
            cur, _, _ = _grid_boxes(np.array([x[1]]), np.array([x[2]]), H, x[0], half)
            cands = [b for b in boxes_at(tf) if _iou_many(cur, b)[0] > 0.1 or (b[2] > 1000 and b[3] >= 700 and b[1] > 300)]
            if not cands:
                continue
            GX, GY = np.meshgrid(x[1] + g, x[2] + g)
            B, ok, uh = _grid_boxes(GX.ravel(), GY.ravel(), H, x[0], half)
            best = None
            for b in cands:
                sc = _iou_many(B, b); sc[~ok] = -1
                # the head is inside the box (v8: the fit had put it past the edge). v8.1: a box cut by the image border
                # (only a sleeve or a shoulder in the frame) may have the head beyond that border; v8 rejected every
                # such frame and the fixed fallback then drew head and shoulders inside the image
                lo = -1e9 if b[0] < 3 else b[0] + 15
                hi = 1e9 if b[2] > 1277 else b[2] - 15
                sc[(uh < lo) | (uh > hi)] = -1
                j = int(np.argmax(sc))
                if best is None or sc[j] > best[0]:
                    best = (sc[j], GX.ravel()[j], GY.ravel()[j])
            if best[0] >= 0.6:
                fits.append((x[0], best[1], best[2], best[1] - x[1], best[2] - x[2]))
        if len(fits) < 3:
            fits = [(-1e30, 0.0, 0.0, fb[0], fb[1])] * 3
        F = np.array(fits)
        sm = np.array([np.median(F[np.abs(F[:, 0] - t_) <= 0.5e9, 1:3], 0) for t_ in F[:, 0]])
        dsm = np.array([np.median(F[np.abs(F[:, 0] - t_) <= 0.5e9, 3:5], 0) for t_ in F[:, 0]])
        n = n_hold = 0
        for x in q["samples"]:
            t = (x[0] - t_rec) / 1e9
            if not (ta <= t <= tb and x[6] in ("cam", "interp")):
                continue
            j = np.searchsorted(F[:, 0], x[0])
            near = [k for k in (j - 1, j) if 0 <= k < len(F) and abs(F[k, 0] - x[0]) <= 1.5e9]
            if not near:
                # v8.1: no fit within 1.5 s -> the offset (fit - sample) of the nearest fit in time (within 20 s), so the
                # track keeps its own motion with the last fitted correction; the fixed fallback only beyond that
                k = int(np.argmin(np.abs(F[:, 0] - x[0])))
                held = abs(F[k, 0] - x[0]) <= 20e9
                d_ = dsm[k] if held else fb
                x[1] += float(d_[0]); x[2] += float(d_[1])
                n_hold += int(held)
                continue
            if len(near) == 2:
                w = (x[0] - F[near[0], 0]) / max(F[near[1], 0] - F[near[0], 0], 1)
                x[1], x[2] = (1 - w) * sm[near[0]] + w * sm[near[1]]
            else:
                x[1], x[2] = sm[near[0]]
            x[1], x[2] = float(x[1]), float(x[2])
            n += 1
        print(f"   box fit {scen} {pid}: {len(fits)} frame fits, {n} samples moved, {n_hold} held at the nearest fit offset", flush=True)


def _render_fit(tr, scen):
    """v8.1: per-sample corrections measured on the previous render (tools/render_fit.py -> render_fit.json), applied
    last, by sample stamp; they are relative to the positions this function receives"""
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "render_fit.json")
    if not os.path.exists(p):
        return
    for pid, rows in json.load(open(p)).get(scen, {}).items():
        d = {int(t): (dx, dy) for t, dx, dy in rows}
        q = next((q for q in tr["people"] if q["id"] == pid), None)
        n = 0
        for x in (q["samples"] if q else []):
            if int(x[0]) in d:
                x[1] += d[int(x[0])][0]; x[2] += d[int(x[0])][1]; n += 1
        print(f"   render fit {scen} {pid}: {n} of {len(rows)} samples moved", flush=True)


def _pos_fix(tr, scen, t_rec):
    for pid, (ta, tb, off, ramp) in POS_FIX.get(scen, {}).items():
        for q in tr["people"]:
            if q["id"] != pid:
                continue
            for x in q["samples"]:
                t = (x[0] - t_rec) / 1e9
                if ta <= t <= tb and x[6] in ("cam", "interp"):
                    w = min(1.0, (t - ta) / ramp, (tb - t) / ramp)
                    x[1] += w * off[0]; x[2] += w * off[1]


def _merge_ids(tr, a, b):
    """merge track a into track b: confirmed samples of both, then 20 Hz 'interp' samples across the gaps"""
    A = next((q for q in tr["people"] if q["id"] == a), None)
    B = next((q for q in tr["people"] if q["id"] == b), None)
    if A is None or B is None:
        return
    S = sorted([x for x in A["samples"] + B["samples"] if x[6] != "interp"], key=lambda x: x[0])
    out = []
    for x in S:
        if out and x[0] - out[-1][0] < 25_000_000:
            continue  # both tracks at the same instant: keep the first
        if out and 100_000_000 < x[0] - out[-1][0] < 12e9 and np.hypot(x[1] - out[-1][1], x[2] - out[-1][2]) < 3.0:
            y = out[-1]
            for tt in range(int(y[0]) + 50_000_000, int(x[0]) - 25_000_000, 50_000_000):
                f = (tt - y[0]) / (x[0] - y[0])
                out.append([tt, y[1] + f * (x[1] - y[1]), y[2] + f * (x[2] - y[2]), y[3], 0.0, "stand", "interp"])
        out.append(list(x))
    B["samples"] = out
    tr["people"] = [q for q in tr["people"] if q["id"] != a]


def _face_away(tr, scen, t_rec, shift):
    """FACE_AWAY: heading away from the rig; with shift, also move the camera-only samples (after the LiDAR tests)"""
    for pid, (ta, tb, c, r, off) in FACE_AWAY.get(scen, {}).items():
        for q in tr["people"]:
            if q["id"] != pid:
                continue
            for x in q["samples"]:
                if ta <= (x[0] - t_rec) / 1e9 <= tb and np.hypot(x[1] - c[0], x[2] - c[1]) < r and x[4] < 0.8:
                    if shift and x[6] in ("cam", "interp"):
                        x[1] += off[0]
                        x[2] += off[1]
                    x[3] = float(np.degrees(np.arctan2(x[2], x[1])))


ID_FIX = {"S03": {"P10": "P11"}}  # light-blue puffer man standing behind the squat column was labelled P10


def refine(scen):
    tr = json.load(open(os.path.join(D, "tracks", scen + ".json"), encoding="utf-8"))
    ppl = json.load(open(os.path.join(D, "tracks", "people.json"), encoding="utf-8"))
    for a_, b_ in ID_MERGE.get(scen, []):
        _merge_ids(tr, a_, b_)
    t_rec = min(x[0] for q in tr["people"] for x in q["samples"])
    _seg_relabel(tr, scen, t_rec)
    _face_away(tr, scen, t_rec, shift=False)
    for p in tr["people"]:
        new = ID_FIX.get(scen, {}).get(p["id"])
        if new:
            assert all(q["id"] != new for q in tr["people"]), (scen, new)
            p["id"] = new
            p["height_m"] = ppl.get(new, {}).get("height_m", p.get("height_m"))
    bag_dir = bio.bag_dirs()[tr["bag"]]
    scans = load_scans(bag_dir)
    st = np.array([s["t"] for s in scans], float)
    # positions of lidar-confirmed samples of every person (for 'claimed' points)
    conf = {}
    for p in tr["people"]:
        for s in p["samples"]:
            if s[6] in ("lidar", "both"):
                conf.setdefault(s[0], []).append((p["id"], s[1], s[2]))
    rep = {}
    cev = CamEvidence(tr["bag"], tr["people"])
    for p in tr["people"]:
        H = float(p.get("height_m", 1.7))
        S = [list(s) for s in p["samples"]]
        n = len(S)
        keep = np.ones(n, bool)
        relocated = np.zeros(n, bool)
        stat = dict(samples=n, tested=0, free=0, snapped=0, dropped_free=0, cam_free_kept=0, dropped_interp=0,
                    pose_to_stand=0, head_relocated=0, dropped_cam_absent=0)
        # --- camera check of every camera-only sample (original detections): feet hidden behind a nearer person?
        cam = {}
        for k in range(n):
            if S[k][6] in ("cam", "interp") and np.hypot(S[k][1], S[k][2]) > 3.0:
                Hp = H * {"squat": 0.62, "bend": 0.8}.get(S[k][5], 0.62)
                cam[k] = cev.standing_check(p["id"], S[k][0], S[k][1], S[k][2], H, Hp)
        # --- squat / bend labels: the YOLO pose cue reads a person whose legs are hidden behind someone as squatting.
        # Check with the LiDAR height (body points at the position), else the camera (head height, hidden feet).
        low = [k for k in range(n) if S[k][5] in ("squat", "bend")]
        dec = {}
        for k in low:
            i = int(np.argmin(np.abs(st - S[k][0])))
            zl = lidar_height(scans[i], S[k][1], S[k][2]) if abs(st[i] - S[k][0]) <= 60_000_000 else None
            if zl is not None and zl >= 0.86 * H:
                dec[k] = "stand"
            elif zl is not None and zl <= 0.78 * H:
                dec[k] = "low"
            else:
                dec[k] = cam.get(k, (None,))[0]
        k = 0
        while k < len(low):  # decide per contiguous low run by majority (undecided samples follow the run)
            j = k
            while j + 1 < len(low) and low[j + 1] == low[j] + 1:
                j += 1
            run = low[k:j + 1]
            votes = [dec[q] for q in run if dec[q]]
            if votes and votes.count("stand") > 0.5 * len(votes):
                for q in run:
                    S[q][5] = "stand"
                    stat["pose_to_stand"] += 1
            k = j + 1
        # --- camera-only runs: where the feet are hidden the feet-based position is too far; re-place the run from the
        # head (offsets interpolated between hidden-feet anchors and visible-feet anchors with zero offset)
        k = 0
        while k < n:
            if S[k][6] not in ("cam", "interp"):
                k += 1
                continue
            j = k
            while j + 1 < n and S[j + 1][6] in ("cam", "interp") and S[j + 1][0] - S[j][0] <= 75_000_000:
                j += 1
            anc = []
            for q in range(k, j + 1):
                c = cam.get(q)
                if not c or c[2] is None:
                    continue
                if c[2] == "visible":
                    anc.append((q, 0.0, 0.0))
                elif c[1] is not None:
                    dx_, dy_ = c[1][0] - S[q][1], c[1][1] - S[q][2]
                    if np.hypot(dx_, dy_) < 3.5 and np.hypot(*c[1]) > 2.5:
                        anc.append((q, dx_, dy_))
            if sum(1 for a_ in anc if a_[1] or a_[2]) >= 3:
                qi = np.array([a_[0] for a_ in anc], float)
                ox = np.array([a_[1] for a_ in anc]); oy = np.array([a_[2] for a_ in anc])
                for q in range(k, j + 1):
                    dx_, dy_ = float(np.interp(q, qi, ox)), float(np.interp(q, qi, oy))
                    out_ = max(qi[0] - q, q - qi[-1], 0.0)  # outside the anchors: fade out over 0.5 s
                    if out_ > 0:
                        w_ = max(0.0, 1.0 - out_ / 10.0)
                        dx_, dy_ = dx_ * w_, dy_ * w_
                    if dx_ or dy_:
                        S[q][1] += dx_; S[q][2] += dy_
                        relocated[q] = True
                        stat["head_relocated"] += 1
            k = j + 1
        # interp runs
        runs, k = [], 0
        while k < n:
            if S[k][6] == "interp":
                j = k
                while j + 1 < n and S[j + 1][6] == "interp" and S[j + 1][0] - S[j][0] <= 75_000_000:
                    j += 1
                runs.append((k, j))
                k = j + 1
            else:
                k += 1
        long_interp = np.zeros(n, bool)
        for a, b in runs:
            if (S[b][0] - S[a][0]) / 1e9 > 1.0:
                long_interp[a:b + 1] = True
        snapped = np.zeros(n, bool)
        for k, s in enumerate(S):
            if s[6] not in ("cam", "interp"):
                continue
            if s[6] == "interp" and not long_interp[k]:
                continue
            i = int(np.argmin(np.abs(st - s[0])))
            if abs(st[i] - s[0]) > 60_000_000:
                continue
            Hp = H * {"squat": 0.62, "bend": 0.8}.get(s[5], 1.0)  # body height in this pose
            res = free_test(scans[i], s[1], s[2], Hp)
            if res is None:
                continue
            stat["tested"] += 1
            if res == "occupied":
                continue
            stat["free"] += 1
            others = [(x, y) for pid, x, y in conf.get(s[0], []) if pid != p["id"]]
            m = snap(scans[i], s[1], s[2], Hp, others)
            if m is not None and np.hypot(m[0] - s[1], m[1] - s[2]) < 1.3:
                S[k][1], S[k][2] = float(m[0]), float(m[1])
                S[k][6] = "snap"
                snapped[k] = True
                stat["snapped"] += 1
            elif s[6] == "interp":
                keep[k] = False
                stat["dropped_free"] += 1
            else:
                stat["cam_free_kept"] += 1  # the camera sees this person; make_bag keeps the recorded LiDAR there
        # interp runs: the original camera must see the person where it is in view and unoccluded
        for a, b in runs:
            if (S[b][0] - S[a][0]) / 1e9 < 0.3:
                continue
            res = []
            for q in range(a, b + 1):
                if keep[q] and not snapped[q]:
                    Hp = H * {"squat": 0.62, "bend": 0.8}.get(S[q][5], 1.0)
                    res.append((q, cev.presence(p["id"], S[q][0], S[q][1], S[q][2], Hp, hoop_tag=True)))
            hoop = [r for _, r in res if r == "hoop"]
            res = [(q, None if r == "hoop" else r) for q, r in res]
            tested = [r for _, r in res if r]
            # (v7 dropped long holds behind the basketball stand here; the v7 camera check showed that the original
            # frames do show S06 P12 behind the stand at 228-231.5 s, so such runs are kept: the stand is pasted over)
            if len(tested) >= 3 and tested.count("absent") >= 0.75 * len(tested):
                for q, _ in res:
                    keep[q] = False
                    stat["dropped_cam_absent"] += 1
        # long interp runs of a moving person that stayed untested: drop
        for a, b in runs:
            if not long_interp[a]:
                continue
            seg = slice(a, b + 1)
            disp = np.hypot(S[b][1] - S[a][1], S[b][2] - S[a][2])
            if disp > 0.8:
                untested = [q for q in range(a, b + 1) if keep[q] and not snapped[q]]
                for q in untested:
                    keep[q] = False
                stat["dropped_interp"] += len(untested)
            del seg
        # smooth snapped runs (5-sample median) so that the body does not jitter
        X = np.array([[s[1], s[2]] for s in S])
        for k in np.nonzero(snapped | relocated)[0]:
            r_ = 4 if relocated[k] else 2
            lo, hi = max(k - r_, 0), min(k + r_ + 1, n)
            w = [q for q in range(lo, hi) if keep[q]]
            X[k] = np.median(X[w], 0)
        for k in np.nonzero(snapped | relocated)[0]:
            S[k][1], S[k][2] = float(X[k, 0]), float(X[k, 1])
        S = [s for s, kp in zip(S, keep) if kp]
        # remove implausible steps (> 3.5 m/s between neighbouring samples; snap / relocation edges): ramp over 0.45 s
        for _ in range(3):
            fixed = 0
            for i in range(len(S) - 1):
                dt_ = (S[i + 1][0] - S[i][0]) / 1e9
                if dt_ > 0.075 or np.hypot(S[i + 1][1] - S[i][1], S[i + 1][2] - S[i][2]) <= 3.5 * dt_:
                    continue
                a_, b_ = i, i + 1
                while a_ > 0 and i - a_ < 4 and S[a_][0] - S[a_ - 1][0] <= 75_000_000:
                    a_ -= 1
                while b_ < len(S) - 1 and b_ - i < 5 and S[b_ + 1][0] - S[b_][0] <= 75_000_000:
                    b_ += 1
                for q in range(a_ + 1, b_):
                    w_ = (q - a_) / (b_ - a_)
                    S[q][1] = (1 - w_) * S[a_][1] + w_ * S[b_][1]
                    S[q][2] = (1 - w_) * S[a_][2] + w_ * S[b_][2]
                fixed += 1
            if not fixed:
                break
        segs = []
        for s in S:
            if segs and s[0] - segs[-1][1] <= 75_000_000:
                segs[-1][1] = s[0]
            else:
                segs.append([s[0], s[0]])
        segs = [g for g in segs if g[1] - g[0] >= 150_000_000]  # < 0.2 s blips are not shown
        S = [s for s in S if any(g[0] <= s[0] <= g[1] for g in segs)]
        p["samples"] = S
        p["segments"] = segs
        stat["kept"] = len(S)
        stat["segments"] = len(segs)
        rep[p["id"]] = stat
    tr["people"] = [p for p in tr["people"] if p["samples"]]
    _box_fit(tr, scen, t_rec)
    _face_away(tr, scen, t_rec, shift=True)
    _pos_fix(tr, scen, t_rec)
    _render_fit(tr, scen)
    tr["refined"] = "refine_tracks.py: free-space test vs original LiDAR, snapping, presence segments"
    json.dump(tr, open(os.path.join(OUT, scen + ".json"), "w", encoding="utf-8"), ensure_ascii=False)
    return rep


if __name__ == "__main__":
    sc = sys.argv[1:] or [f"S0{i}" for i in range(1, 10)]
    rf = os.path.join(OUT, "refine_report.json")
    allrep = json.load(open(rf, encoding="utf-8")) if os.path.exists(rf) else {}
    for s in sc:
        r = refine(s)
        allrep[s] = r
        tot = {k: sum(v[k] for v in r.values()) for k in ("samples", "tested", "free", "snapped", "dropped_free", "cam_free_kept", "dropped_interp", "pose_to_stand", "head_relocated", "dropped_cam_absent", "kept")}
        print(s, tot, flush=True)
        for pid, v in r.items():
            if v["free"] or v["dropped_interp"] or v["segments"] > 1 or v["pose_to_stand"] or v["dropped_cam_absent"]:
                print("   ", pid, v)
    json.dump(allrep, open(rf, "w", encoding="utf-8"), indent=1)
