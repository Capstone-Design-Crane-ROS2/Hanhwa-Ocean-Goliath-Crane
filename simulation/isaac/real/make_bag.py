"""Assemble the Isaac version of one real bag: same topics, QoS, message order, record times, stamps and
metadata as the original (real/bagio_real.py), with
  * /camera/camera/color/image_raw : the Isaac render at the original stamp (out/real/<bag>/frames), with the
    original frame's auto-exposure gain applied (median linear ratio on pixels where both agree = background);
  * /livox/lidar + /livox/points   : each original scan's own rays (directions, point times, point order, count);
    original returns on people are replaced by the Isaac result along the same ray (Isaac person hit from the
    dense RTX lidar, else the ground behind), Isaac people add returns where the original ray hit the background;
    everything else (ground, structures, the white cart and chair, sky = no return) stays exactly as recorded;
  * /camera/camera/color/camera_info, /tf_static : the original messages (same calibration as the Isaac sensors).

  python real/make_bag.py S05 [--keep-frames]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
import bagio_real as bio  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("scenario")
ap.add_argument("--isaac", default=None, help="Isaac render dir (default out/real/<bag>)")
ap.add_argument("--out", default=None, help="output bag dir (default out/real_bags/<scenario folder>/<bag>/bag)")
ap.add_argument("--keep-frames", action="store_true")
args = ap.parse_args()

ROOT = os.path.dirname(D)
_trp = os.path.join(D, "tracks_refined", args.scenario + ".json")  # refine_tracks.py output (segments, LiDAR snap)
tr = json.load(open(_trp if os.path.exists(_trp) else os.path.join(D, "tracks", args.scenario + ".json"), encoding="utf-8"))
bag = tr["bag"]
bag_dir = bio.bag_dirs()[bag]
sched = bio.load_schedule(bag)
isaac = args.isaac or os.path.join(ROOT, "out", "real", bag)
scen_folder = os.path.basename(os.path.dirname(os.path.dirname(os.path.normpath(bag_dir))))
out = args.out or os.path.join(ROOT, "out", "real_bags", scen_folder, bag, "bag")
rig = json.load(open(os.path.join(D, "rig_real.json")))
R_wl0 = np.array(rig["R_wl"]); t_wl0 = np.array(rig["t_wl"])
rp = json.load(open(os.path.join(D, "rig_pose.json"))) if os.path.exists(os.path.join(D, "rig_pose.json")) else {"poses": []}
rp_t = np.array([p["t_ns"] for p in rp["poses"]], float)
rp_v = np.array([[p["yaw_deg"], p["dx"], p["dy"]] for p in rp["poses"]], float) if rp["poses"] else np.zeros((0, 3))


def rig_pose(t):
    if len(rp_t) == 0 or t > rp_t[-1]:
        return 0.0, 0.0, 0.0
    return tuple(float(np.interp(t, rp_t, rp_v[:, i])) for i in range(3))


def Rz(a):
    a = np.radians(a)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


# people at time t
# confirmed = the LiDAR saw this person at that time (track src lidar/both, or snapped onto LiDAR points). Only
# confirmed people replace original returns / add Isaac returns; near unconfirmed ones (camera-only, interpolated)
# the recorded LiDAR is kept as it is, because the real sensor's view is the reference there.
people = []
for p in tr["people"]:
    S = np.array([s[:3] for s in p["samples"]], float)
    cf = np.array([s[6] in ("lidar", "both", "snap") for s in p["samples"]], float)
    segs = p.get("segments") or [[S[0, 0], S[-1, 0]]]
    people.append((p["id"], S, cf, segs, float(p.get("height_m", 1.7))))


def people_at(t):
    """-> (n, 5) x, y, height, confirmed, person index"""
    out_ = []
    for n_, (pid, S, cf, segs, h) in enumerate(people):
        if any(g0 - 5e7 <= t <= g1 + 5e7 for g0, g1 in segs):
            k = int(np.argmin(np.abs(S[:, 0] - t)))
            out_.append((np.interp(t, S[:, 0], S[:, 1]), np.interp(t, S[:, 0], S[:, 2]), h, cf[k], n_))
    return np.array(out_).reshape(-1, 5)


# Isaac person hits (world), 3 sub-steps per scan
H = dict(np.load(os.path.join(isaac, "person_hits.npz")))  # arrays loaded once (npz members re-read on every access)
offs = np.concatenate([[0], np.cumsum(H["n"])])
hits_by_scan = {}
for k in range(len(H["t"])):
    hits_by_scan.setdefault(int(H["scan"][k]), []).append((int(H["t"][k]), H["p"][offs[k]:offs[k + 1]].astype(np.float64)))

rng = np.random.default_rng(1119)
pool_person, pool_ground = [], {}
pool_by_person = {}  # person index -> recent reflectivities of that person's own original returns
ANG_TOL = np.radians(0.32)
stats = dict(scans=0, kept=0, person_replaced_by_isaac=0, person_to_ground=0, person_to_none=0, isaac_added=0)


def lin(x):
    x = x / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def srgb(x):
    x = np.clip(x, 0, 1)
    return 255 * np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def emulate(custom):
    p = custom["points"]
    tb = custom["timebase"]
    dirs, rng_, off = bio.scan_rays(p, fill_missing=True)
    t_mid = tb + int(np.median(off))
    yaw, dx, dy = rig_pose(t_mid)
    R = Rz(yaw) @ R_wl0
    o = Rz(yaw) @ t_wl0 + [dx, dy, 0]
    ok_dir = np.isfinite(dirs).all(1)
    dw = np.where(ok_dir[:, None], dirs, 0) @ R.T
    ret = rng_ > 0
    pw = o + dw * rng_[:, None]
    # ground behind every ray
    with np.errstate(divide="ignore", invalid="ignore"):
        r_g = np.where(dw[:, 2] < -0.01, o[2] / -dw[:, 2], np.inf)
    r_g[~ok_dir] = np.inf
    # original returns on people
    P = people_at(t_mid)
    person = np.zeros(len(p), bool)
    refl = p["reflectivity"]
    for k_, (x, y, h, c, pi) in enumerate(P):
        if c:
            mk = ret & (np.hypot(pw[:, 0] - x, pw[:, 1] - y) < 0.65) & (pw[:, 2] > 0.04) & (pw[:, 2] < h + 0.25)
            person |= mk
            if mk.sum() == 0 and np.hypot(x - o[0], y - o[1]) > 6.0:
                # the real sensor got nothing from this person in this scan (occluded / too far / between lines):
                # the Isaac person adds nothing either (these were the leftover far phantoms)
                P[k_, 3] = 0
            if mk.sum() >= 3:
                L_ = pool_by_person.setdefault(int(pi), [])
                L_.extend(refl[mk].tolist())
                del L_[:-400]
    if person.any():
        pool_person.extend(refl[person][:: max(1, person.sum() // 50)].tolist())
        del pool_person[:-5000]
    gnd = ret & ~person & (pw[:, 2] < 0.12)
    if gnd.any():
        b = np.minimum((rng_[gnd] / 2).astype(int), 40)
        for bi in np.unique(b):
            L = pool_ground.setdefault(int(bi), [])
            L.extend(refl[gnd][b == bi][::7].tolist())
            del L[:-3000]
    # Isaac hits along these rays, sub-step nearest in time
    r_is = np.full(len(p), np.inf)
    subs = hits_by_scan.get(int(custom["stamp_ns"]), [])
    if subs:
        ts_ = np.array([s[0] for s in subs])
        ti = tb + off.astype(np.int64)
        which = np.argmin(np.abs(ti[:, None] - ts_[None]), 1)
        for k, (tk, Pk) in enumerate(subs):
            if len(Pk) and len(P):  # hits on unconfirmed people are not added (see people_at)
                dd = np.hypot(Pk[:, None, 0] - P[None, :, 0], Pk[:, None, 1] - P[None, :, 1])
                Pk = Pk[P[np.argmin(dd, 1), 3] > 0]
            elif len(Pk):
                Pk = Pk[:0]
            if len(Pk) == 0:
                continue
            v = Pk - o
            rk = np.linalg.norm(v, axis=1)
            tree = cKDTree(v / rk[:, None])
            sel = np.nonzero((which == k) & ok_dir)[0]
            if len(sel) == 0:
                continue
            dist, j = tree.query(dw[sel], distance_upper_bound=2 * np.sin(ANG_TOL / 2))
            m = np.isfinite(dist)
            r_is[sel[m]] = rk[j[m]]
    # safety: a person the real sensor saw but for whom Isaac produced no hit along these rays keeps its real returns
    # (an Isaac person missing from the render must never make a real person vanish)
    fin = np.isfinite(r_is)
    pis = o + dw[fin] * r_is[fin, None] if fin.any() else np.zeros((0, 3))
    ownerL = np.zeros(len(p), bool)
    for x, y, h, c, pi in P:
        if not c:
            continue
        mk = person & (np.hypot(pw[:, 0] - x, pw[:, 1] - y) < 0.65)
        near_is = np.hypot(pis[:, 0] - x, pis[:, 1] - y) < 0.65
        n_is = int(near_is.sum())
        if people[int(pi)][0].startswith("L") and mk.sum() >= 3:
            # v8: an L person re-ranged on only part of its rays, or onto an Isaac body off the real one, splits the
            # real cluster in two below the cluster size (S08/S09 vanished L clusters 61/34 against 0 untouched):
            # such a person keeps all its real returns in this scan
            off_ = np.hypot(*(np.median(pis[near_is, :2], 0) - np.median(pw[mk, :2], 0))) if n_is >= 3 else 9.0
            if n_is < 0.6 * mk.sum() or off_ > 0.35:
                person &= ~mk
                stats["L_kept_split"] = stats.get("L_kept_split", 0) + int(mk.sum())
                continue
        # v7: also when Isaac has only a few hits there (< 30 % of the real returns): those formed no cluster, and the
        # real person vanished (S08/S09 LiDAR-only people: 268/237 vanished clusters in v6 against 93/70 in v2)
        if mk.any() and n_is < max(1, 0.3 * mk.sum()):
            person &= ~mk
            stats["person_kept_few_isaac_hits"] = stats.get("person_kept_few_isaac_hits", 0) + int(mk.sum())
        elif people[int(pi)][0].startswith("L"):
            ownerL |= mk
    r_bg = np.where(ret & ~person, rng_, r_g)
    isaac_hit = np.isfinite(r_is) & (r_is < r_bg - 0.15)
    # LiDAR-only people (L..) only re-range their own real returns: no returns are added where the real rays went
    # past them (their isolated phantoms and the extra body of the near-rig L01 were such additions), and their real
    # returns without an Isaac hit stay as recorded instead of turning into ground
    if len(P) and isaac_hit.any():
        isL = np.array([people[int(q)][0].startswith("L") for q in P[:, 4]])
        if isL.any():
            idx = np.nonzero(isaac_hit & ~person)[0]
            pn = o + dw[idx] * r_is[idx, None]
            nn = np.argmin(np.hypot(pn[:, None, 0] - P[None, :, 0], pn[:, None, 1] - P[None, :, 1]), 1)
            dropL = idx[isL[nn]]
            isaac_hit[dropL] = False
            stats["isaac_not_added_L"] = stats.get("isaac_not_added_L", 0) + len(dropL)
    keepL = ownerL & ~isaac_hit
    person &= ~keepL
    stats["L_real_kept"] = stats.get("L_real_kept", 0) + int(keepL.sum())
    new_r = rng_.copy()
    new_refl = refl.copy()
    new_tag = p["tag"].copy()
    a = isaac_hit
    new_r[a] = r_is[a]
    na = a & ~person
    if na.any():
        # added returns take the reflectivity of that same person's real returns (nearest person to the new point)
        idx_na = np.nonzero(na)[0]
        pn = o + dw[idx_na] * r_is[idx_na, None]
        near = np.argmin(np.hypot(pn[:, None, 0] - P[None, :, 0], pn[:, None, 1] - P[None, :, 1]), 1) if len(P) else None
        for j_, i_ in enumerate(idx_na):
            L_ = pool_by_person.get(int(P[near[j_], 4])) if near is not None else None
            if L_ and len(L_) >= 10:
                new_refl[i_] = L_[rng.integers(len(L_))]
            else:
                new_refl[i_] = pool_person[rng.integers(len(pool_person))] if pool_person else 20
    new_tag[a] = 0
    to_g = person & ~a & np.isfinite(r_g) & (r_g < 80)
    new_r[to_g] = r_g[to_g]
    # ground behind a removed person: height and reflectivity of a real ground return nearby (the plane z = 0 alone
    # is too flat and the range-binned pool too bright)
    gi = np.nonzero(gnd)[0]
    gtree = cKDTree(pw[gi, :2]) if len(gi) >= 8 else None
    for i in np.nonzero(to_g)[0]:
        done = False
        if gtree is not None:
            pg = o + dw[i] * r_g[i]
            dd, jj = gtree.query(pg[:2], k=8, distance_upper_bound=1.5)
            jj = jj[np.isfinite(dd)]
            if len(jj):
                g_ = gi[jj[rng.integers(len(jj))]]
                zg = pw[g_, 2]
                if dw[i, 2] < -0.01:
                    new_r[i] = (o[2] - zg) / -dw[i, 2]
                new_refl[i] = refl[g_]
                done = True
        if not done:
            L = pool_ground.get(min(int(r_g[i] / 2), 40)) or pool_ground.get(max(pool_ground, default=0)) or [12]
            new_refl[i] = L[rng.integers(len(L))]
    new_tag[to_g] = 0
    to_n = person & ~a & ~to_g
    new_r[to_n] = 0
    new_refl[to_n] = 0
    new_tag[to_n] = 0
    q = p.copy()
    xyz = np.where((new_r > 0)[:, None], np.nan_to_num(dirs) * new_r[:, None], 0.0).astype(np.float32)
    changed = a | to_g | to_n
    q["x"][changed], q["y"][changed], q["z"][changed] = xyz[changed, 0], xyz[changed, 1], xyz[changed, 2]
    q["reflectivity"] = new_refl
    q["tag"] = new_tag
    stats["scans"] += 1
    stats["kept"] += int((~changed).sum())
    stats["person_replaced_by_isaac"] += int((a & person).sum())
    stats["isaac_added"] += int(na.sum())
    stats["person_to_ground"] += int(to_g.sum())
    stats["person_to_none"] += int(to_n.sum())
    return q


frames = os.path.join(isaac, "frames")
gains = []
# near-rig static objects (white chair, cart) are part of the photographed plates of the steady early rig poses;
# they stand between the camera and the people behind them, so their plate pixels are put back over the render
import cv2  # noqa: E402
occl = []
for sg in rp.get("sites", []):
    pf = os.path.join(D, "site", f"plate_{sg['name'].lower()}.png")
    if not os.path.exists(pf):
        continue
    P = np.asarray(Image.open(pf)).astype(np.float32)
    m = (P.mean(-1) > 150) & (P.max(-1) - P.min(-1) < 50)
    m[: int(720 * 0.45)] = False
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    keep = np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 1500])
    keep = cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    occl.append((sg["t0_ns"], sg["t1_ns"], keep, lin(P)))
n_occl = 0
n_move = 0
n_hoop = 0
# basketball stand of the final rig pose (site/hoop_mask.png): put back over people standing behind it
import refine_tracks as rt  # noqa: E402  (projection helpers)
_pp = os.path.join(D, "site", f"plate_{args.scenario.lower()}.png")
HOOP_M = rt.HOOP
HOOP_A = cv2.GaussianBlur(cv2.dilate(HOOP_M.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 0.8)
HOOP_PL = lin(np.asarray(Image.open(_pp).convert("RGB")).astype(np.float32)) if os.path.exists(_pp) else None
_hb = np.array([0, 0, 160, 130])
# the white ball bag on the stand base (final rig pose): the plate's copy of it fired YOLO as a false "person" in
# S06 (conf ~0.4) where the recorded frame did not; it is static background, so the recorded pixels are used there
# whenever no recorded person (tracks/cache/dets.pkl) and no Isaac person is in that corner
BB = (0, 35, 80, 120)
n_bb = 0
_bbw = np.zeros((720, 1280), np.float32)
_bbw[BB[1]:BB[3], BB[0]:BB[2]] = 1
_bbw = cv2.GaussianBlur(_bbw, (0, 0), 3)[..., None]


def hoop_needed(t):
    """a person behind the stand overlaps it, and nobody in front of it does"""
    behind = False
    for pid, S, cf, segs, h in people:
        if pid.startswith("L") or not any(g0 - 5e7 <= t <= g1 + 5e7 for g0, g1 in segs):
            continue
        b, dep = rt.proj_box(np.interp(t, S[:, 0], S[:, 1]), np.interp(t, S[:, 0], S[:, 2]), 0.0, h, t)
        if b is None or rt._inter(b, _hb) <= 0:
            continue
        if dep < rt.HOOP_DEPTH - 0.3:
            return False
        behind = True
    return behind
# never overwrite a bag with a partial render
_need = [m_["stamp"] for m_ in sched["messages"] if m_["topic"] == "/camera/camera/color/image_raw"]
_miss = [t_ for t_ in _need if not os.path.exists(os.path.join(frames, f"{t_}.png"))]
if _miss:
    sys.exit(f"make_bag: {len(_miss)} of {len(_need)} Isaac frames missing in {frames}; bag not written")
# a render that died part way leaves new frames next to the previous run's: isaac_run.json is written last
_run = os.path.join(isaac, "isaac_run.json")
_newest = max(os.path.getmtime(os.path.join(frames, f"{t_}.png")) for t_ in _need)
if not os.path.exists(_run) or _newest > os.path.getmtime(_run) + 5:
    sys.exit(f"make_bag: frames in {frames} are newer than isaac_run.json (render did not finish); bag not written")

T_CHAIR_GONE = rp.get("recording_start_ns", 0) + int(46.5e9)  # README: white chair removed 0:44-0:46
_yolo = {}


def people_mask_orig(og):
    """recorded people (YOLO11x-seg) in the original frame, dilated"""
    if "m" not in _yolo:
        from ultralytics import YOLO
        _yolo["m"] = YOLO(os.path.join(D, "site", "models", "yolo11x-seg.pt"))
    r = _yolo["m"].predict(og[..., ::-1].copy(), classes=[0], conf=0.2, retina_masks=True, verbose=False)[0]
    m = np.zeros(og.shape[:2], np.uint8)
    if r.masks is not None:
        m = (r.masks.data.cpu().numpy().max(0) > 0.5).astype(np.uint8)
        if m.shape != og.shape[:2]:
            m = cv2.resize(m, (og.shape[1], og.shape[0]), interpolation=cv2.INTER_NEAREST)
    return cv2.dilate(m, np.ones((15, 15), np.uint8)) > 0


def white_board_mask(og):
    """white cart/chair right in front of the rig (bright, unsaturated, large, reaching the lower/right border)"""
    P = og.astype(np.float32)
    H_, W_ = P.shape[:2]
    m = (P.mean(-1) > 150) & (P.max(-1) - P.min(-1) < 50)
    m[: int(H_ * 0.45)] = False
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    ids = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 1500 and
           (st[i, cv2.CC_STAT_TOP] + st[i, cv2.CC_STAT_HEIGHT] >= H_ * 0.85 or st[i, cv2.CC_STAT_LEFT] + st[i, cv2.CC_STAT_WIDTH] >= W_ - 12)]
    keep = np.isin(lab, ids).astype(np.uint8)
    if keep.any():  # shaded lower part of the board: grow into weaker white inside the strong parts' column span
        weak = ((P.mean(-1) > 105) & (P.max(-1) - P.min(-1) < 45)).astype(np.uint8)
        ys, xs = np.nonzero(keep)
        box = np.zeros_like(weak)
        box[ys.min():, max(xs.min() - 10, 0):xs.max() + 11] = 1
        weak = cv2.morphologyEx(weak & box, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) | keep
        _, lab2 = cv2.connectedComponents(weak)
        keep = np.isin(lab2, np.unique(lab2[keep > 0])).astype(np.uint8)
    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    low = H_ - 1 - np.argmax(keep[::-1] > 0, axis=0)
    for x in np.nonzero(keep.any(0) & (low >= int(H_ * 0.88)))[0]:
        keep[low[x]:, x] = 1
    return cv2.dilate(keep, np.ones((3, 3), np.uint8)) > 0


w = bio.RealBagWriter(out, sched)
pending = {}
# v8: YOLO training labels from the per-person instance maps (_i.png, run_real): visible pixels of each Isaac person in
# the FINAL image (minus everything pasted over it: near-rig occluders, the stand, the recorded ball-bag corner, and on
# moving-rig frames everything but the pasted people) -> labels_isaac.json beside the bag
_pi = os.path.join(frames, "person_index.json")
PID_OF = {v: k for k, v in json.load(open(_pi)).items()} if os.path.exists(_pi) else {}
labels = {}
n_lab_missing = 0


def frame_labels(inst, vis):
    L = []
    for k in np.unique(inst):
        if k == 0 or int(k) not in PID_OF:
            continue
        m = inst == k
        mv = m & vis
        n_all, n = int(m.sum()), int(mv.sum())
        if n < 30:
            continue
        ys, xs = np.nonzero(mv)
        L.append([PID_OF[int(k)], int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1, n, round(n / n_all, 3)])
    return L
n_img_missing = 0
for mid, topic, typ, ts, b in bio.iter_messages(bag_dir):
    if topic == "/camera/camera/color/image_raw":
        d = bio.decode_image(b)
        fp = os.path.join(frames, f"{d['stamp_ns']}.png")
        if os.path.exists(fp):
            im = lin(np.asarray(Image.open(fp)).astype(np.float32))
            og = lin(d["image"].astype(np.float32))
            sa, so = im[::4, ::4].reshape(-1, 3), og[::4, ::4].reshape(-1, 3)
            m = (np.abs(so - sa).sum(1) < 0.25 * np.maximum(sa.sum(1), 1e-3)) & (sa.sum(1) > 0.02)
            g = np.clip(np.median(so[m] / np.maximum(sa[m], 1e-4), 0), 0.7, 1.4) if m.sum() > 500 else np.ones(3)
            gains.append(g.tolist())
            vis = np.ones(im.shape[:2], bool)
            for t0o, t1o, mk, PL in occl:
                if t0o <= d["stamp_ns"] < t1o:
                    im = np.where(mk[..., None], PL / np.maximum(g, 1e-3), im)  # plate already has the recorded exposure
                    vis &= ~mk.astype(bool)
                    n_occl += 1
            mp = fp[:-4] + "_m.png"
            if HOOP_PL is not None and d["stamp_ns"] > rt.T_FINAL and not os.path.exists(mp) and hoop_needed(d["stamp_ns"]):
                # the basketball stand (part of the plate) stands in front of the people behind it
                # soft edge: the binary mask left stair-step notches of the Isaac person along the slanted pole
                pp = fp[:-4] + "_p.png"
                reg = (cv2.dilate((np.asarray(Image.open(pp)) > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)                     if os.path.exists(pp) else np.ones(HOOP_M.shape, bool)  # only where an Isaac person is drawn
                a_ = HOOP_A * reg
                im = im * (1 - a_[..., None]) + (HOOP_PL / np.maximum(g, 1e-3)) * a_[..., None]
                vis &= ~(a_ > 0.5)
                n_hoop += 1
            if d["stamp_ns"] > rt.T_FINAL and not os.path.exists(mp):
                # v8.1: the recorded corner is used in every static-rig frame. Isaac people stay on top (their soft
                # mask), and where a recorded person stands in the corner (YOLO-seg, dilated) the plate is kept.
                # v8 skipped the whole corner whenever anybody stood there, and the plate's copy of the bag fired YOLO
                # as a person in S07 (40 frames, 0 corner pastes in that bag).
                pp = fp[:-4] + "_p.png"
                w_ = _bbw[..., 0].copy()
                if os.path.exists(pp):
                    ip = np.asarray(Image.open(pp))
                    ip = (ip.max(-1) if ip.ndim == 3 else ip) > 0
                    w_ *= 1 - cv2.GaussianBlur(cv2.dilate(ip.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 0.8)
                rec_there = any(rt._inter(q, (BB[0] - 10, BB[1] - 10, BB[2] + 10, BB[3] + 10)) > 0 for q in rt.boxes_at(d["stamp_ns"]))
                if rec_there:
                    w_ *= 1 - cv2.GaussianBlur(people_mask_orig(d["image"]).astype(np.float32), (0, 0), 2)
                im = im * (1 - w_[..., None]) + (og / np.maximum(g, 1e-3)) * w_[..., None]
                vis &= ~(w_ > 0.5)
                n_bb += 1
            iso = srgb(im * g).round().astype(np.uint8)
            if os.path.exists(mp):
                # moving rig (orthophoto ground, which flattens upright objects): keep the recorded background,
                # fill where recorded people stood from the render, paste the Isaac people on top
                og8 = d["image"]
                ogf, isf = og8.astype(np.float32), iso.astype(np.float32)
                hole = people_mask_orig(og8)
                # the hole is inpainted from the recorded background around it (the render-based fill left bright
                # person-shaped halos where the pasted Isaac person sat beside the removed one)
                fill = cv2.inpaint(og8, hole.astype(np.uint8), 9, cv2.INPAINT_TELEA).astype(np.float32)
                Ah = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 3)[..., None]
                comp = ogf * (1 - Ah) + fill * Ah
                pm = cv2.GaussianBlur((np.asarray(Image.open(mp)) > 0).astype(np.float32), (3, 3), 0.8)
                if d["stamp_ns"] < T_CHAIR_GONE:
                    pm[white_board_mask(og8)] = 0.0  # the white board stands in front of everybody
                    comp = np.where(white_board_mask(og8)[..., None], ogf, comp)
                comp = comp * (1 - pm[..., None]) + isf * pm[..., None]
                iso = np.clip(comp, 0, 255).round().astype(np.uint8)
                vis &= pm > 0.5
                n_move += 1
            d["image"] = iso
            ip = fp[:-4] + "_i.png"
            if os.path.exists(ip):
                labels[str(d["stamp_ns"])] = frame_labels(np.asarray(Image.open(ip)), vis)
            else:
                n_lab_missing += 1
        else:
            n_img_missing += 1
        b = bio.reencode(typ, d)
    elif topic == "/livox/lidar":
        d = bio.decode_custom(b)
        d["points"] = emulate(d)
        pending[d["stamp_ns"]] = (d["timebase"], d["points"])
        b = bio.reencode(typ, d)
    elif topic == "/livox/points":
        d = bio.decode_pointcloud2(b)
        cu = pending.pop(d["stamp_ns"], None)
        if cu is not None:
            d["points"] = bio.custom_to_pc2_points(cu)
            b = bio.reencode(typ, d)
    w.write(topic, ts, b)
w.close()
g = np.array(gains) if gains else np.ones((1, 3))
json.dump(dict(format="stamp_ns -> [pid, x1, y1, x2, y2, visible_px, visible_fraction] (1280x720, visible pixels of the final image)",
               frames=labels), open(os.path.join(os.path.dirname(out), "labels_isaac.json"), "w"))
rep = dict(bag=bag, out=out, images_from_isaac=len(gains), images_missing=n_img_missing, label_frames=len(labels), label_frames_missing=n_lab_missing, frames_with_near_rig_occluders=n_occl, frames_behind_hoop=n_hoop, frames_ball_bag_recorded=n_bb, frames_moving_rig_recorded_background=n_move,
           exposure_gain_median=np.median(g, 0).round(3).tolist(), exposure_gain_p5_p95=np.percentile(g.mean(1), [5, 95]).round(3).tolist(),
           lidar=stats)
json.dump(rep, open(os.path.join(os.path.dirname(out), "isaac_bag_report.json"), "w"), indent=1)
print(json.dumps(rep))
if not args.keep_frames and n_img_missing == 0:
    import shutil
    shutil.rmtree(frames, ignore_errors=True)
