"""Garment albedo calibration: compare each person's upper/lower body colour in Isaac frames with the original
frames at the same stamps (boxes from the track position + height, unoccluded people only) and scale the albedo
in characters.json by the linear-light ratio.   python real/calib_people.py <isaac frames dir> <scenario> [--apply]"""
import glob, json, os, sys
import numpy as np
from PIL import Image
# paths: folders of this repository unless set in the environment (see README)
_BAGS_REAL = os.environ.get("CAPSTONE_BAGS_REAL", os.path.join(os.path.expanduser("~"), "Downloads", "rosbag_20261119", "캡스톤디자인2_ROSbag_실측_20261119"))
D = os.path.dirname(os.path.abspath(__file__))
SRC = _BAGS_REAL
rig = json.load(open(os.path.join(D, "rig_real.json")))
K = np.array(rig["camera"]["K"]); Rwc = np.array(rig["camera"]["R_wc"]); c = np.array(rig["camera"]["centre_world"])
pairs = [a.split("=") for a in sys.argv[1:] if "=" in a]  # <frames dir>=<scenario> ...
def lin(x):
    x = x / 255.0; return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
def proj(P):
    pc = (np.asarray(P, float) - c) @ Rwc
    return K[0, 0] * pc[..., 0] / pc[..., 2] + K[0, 2], K[1, 1] * pc[..., 1] / pc[..., 2] + K[1, 2], pc[..., 2]
acc = {}
todo = []
for fdir, scen in pairs:
    tr_ = json.load(open(os.path.join(D, "tracks", scen + ".json"), encoding="utf-8"))
    odir_ = glob.glob(os.path.join(SRC, scen + "*", "*", "color"))[0]
    todo += [(f, tr_, odir_) for f in sorted(glob.glob(os.path.join(fdir, "*.png")))[::3]]
for f, tr, odir in todo:
    t = int(os.path.basename(f)[:-4])
    a = lin(np.asarray(Image.open(f)).astype(float)); b = lin(np.asarray(Image.open(os.path.join(odir, f"{t}.jpg"))).astype(float))
    # the same per-frame exposure gain make_bag.py applies
    sa, so = a[::4, ::4].reshape(-1, 3), b[::4, ::4].reshape(-1, 3)
    mm = (np.abs(so - sa).sum(1) < 0.25 * np.maximum(sa.sum(1), 1e-3)) & (sa.sum(1) > 0.02)
    a = a * (np.clip(np.median(so[mm] / np.maximum(sa[mm], 1e-4), 0), 0.7, 1.4) if mm.sum() > 500 else 1.0)
    pos = {}
    for p in tr["people"]:
        S = np.array([s[:3] for s in p["samples"]], float)
        if t < S[0, 0] or t > S[-1, 0]:
            continue
        pos[p["id"]] = (np.interp(t, S[:, 0], S[:, 1]), np.interp(t, S[:, 0], S[:, 2]), p.get("height_m", 1.7))
    for pid, (x, y, h) in pos.items():
        # occlusion: skip if another person is within 0.9 m laterally and closer to the camera
        r = np.hypot(x - c[0], y - c[1])
        if any(np.hypot(x2 - x, y2 - y) < 1.0 and np.hypot(x2 - c[0], y2 - c[1]) < r for q, (x2, y2, _) in pos.items() if q != pid):
            continue
        for part, (z0, z1, w) in {"upper": (0.58, 0.78, 0.13), "lower": (0.12, 0.40, 0.08)}.items():
            # box from the track: a narrow column at the body centre
            P = np.array([[x, y, z0 * h], [x, y, z1 * h]])
            u, v, z = proj(P)
            if (z < 1).any():
                continue
            hw = max(2, int(K[0, 0] * w / z.mean()))
            u0, u1 = int(u.mean() - hw), int(u.mean() + hw); v0, v1 = int(min(v)), int(max(v))
            if u0 < 0 or u1 >= 1280 or v0 < 0 or v1 >= 720 or v1 - v0 < 6:
                continue
            ma = np.median(a[v0:v1, u0:u1].reshape(-1, 3), 0); mb = np.median(b[v0:v1, u0:u1].reshape(-1, 3), 0)
            acc.setdefault((pid, part), []).append((ma, mb))
res = {}
for (pid, part), L in sorted(acc.items()):
    A = np.array([l[0] for l in L]); B = np.array([l[1] for l in L])
    ratio = np.median(B / np.maximum(A, 1e-4), 0)
    res.setdefault(pid, {})[part] = ratio
    srgb = lambda x: (255 * np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)).round().astype(int)
    print(f"{pid} {part:5s} n={len(L):3d} isaac {srgb(np.median(A,0))} orig {srgb(np.median(B,0))} ratio {ratio.round(2)}")
if "--apply" in sys.argv:
    cj = os.path.join(D, "characters.json"); C = json.load(open(cj))
    for pid, parts in res.items():
        for part, ratio in parts.items():
            r = np.sqrt(np.clip(ratio, 0.25, 4.0)) if len(acc[(pid, part)]) >= 15 else np.ones(3)
            keys = ["upper", "coat"] if part == "upper" else ["lower"]
            for k in keys:
                col = np.array(C[pid]["colors"][k], float)
                l = lin(col) * r
                l = np.clip(l, 0.003, 0.85)
                C[pid]["colors"][k] = [int(v) for v in (255 * np.where(l <= 0.0031308, 12.92 * l, 1.055 * np.power(l, 1 / 2.4) - 0.055)).round()]
    json.dump(C, open(cj, "w"), indent=1)
    print("characters.json updated")
