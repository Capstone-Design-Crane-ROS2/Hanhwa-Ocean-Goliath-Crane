"""Per-frame rig pose (yaw about the ground normal, ground shift) for the start of the recording, from the
painted chalk lines: line pixels of the S08 plate (final pose) are lifted to the ground (world points) and
projected into each frame; the score is the fraction landing on the frame's line mask. -> rig_pose.json"""
import glob, json, os, sys, numpy as np
from PIL import Image, ImageFilter
# paths: folders of this repository unless set in the environment (see README)
_BAGS_REAL = os.environ.get("CAPSTONE_BAGS_REAL", os.path.join(os.path.expanduser("~"), "Downloads", "rosbag_20261119", "캡스톤디자인2_ROSbag_실측_20261119"))
D = os.path.dirname(os.path.abspath(__file__))
SRC = _BAGS_REAL
rig = json.load(open(os.path.join(D, "..", "rig_real.json")))
K = np.array(rig["camera"]["K"]); Rwc = np.array(rig["camera"]["R_wc"]); c = np.array(rig["camera"]["centre_world"])
def white(a):
    a = a.astype(float); g = a.mean(-1)
    bg = np.asarray(Image.fromarray(g.astype(np.uint8)).filter(ImageFilter.MedianFilter(15))).astype(float)
    return ((g - bg) > 28) & (a.max(-1) - a.min(-1) < 40)
ws = white(np.asarray(Image.open(os.path.join(D, "..", "site", "plate_s08.png"))))
v, u = np.nonzero(ws)
d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1) @ Rwc.T
s = -c[2] / d[:, 2]; G = c + d * s[:, None]; G = G[(s > 0) & (s < 35)]
print("line points", len(G))
def Rz(a):
    a = np.radians(a); return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
def score(mask, yaw, dx, dy):
    Re = Rz(yaw) @ Rwc; ce = Rz(yaw) @ c + [dx, dy, 0]
    pc = (G - ce) @ Re
    ok = pc[:, 2] > 0.5
    uu = K[0, 0] * pc[ok, 0] / pc[ok, 2] + K[0, 2]; vv = K[1, 1] * pc[ok, 1] / pc[ok, 2] + K[1, 2]
    inn = (uu >= 0) & (uu < 1280) & (vv >= 0) & (vv < 720)
    if inn.sum() < 300: return 0.0
    return mask[vv[inn].astype(int), uu[inn].astype(int)].mean()
def search(mask, p, steps):
    best = (score(mask, *p), *p)
    for st in steps:
        improved = True
        while improved:
            improved = False
            for dim in range(3):
                for sgn in (-1, 1):
                    q = list(best[1:]); q[dim] += sgn * st[dim]
                    sc = score(mask, *q)
                    if sc > best[0]: best = (sc, *q); improved = True
    return best
fs = []
for sdir in ("S01", "S02"):
    fs += sorted(glob.glob(os.path.join(SRC, sdir + "*", "*", "color", "*.jpg")))
ts = np.array([int(os.path.basename(f)[:-4]) for f in fs]); t0 = int(sys.argv[1]) if len(sys.argv) > 1 else ts[0]
p = [-0.09, 1.065, -1.79]
out = []
STEPS = [(1.0, 0.2, 0.2), (0.3, 0.06, 0.06), (0.1, 0.02, 0.02)]
for k, f in enumerate(fs):
    t = (ts[k] - ts[0]) / 1e9
    if t > 52: break
    a = np.asarray(Image.open(f)); m = np.asarray(Image.fromarray(white(a).astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(5))) > 0
    b = search(m, p, STEPS)
    if b[0] < 0.25:  # lost: wider search around the last pose and the final pose
        cands = [search(m, [p[0] + dyaw, p[1] + ddx, p[2] + ddy], STEPS) for dyaw in (-8, -4, 0, 4, 8) for ddx in (-0.6, 0, 0.6) for ddy in (-0.6, 0, 0.6)]
        cands.append(search(m, [0.0, 0.0, 0.0], STEPS))
        b = max([b] + cands)
    p = list(b[1:])
    out.append(dict(t=round(t, 3), t_ns=int(ts[k]), yaw=round(p[0], 3), dx=round(p[1], 4), dy=round(p[2], 4), score=round(b[0], 3)))
    if k % 20 == 0:
        print(f"t={t:6.2f} yaw {p[0]:6.2f} shift ({p[1]:+.3f},{p[2]:+.3f}) score {b[0]:.3f}", flush=True)
json.dump(out, open(os.path.join(D, "cam_pose_track.json"), "w"), indent=0)
