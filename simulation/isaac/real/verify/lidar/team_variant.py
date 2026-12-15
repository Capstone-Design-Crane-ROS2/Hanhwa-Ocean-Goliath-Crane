"""Cross-check with the team's own chain (team_repo/lidar: ROI -> voxel 0.2 -> RANSAC ground w/ TF prior ->
height band -> Euclidean 0.6 m/min 5 -> estimator), called as capstone_lidar/lcommon.py does, on orig and Isaac.
Person-like = height (bbox_max z) 0.6-2.3 m, footprint <= 1.4 m, z extent >= 0.3; dynamic via the static map.
'touched' = the object box contains points changed by the Isaac rebuild. python team_variant.py S01 [--step 2]"""
import argparse, json, sys
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
from vcommon import *
import os  # noqa: E402
# paths: folders of this repository unless set in the environment (see README)
_LIDAR_DIR = os.environ.get("CAPSTONE_LIDAR", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "training", "lidar")))
sys.path.insert(0, _LIDAR_DIR)
import lcommon as L  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("sc"); ap.add_argument("--step", type=int, default=2); a = ap.parse_args()
s_, ORIG, ISA = scen_paths(a.sc)
st = Static()
rot = tuple(Rotation.from_matrix(R_WL).as_quat()); trans = tuple(T_WL)
pose = L.ReferencePose(rot, trans)
rem = {"o": L.GroundRemover(), "i": L.GroundRemover()}
FIELDS = ["offset_time", "x", "y", "z", "reflectivity", "tag", "line"]
acc = dict(scans=0, o=0, i=0, m=0, o_t=0, i_t=0, m_t=0, gnd_fail=0)
dist = []


def objs(xyz, side, t, chg_world):
    ng = L.team_preprocess(xyz, rem[side], rot, trans)
    cropped, ob = L.team_objects(ng, pose)
    out = []
    yaw, dx, dy = rig_pose(t)
    for o in ob:
        h = o.bbox_max[2]; fp = max(o.size[0], o.size[1])
        if not (0.6 <= h <= 2.3 and fp <= 1.4 and o.size[2] >= 0.3):
            continue
        pw = pose.to_reference(cropped[o.point_indices])
        pt = pw @ Rz(yaw).T + [dx, dy, 0] if (yaw or dx or dy) else pw
        if st.frac(pt).mean() >= 0.5:
            continue
        c = pt[:, :2].mean(0)
        lo, hi = o.bbox_min - [0.1, 0.1, 0.1], o.bbox_max + [0.1, 0.1, 0.1]
        touched = bool(len(chg_world) and ((chg_world >= lo) & (chg_world <= hi)).all(1).any())
        out.append((c, touched))
    return out


for k, ((_, bo), (_, bi)) in enumerate(zip(iter_custom(ORIG), iter_custom(ISA))):
    do, di = bio.decode_custom(bo), bio.decode_custom(bi)
    po, pi = do["points"], di["points"]
    t = scan_time(do)
    xo = np.stack([po["x"], po["y"], po["z"]], 1).astype(np.float64); xi = np.stack([pi["x"], pi["y"], pi["z"]], 1).astype(np.float64)
    ro, ri = np.linalg.norm(xo, axis=1) > 0, np.linalg.norm(xi, axis=1) > 0
    chg = np.zeros(len(po), bool)
    for f in FIELDS: chg |= po[f] != pi[f]
    co_w = pose.to_reference(xo[chg & ro]); ci_w = pose.to_reference(xi[chg & ri])
    O = objs(xo[ro], "o", t, co_w); I = objs(xi[ri], "i", t, ci_w)  # remover sees every scan (stateful)
    if k % a.step:
        continue
    acc["scans"] += 1; acc["o"] += len(O); acc["i"] += len(I)
    acc["o_t"] += sum(x[1] for x in O); acc["i_t"] += sum(x[1] for x in I)
    if O and I:
        A = np.array([x[0] for x in O]); B = np.array([x[0] for x in I])
        D = np.linalg.norm(A[:, None] - B[None], axis=2)
        r1, c1 = linear_sum_assignment(np.where(D < 1.0, D, 1e6))
        for x, y in zip(r1, c1):
            if D[x, y] < 1.0:
                acc["m"] += 1
                if O[x][1] and I[y][1]:
                    acc["m_t"] += 1; dist.append(D[x, y])
res = dict(scenario=a.sc, step=a.step, **acc,
           recall_all=round(acc["m"] / max(1, acc["o"]), 4), precision_all=round(acc["m"] / max(1, acc["i"]), 4),
           recall_touched=round(acc["m_t"] / max(1, acc["o_t"]), 4), precision_touched=round(acc["m_t"] / max(1, acc["i_t"]), 4),
           centroid_offset_touched_med_p90=[round(float(np.percentile(dist, p)), 3) for p in (50, 90)] if dist else None)
os.makedirs(os.path.join(HERE, "res"), exist_ok=True)
json.dump(res, open(os.path.join(HERE, "res", f"{a.sc}_team.json"), "w"), indent=1)
print(json.dumps(res))
