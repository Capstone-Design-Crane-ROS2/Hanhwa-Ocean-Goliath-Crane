"""Shared helpers for the independent LiDAR verification (orig vs Isaac). Same pipeline/params for both."""
import json
import os
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
REAL = os.path.dirname(os.path.dirname(HERE))  # capstone_isaac/real
ROOT = os.path.dirname(REAL)
sys.path.insert(0, REAL)
import bagio_real as bio  # noqa: E402

SRC = bio.SRC
RIG = json.load(open(os.path.join(REAL, "rig_real.json")))
R_WL = np.array(RIG["R_wl"])
T_WL = np.array(RIG["t_wl"])
RP = json.load(open(os.path.join(REAL, "rig_pose.json")))
RP_T = np.array([p["t_ns"] for p in RP["poses"]], float)
RP_V = np.array([[p["yaw_deg"], p["dx"], p["dy"]] for p in RP["poses"]], float)
REC0 = RP["recording_start_ns"]

SCEN = {s["folder"][:3]: s for s in json.load(open(os.path.join(SRC, "scenarios.json"), encoding="utf-8"))}

# ---------------- pipeline parameters (identical for original and Isaac)
P = dict(z_lo=0.2, z_hi=2.2, r_max=35.0, tol=0.45, min_pts=4, zmax_lo=0.6, zmax_hi=2.3, ext_max=1.4,
         static_frac=0.6, static_vox=0.3, dyn_max_static=0.5, gate=1.0)


def scen_paths(sc):
    s = SCEN[sc]
    orig = os.path.join(SRC, s["folder"], s["bag_name"], "bag")
    isa = os.path.join(ROOT, "out", "real_bags", s["folder"], s["bag_name"], "bag")
    return s, orig, isa


def rig_pose(t):
    if t > RP_T[-1]:
        return 0.0, 0.0, 0.0
    return tuple(float(np.interp(t, RP_T, RP_V[:, i])) for i in range(3))


def Rz(a):
    a = np.radians(a)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def to_world(xyz, t_ns, true_world=True):
    """sensor -> world. true_world: include rig motion (rig_pose.json); else lidar-fixed ground frame."""
    pw = xyz @ R_WL.T + T_WL
    if true_world:
        yaw, dx, dy = rig_pose(t_ns)
        if yaw or dx or dy:
            pw = pw @ Rz(yaw).T + [dx, dy, 0]
    return pw


def sensor_xy_world(t_ns):
    yaw, dx, dy = rig_pose(t_ns)
    return np.array([dx, dy])


def iter_custom(bag_dir, topic="/livox/lidar"):
    for _mid, _t, _ty, ts, b in bio.iter_messages(bag_dir, [topic]):
        yield ts, b


def scan_time(d):
    return int(d["timebase"]) + int(np.median(d["points"]["offset_time"]))


def euclid_clusters(xyz, tol, min_pts):
    n = len(xyz)
    if n == 0:
        return []
    pairs = cKDTree(xyz).query_pairs(tol, output_type="ndarray")
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    nc, lab = connected_components(g, directed=False)
    out = []
    cnt = np.bincount(lab, minlength=nc)
    order = np.argsort(lab, kind="stable")
    starts = np.concatenate([[0], np.cumsum(cnt)])
    for c in np.nonzero(cnt >= min_pts)[0]:
        out.append(order[starts[c]:starts[c + 1]])
    return out


class Static:
    def __init__(self, path=os.path.join(HERE, "static_map.npz")):
        z = np.load(path)
        self.keys = set(z["keys"].tolist())
        self.vox = float(z["vox"])

    def frac(self, pw):
        k = vox_keys(pw, self.vox)
        return np.fromiter((kk in self.keys for kk in k.tolist()), bool, len(k))


def vox_keys(pw, v):
    ijk = np.floor(pw / v).astype(np.int64) + 4096
    return (ijk[:, 0] << 26) | (ijk[:, 1] << 13) | ijk[:, 2]


def pipeline(pw_true, sensor_xy, static, extra=None):
    """pw_true: (N,3) world points (true world, rig motion applied) of returns only.
    -> list of cluster dicts (person-like, dynamic flag) + index arrays."""
    z = pw_true[:, 2]
    hr = np.hypot(pw_true[:, 0] - sensor_xy[0], pw_true[:, 1] - sensor_xy[1])
    sel = np.nonzero((z > P["z_lo"]) & (z < P["z_hi"]) & (hr < P["r_max"]))[0]
    cl = euclid_clusters(pw_true[sel], P["tol"], P["min_pts"])
    out = []
    for c in cl:
        idx = sel[c]
        q = pw_true[idx]
        zmax = q[:, 2].max()
        cxy = q[:, :2].mean(0)
        rel = cxy - sensor_xy
        rr = np.linalg.norm(rel)
        u = rel / max(rr, 1e-6)
        v = np.array([-u[1], u[0]])
        d = (q[:, :2] - cxy) @ u
        w = (q[:, :2] - cxy) @ v
        depth = d.max() - d.min()
        width = w.max() - w.min()
        ext = max(np.ptp(q[:, 0]), np.ptp(q[:, 1]))
        person = (P["zmax_lo"] <= zmax <= P["zmax_hi"]) and ext <= P["ext_max"] and np.ptp(q[:, 2]) >= 0.3
        sf = float(static.frac(q).mean()) if static is not None else 0.0
        rec = dict(idx=idx, n=len(idx), cx=float(cxy[0]), cy=float(cxy[1]), r=float(rr), zmax=float(zmax),
                   width=float(width), depth=float(depth), ext=float(ext), person=bool(person), static=sf,
                   dyn=bool(sf < P["dyn_max_static"]))
        if extra is not None:
            rec["chg"] = float(extra[idx].mean())
        out.append(rec)
    return out
