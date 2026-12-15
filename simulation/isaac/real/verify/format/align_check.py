"""Content-timing sanity: is Isaac image k closest to original image k (vs k+d)? And are changed LiDAR points
spatially compact (people), with Isaac scan k closest to original scan k?

python align_check.py <Sxx> [...] -> results/<bag>.align.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_bag import SRC, ISA, OUT, find_bag, ro, p_image, p_custom, custom_pts  # noqa: E402
# paths: folders of this repository unless set in the environment (see README)
_ISAAC_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))

D = 15
_RIG = json.load(open(os.path.join(_ISAAC_DIR, "real", "rig_real.json")))
R_WL, T_WL = np.array(_RIG["R_wl"]), np.array(_RIG["t_wl"])  # nominal rig pose (ground frame, z up), read-only


def small(b):
    d = p_image(b)
    a = np.frombuffer(b, np.uint8, d["n"], d["off"]).reshape(d["h"], d["w"], 3).astype(np.float32).mean(2)
    return a.reshape(d["h"] // 8, 8, d["w"] // 8, 8).mean((1, 3))


def main(scen):
    _, bag, od = find_bag(scen, SRC)
    _, _, idir = find_bag(scen, ISA)
    out = dict(bag=bag)
    imgs = {}
    for side, d in (("o", od), ("i", idir)):
        c = ro(os.path.join(d, "bag_0.db3"))
        tid = c.execute("select id from topics where name like '%image_raw'").fetchone()[0]
        imgs[side] = np.stack([small(b) for (b,) in c.execute("select data from messages where topic_id=? order by id",
                                                               (tid,))])
        c.close()
    o, i = imgs["o"], imgs["i"]
    # remove per-pixel temporal median so the static background (rendered differently) does not dominate
    o = o - np.median(o, 0)
    i = i - np.median(i, 0)
    n = len(o)
    ks = np.arange(D, n - D, 5)
    M = np.array([[np.abs(i[k] - o[k + d]).mean() for d in range(-D, D + 1)] for k in ks])
    am = M.argmin(1) - D
    motion = np.array([np.abs(o[k + 5] - o[k - 5]).mean() for k in ks])
    mv = motion > np.percentile(motion, 50)
    out["image"] = dict(frames_tested=len(ks), argmin_offset_hist={int(v): int(c) for v, c in
                                                                    zip(*np.unique(am, return_counts=True))},
                        frac_argmin_0=float((am == 0).mean()), frac_abs_le1=float((np.abs(am) <= 1).mean()),
                        frac_argmin_0_moving_half=float((am[mv] == 0).mean()),
                        mean_curve=[round(float(x), 3) for x in M.mean(0)])
    # LiDAR: changed points of Isaac scan k vs original scan k+d (overlap of changed-point voxel sets)
    co, ci = ro(os.path.join(od, "bag_0.db3")), ro(os.path.join(idir, "bag_0.db3"))
    tid = co.execute("select id from topics where name='/livox/lidar'").fetchone()[0]
    q = "select data from messages where topic_id=? order by id"
    vox_o, vox_i, ext, zw_o, zw_i = [], [], [], [], []
    for (bo,), (bi,) in zip(co.execute(q, (tid,)), ci.execute(q, (tid,))):
        do, di = p_custom(bo), p_custom(bi)
        po, _ = custom_pts(bo, do)
        pi, _ = custom_pts(bi, di)
        ch = ~((po["x"] == pi["x"]) & (po["y"] == pi["y"]) & (po["z"] == pi["z"]))
        xo = np.stack([po["x"], po["y"], po["z"]], 1)[ch]
        xi = np.stack([pi["x"], pi["y"], pi["z"]], 1)[ch]
        nz_o = xo[np.abs(xo).sum(1) > 0].astype(float) @ R_WL.T + T_WL
        nz_i = xi[np.abs(xi).sum(1) > 0].astype(float) @ R_WL.T + T_WL
        zw_o.append(nz_o[:, 2])
        zw_i.append(nz_i[:, 2])
        vox_o.append(set(map(tuple, np.floor(nz_o[:, :2] / 0.5).astype(int))))
        vox_i.append(set(map(tuple, np.floor(nz_i[:, :2] / 0.5).astype(int))))
        allc = np.concatenate([nz_o, nz_i]) if len(nz_o) + len(nz_i) else np.zeros((0, 3))
        if len(allc):
            r = np.linalg.norm(allc[:, :2] - T_WL[:2], axis=1)
            ext.append([float(np.percentile(r, 5)), float(np.percentile(r, 95)), float(allc[:, 2].min()),
                        float(allc[:, 2].max())])
    n = len(vox_o)
    ks = np.arange(D, n - D, 3)

    def iou(a, b):
        return len(a & b) / max(len(a | b), 1)

    # Isaac points that replaced original points: Isaac person voxels should match the original person voxels
    M = np.array([[iou(vox_i[k], vox_o[k + d]) for d in range(-D, D + 1)] for k in ks])
    am = M.argmax(1) - D
    ext = np.array(ext)
    out["lidar"] = dict(scans_tested=len(ks), argmax_offset_hist={int(v): int(c) for v, c in
                                                                  zip(*np.unique(am, return_counts=True))},
                        frac_argmax_0=float((am == 0).mean()), mean_iou_curve=[round(float(x), 3) for x in M.mean(0)],
                        changed_pts_horiz_range_p5_p95_median=[float(np.median(ext[:, 0])),
                                                               float(np.median(ext[:, 1]))],
                        changed_pts_world_z_min_max_median_over_scans=[float(np.median(ext[:, 2])),
                                                                       float(np.median(ext[:, 3]))],
                        changed_pts_world_z_pct_0_1_50_99_100=dict(
                            orig=np.percentile(np.concatenate(zw_o), [0, 1, 50, 99, 100]).round(2).tolist(),
                            isaac=np.percentile(np.concatenate(zw_i), [0, 1, 50, 99, 100]).round(2).tolist()),
                        frac_changed_world_z_above_2p5m=dict(orig=float((np.concatenate(zw_o) > 2.5).mean()),
                                                             isaac=float((np.concatenate(zw_i) > 2.5).mean())))
    with open(os.path.join(OUT, bag + ".align.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    for s in sys.argv[1:]:
        main(s)
