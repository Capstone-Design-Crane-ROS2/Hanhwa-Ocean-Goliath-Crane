"""Per-scenario orig-vs-Isaac LiDAR comparison.  python compare.py S01 [--step 1]
Writes res/<S>.json (point stats, per-scan cluster records, matches) and res/<S>_scans.npz (for plots)."""
import argparse, json, time
import numpy as np
from scipy.optimize import linear_sum_assignment
from vcommon import *

ap = argparse.ArgumentParser()
ap.add_argument("sc")
ap.add_argument("--step", type=int, default=1)
ap.add_argument("--tol", type=float, default=None)
ap.add_argument("--tag", default="")
a = ap.parse_args()
if a.tol:
    P["tol"] = a.tol
s, ORIG, ISA = scen_paths(a.sc)
os.makedirs(os.path.join(HERE, "res"), exist_ok=True)
st = Static()

FIELDS = ["offset_time", "x", "y", "z", "reflectivity", "tag", "line"]
H_REFL = np.arange(257)
pt = dict(scans=0, n=0, identical=0, changed=0, ret_ret=0, ret_zero=0, zero_ret=0, zero_zero_changed=0,
          orig_zero=0, isa_zero=0, offset_time_changed=0, line_changed=0, refl_only_changed=0,
          pc2_mismatch_scans=0, pc2_vs_custom_bad_points=0, ray_angle_deg_max=0.0, ray_angle_gt_0p05=0,
          isa_changed_above=0, isa_changed_ground=0, isa_changed_longer_than_orig=0)
hist = dict(orig_person=np.zeros(256, np.int64), isa_person_changed=np.zeros(256, np.int64),
            isa_person_all=np.zeros(256, np.int64), orig_ground=np.zeros(256, np.int64),
            isa_groundfill=np.zeros(256, np.int64))
gz = dict(orig=[[] for _ in range(8)], fill=[[] for _ in range(8)])  # ground z by range bin (5 m)
ray_angles = []
recs = []   # per scan
keep_scans = {}

def xyzof(p):
    return np.stack([p["x"], p["y"], p["z"]], 1).astype(np.float64)

def crec(c, chg, sens):
    return dict(n=c["n"], cx=round(c["cx"], 3), cy=round(c["cy"], 3), r=round(c["r"], 2), zmax=round(c["zmax"], 3),
                w=round(c["width"], 3), d=round(c["depth"], 3), ext=round(c["ext"], 3), chg=round(float(chg[c["idx"]].mean()), 3),
                st=round(c["static"], 2))

it_o = iter_custom(ORIG)
it_i = iter_custom(ISA)
it_pc = iter_custom(ISA, "/livox/points")
nplot = max(1, s["lidar_scans"] // 6)
t0 = time.time()
for k, ((to_, bo), (ti_, bi), (tp_, bp)) in enumerate(zip(it_o, it_i, it_pc)):
    do, di = bio.decode_custom(bo), bio.decode_custom(bi)
    assert do["stamp_ns"] == di["stamp_ns"] and to_ == ti_
    po, pi = do["points"], di["points"]
    assert len(po) == len(pi)
    # PointCloud2 consistency (Isaac)
    dp = bio.decode_pointcloud2(bp)
    exp = bio.custom_to_pc2_points(di)
    pc = dp["points"]
    bad = sum(int((pc[f] != exp[f]).sum()) for f in exp.dtype.names)
    if bad:
        pt["pc2_mismatch_scans"] += 1
        pt["pc2_vs_custom_bad_points"] += bad
    if k % a.step:
        continue
    t = scan_time(do)
    trel = (t - REC0) / 1e9
    N = len(po)
    xo, xi = xyzof(po), xyzof(pi)
    ro, ri = np.linalg.norm(xo, axis=1), np.linalg.norm(xi, axis=1)
    eq = np.ones(N, bool)
    for f in FIELDS:
        eq &= po[f] == pi[f]
    xyz_ch = ~((po["x"] == pi["x"]) & (po["y"] == pi["y"]) & (po["z"] == pi["z"]))
    chg = ~eq
    pt["scans"] += 1; pt["n"] += N; pt["identical"] += int(eq.sum()); pt["changed"] += int(chg.sum())
    pt["offset_time_changed"] += int((po["offset_time"] != pi["offset_time"]).sum())
    pt["line_changed"] += int((po["line"] != pi["line"]).sum())
    pt["refl_only_changed"] += int((chg & ~xyz_ch & (po["reflectivity"] != pi["reflectivity"])).sum())
    oz, iz = ro == 0, ri == 0
    pt["orig_zero"] += int(oz.sum()); pt["isa_zero"] += int(iz.sum())
    pt["ret_ret"] += int((xyz_ch & ~oz & ~iz).sum()); pt["ret_zero"] += int((xyz_ch & ~oz & iz).sum())
    pt["zero_ret"] += int((xyz_ch & oz & ~iz).sum()); pt["zero_zero_changed"] += int((chg & oz & iz).sum())
    # ray direction preserved?
    m = xyz_ch & ~oz & ~iz
    if m.any():
        cosang = np.clip((xo[m] * xi[m]).sum(1) / (ro[m] * ri[m]), -1, 1)
        ang = np.degrees(np.arccos(cosang))
        pt["ray_angle_deg_max"] = max(pt["ray_angle_deg_max"], float(ang.max()))
        pt["ray_angle_gt_0p05"] += int((ang > 0.05).sum())
        ray_angles.append(np.percentile(ang, [50, 99]))
        pt["isa_changed_longer_than_orig"] += int((ri[m] > ro[m] + 0.05).sum())
    # world
    wo = to_world(xo, t); wi = to_world(xi, t)
    sxy = sensor_xy_world(t)
    hr_i = np.hypot(wi[:, 0] - sxy[0], wi[:, 1] - sxy[1])
    hr_o = np.hypot(wo[:, 0] - sxy[0], wo[:, 1] - sxy[1])
    ci = chg & ~iz
    pt["isa_changed_above"] += int((ci & (wi[:, 2] > 0.15)).sum())
    gf_all = ci & (wi[:, 2] <= 0.15)
    pt["isa_changed_ground"] += int(gf_all.sum())
    gf = gf_all & ~oz & (ri > ro + 0.05)   # true ground fill: removed person -> ground behind (excl. Isaac feet)
    og = ~oz & ~chg & (np.abs(wo[:, 2]) < 0.15)
    hist["orig_ground"] += np.bincount(po["reflectivity"][og], minlength=256)
    hist["isa_groundfill"] += np.bincount(pi["reflectivity"][gf], minlength=256)
    for b in range(8):
        sel_o = og & (hr_o >= 5 * b) & (hr_o < 5 * b + 5)
        sel_f = gf & (hr_i >= 5 * b) & (hr_i < 5 * b + 5)
        if sel_o.any(): gz["orig"][b].append(wo[sel_o, 2][::5])
        if sel_f.any(): gz["fill"][b].append(wi[sel_f, 2])
    # pipeline on returns only
    io_ = np.nonzero(~oz)[0]; ii_ = np.nonzero(~iz)[0]
    co = pipeline(wo[io_], sxy, st); ci_ = pipeline(wi[ii_], sxy, st)
    for c in co: c["idx"] = io_[c["idx"]]
    for c in ci_: c["idx"] = ii_[c["idx"]]
    PO = [c for c in co if c["person"] and c["dyn"]]
    PI = [c for c in ci_ if c["person"] and c["dyn"]]
    AI = [c for c in ci_ if c["dyn"]]   # any dynamic Isaac cluster (for miss diagnosis)
    for c in PO:
        hist["orig_person"] += np.bincount(po["reflectivity"][c["idx"]], minlength=256)
    for c in PI:
        hist["isa_person_all"] += np.bincount(pi["reflectivity"][c["idx"]], minlength=256)
        cc = c["idx"][chg[c["idx"]]]
        hist["isa_person_changed"] += np.bincount(pi["reflectivity"][cc], minlength=256)
    ro_ = [crec(c, chg, sxy) for c in PO]
    ri_ = [crec(c, chg, sxy) for c in PI]
    # residual: fraction of orig person-cluster points left unchanged in Isaac
    for c, r_ in zip(PO, ro_):
        r_["resid"] = round(float((~chg[c["idx"]]).mean()), 3)
    # Isaac clusters: fraction made of (unchanged) points that belonged to an orig person cluster
    opmask = np.zeros(N, bool)
    for c in PO: opmask[c["idx"]] = True
    for c, r_ in zip(PI, ri_):
        r_["ghost"] = round(float((opmask[c["idx"]] & ~chg[c["idx"]]).mean()), 3)
        r_["trivial"] = bool(not chg[c["idx"]].any())
    # Hungarian
    mt = []
    if PO and PI:
        A = np.array([[c["cx"], c["cy"]] for c in PO]); B = np.array([[c["cx"], c["cy"]] for c in PI])
        D = np.linalg.norm(A[:, None] - B[None], axis=2)
        r1, c1 = linear_sum_assignment(np.where(D < P["gate"], D, 1e6))
        mt = [(int(x), int(y), round(float(D[x, y]), 3)) for x, y in zip(r1, c1) if D[x, y] < P["gate"]]
    # miss diagnosis: nearest any-dyn Isaac cluster
    if AI:
        B2 = np.array([[c["cx"], c["cy"]] for c in AI])
        for r_ in ro_:
            dd = np.linalg.norm(B2 - [r_["cx"], r_["cy"]], axis=1); j = int(dd.argmin())
            r_["near_any"] = round(float(dd[j]), 3); r_["near_any_ext"] = round(AI[j]["ext"], 2)
            r_["near_any_zmax"] = round(AI[j]["zmax"], 2)
    AO = [c for c in co if c["dyn"]]
    if AO:
        B3 = np.array([[c["cx"], c["cy"]] for c in AO])
        for r_ in ri_:
            dd = np.linalg.norm(B3 - [r_["cx"], r_["cy"]], axis=1); j = int(dd.argmin())
            r_["near_any"] = round(float(dd[j]), 3); r_["near_any_ext"] = round(AO[j]["ext"], 2)
            r_["near_any_zmax"] = round(AO[j]["zmax"], 2); r_["near_any_n"] = AO[j]["n"]
    # crowd flag
    if len(PO) > 1:
        A = np.array([[c["cx"], c["cy"]] for c in PO])
        D = np.linalg.norm(A[:, None] - A[None], axis=2); np.fill_diagonal(D, 99)
        for r_, dmin in zip(ro_, D.min(1)): r_["nn"] = round(float(dmin), 2)
    # change-involved clusters at any shape (dynamic): orig replaced (>=50% pts changed), Isaac generated (>=50% changed)
    OA = [c for c in co if c["dyn"] and (~chg[c["idx"]]).mean() < 0.5]
    IA = [c for c in ci_ if c["dyn"] and chg[c["idx"]].mean() >= 0.5]
    oa = [dict(n=c["n"], cx=round(c["cx"], 3), cy=round(c["cy"], 3), r=round(c["r"], 2), zmax=round(c["zmax"], 2),
               zmin=round(float(wo[c["idx"], 2].min()), 2), pl=c["person"]) for c in OA]
    ia = []
    for c in IA:
        ix = c["idx"][chg[c["idx"]]]
        ia.append(dict(n=c["n"], cx=round(c["cx"], 3), cy=round(c["cy"], 3), r=round(c["r"], 2), zmax=round(c["zmax"], 2),
                       zmin=round(float(wi[c["idx"], 2].min()), 2), pl=c["person"],
                       o_zero=round(float(oz[ix].mean()), 3), o_far=round(float((~oz[ix] & (ro[ix] > ri[ix] + 0.15)).mean()), 3)))
    AO2 = [c for c in co if c["dyn"]]
    if AO2:
        B4 = np.array([[c["cx"], c["cy"]] for c in AO2])
        for r_ in ia:
            r_["near_o"] = round(float(np.linalg.norm(B4 - [r_["cx"], r_["cy"]], axis=1).min()), 3)
    ma = []
    if oa and ia:
        A = np.array([[c["cx"], c["cy"]] for c in oa]); B = np.array([[c["cx"], c["cy"]] for c in ia])
        D = np.linalg.norm(A[:, None] - B[None], axis=2)
        r1, c1 = linear_sum_assignment(np.where(D < P["gate"], D, 1e6))
        ma = [(int(x), int(y), round(float(D[x, y]), 3)) for x, y in zip(r1, c1) if D[x, y] < P["gate"]]
    recs.append(dict(oa=oa, ia=ia, ma=ma, k=k, t=round(trel, 3), sx=round(float(sxy[0]), 3), sy=round(float(sxy[1]), 3), yaw=round(rig_pose(t)[0], 2), o=ro_, i=ri_, m=mt,
                     n_o_all=len(co), n_i_all=len(ci_)))
    if k % nplot == 0 or k in (0,):
        keep_scans[k] = (wo[~oz].astype(np.float32), wi[~iz].astype(np.float32), chg[~iz], chg[~oz])
    if k % 100 == 0:
        print(a.sc, k, round(time.time() - t0, 1), len(PO), len(PI), len(mt), flush=True)

gzs = {kk: [(lambda z: [round(float(np.median(z)), 3), round(float(np.percentile(z, 10)), 3), round(float(np.percentile(z, 90)), 3), int(len(z))] if len(z) else None)(np.concatenate(v) if v else np.zeros(0)) for v in vv] for kk, vv in gz.items()}
ra = np.array(ray_angles) if ray_angles else np.zeros((0, 2))
out = dict(scenario=a.sc, folder=s["folder"], params=P, step=a.step, points=pt,
           ray_angle_med_p99=[float(ra[:, 0].max()) if len(ra) else None, float(ra[:, 1].max()) if len(ra) else None],
           hist={kk: v.tolist() for kk, v in hist.items()}, ground_z_by_5m_bin=gzs, scans=recs)
json.dump(out, open(os.path.join(HERE, "res", f"{a.sc}{a.tag}.json"), "w"))
np.savez_compressed(os.path.join(HERE, "res", f"{a.sc}{a.tag}_scans.npz"),
                    **{f"{kk}_{n}": v for kk, vv in keep_scans.items() for n, v in zip(("wo", "wi", "chi", "cho"), vv)})
print("done", a.sc, round(time.time() - t0, 1), json.dumps(pt))
