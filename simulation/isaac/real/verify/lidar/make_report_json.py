"""metrics.json (+ metrics_t06.json, res/*_team.json) -> report.json with method/provenance; pooled numbers."""
import glob, json, os
import numpy as np
from vcommon import P, HERE
# paths: folders of this repository unless set in the environment (see README)
_ISAAC_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
_BAGS_REAL = os.environ.get("CAPSTONE_BAGS_REAL", os.path.join(os.path.expanduser("~"), "Downloads", "rosbag_20261119", "캡스톤디자인2_ROSbag_실측_20261119"))
M = json.load(open(os.path.join(HERE, "metrics.json")))
V = json.load(open(os.path.join(HERE, "metrics_t06.json"))) if os.path.exists(os.path.join(HERE, "metrics_t06.json")) else {}
T = {os.path.basename(f)[:3]: json.load(open(f)) for f in sorted(glob.glob(os.path.join(HERE, "res", "S0?_team.json")))}
pool = {}
def tot(path):
    return sum(eval("e" + path) for e in M.values())
po = M
n = tot('["point"]["points"]')
pool["points_total"] = n
pool["identical_frac"] = round(sum(e["point"]["identical_frac"] * e["point"]["points"] for e in M.values()) / n, 5)
o_rep = tot('["object"]["orig_replaced"]'); i_gen = tot('["object"]["isaac_generated"]')
pool["recall_replaced"] = round(sum(e["object"]["recall_replaced"] * e["object"]["orig_replaced"] for e in M.values()) / o_rep, 4)
pool["precision_generated"] = round(sum(e["object"]["precision_generated"] * e["object"]["isaac_generated"] for e in M.values()) / i_gen, 4)
pool["orig_replaced_clusters"] = o_rep; pool["isaac_generated_clusters"] = i_gen
pool["isolated_phantoms"] = tot('["phantom"]["phantom_isolated_ge1p5m"]')
pool["isolated_phantoms_person_like"] = tot('["phantom"]["phantom_isolated_person_like"]')
pool["isolated_phantom_seconds"] = round(tot('["phantom"]["phantom_isolated_seconds"]'), 1)
pool["untouched_person_scans_on_long_moving_tracks"] = tot('["object"]["orig_untouched_on_long_moving_track"]')
pool["vanished_any"] = tot('["phantom"]["vanished_any"]')
rep = dict(
    title="Isaac-rebuilt real bags (2026-11-19): LiDAR fidelity vs original recordings",
    data=dict(orig=_BAGS_REAL, isaac=os.path.join(_ISAAC_DIR, "out", "real_bags")),
    method=dict(
        topic="/livox/lidar (CustomMsg) paired scan-by-scan by stamp; /livox/points checked == custom_to_pc2_points(Isaac CustomMsg)",
        frame="true world (rig_real.json R_wl,t_wl + rig_pose.json yaw/dx/dy); z = height above calibration ground plane",
        pipeline="returns only; 0.2<z<2.2, horizontal range<35 m; Euclidean clustering (cKDTree, tol %.2f m, min %d pts); person-like: zmax %.1f-%.1f m, xy extent<=%.1f m, z-span>=0.3 m; dynamic: <50%% of points in static-map voxels (0.3 m voxels occupied in >=60%% of 1-s windows over all 9 original bags, dilated 1 voxel)" % (P["tol"], P["min_pts"], P["zmax_lo"], P["zmax_hi"], P["ext_max"]),
        matching="per scan Hungarian on xy centroid distance, gate 1 m; 'replaced' orig cluster = >=50%% of its points changed in Isaac; 'Isaac-generated' = >=50%% of points changed; 'trivial' = Isaac cluster with no changed point (identical to orig) - excluded from geometry stats",
        phantom="any-shape dynamic clusters (no person filter): Isaac-generated cluster with no replaced orig cluster within 1 m = phantom; isolated if no orig dynamic cluster within 1.5 m; 'contradicted' = >=50%% of its changed points sit on rays whose original return was farther background (the real sensor saw through that spot)",
        tracking="Hungarian frame-to-frame, gate 0.7 m, max gap 3 scans; tracks >=10 scans",
        team_chain="team_repo/lidar via capstone_lidar/lcommon.py (ROI, voxel 0.2, RANSAC ground with TF prior, Euclidean 0.6 m/min 5, estimator) + same person/dynamic filter, every 2nd scan",
        params=P),
    pooled=pool, per_scenario=M, sensitivity_tol_0p6=V and {k: v["object"] for k, v in V.items()}, team_chain=T,
    diagnostics={k: json.load(open(os.path.join(HERE, k + ".json"))) for k in ("before_after_v7bv8", "before_after_v2v8", "diag_v8", "extra_v8", "lag_check", "gfill_local")
                 if os.path.exists(os.path.join(HERE, k + ".json"))})
json.dump(rep, open(os.path.join(HERE, "report.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps(pool, indent=1))
