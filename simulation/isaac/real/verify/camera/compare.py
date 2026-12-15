"""Before/after across builds: v1/ (first build), v2/ (second build), current folder = v3 build -> compare.json

All builds are re-analysed here with the SAME code and the CURRENT tracks_refined ids (analyze.people with vc.DETD
pointed at each build's dets), so per-person numbers are directly comparable.
"""
import sys, os, json, math
sys.dont_write_bytecode = True
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vc  # noqa
import analyze as an  # noqa
from analyze import lin2srgb, lum  # noqa

CONF = 0.4
ROOTS = (("v1", os.path.join(HERE, "v1")), ("v2", os.path.join(HERE, "v2")), ("v3", os.path.join(HERE, "v3")), ("v4", os.path.join(HERE, "v4")), ("v5", os.path.join(HERE, "v5")), ("v6", os.path.join(HERE, "v6")), ("v7", os.path.join(HERE, "v7")), ("v7b", os.path.join(HERE, "v7b")), ("v8", HERE))


def dets(root, S):
    p = os.path.join(root, "dets", S + ".json")
    return json.load(open(p))["frames"] if os.path.exists(p) else None


def bgrows(root, S):
    p = os.path.join(root, "out", S + "_bg.json")
    return json.load(open(p)) if os.path.exists(p) else None


def window(fr, t0, t1):
    F = [f for f in fr if t0 <= f["t"] < t1]
    if not F: return None
    co, ci, un_i, un_o, sq = [], [], [], [], []
    for f in F:
        O = [d for d in f["o"] if d[4] >= CONF]; I = [d for d in f["i"] if d[4] >= CONF]
        m = vc.match(O, I, 0.3); mi = {tuple(q[:4]) for _, q, _ in m}
        co.append(len(O)); ci.append(len(I)); un_o.append(len(O) - len(m))
        ui = [d for d in I if tuple(d[:4]) not in mi]; un_i.append(len(ui))
        sq.append(sum(1 for d in ui if (d[3] - d[1]) / max(d[2] - d[0], 1) < 1.6 and d[3] < 712))
    r = lambda x: round(float(np.mean(x)), 3)
    return {"frames": len(F), "orig_count_mean": r(co), "isaac_count_mean": r(ci), "isaac_minus_orig": r(np.array(ci) - np.array(co)),
            "frac_frames_isaac_gt_orig": r(np.array(ci) > np.array(co)),
            "unmatched_isaac_per_frame": r(un_i), "unmatched_orig_per_frame": r(un_o), "unmatched_isaac_squat_shaped_per_frame": r(sq)}


def lightblue(fr, t0=-1e9, t1=1e9):
    """pairs whose ORIGINAL upper body is light blue (P11 puffer): what does Isaac render there?"""
    out = []
    for f in fr:
        if not (t0 <= f["t"] < t1): continue
        O = [d for d in f["o"] if d[4] >= CONF]; I = [d for d in f["i"] if d[4] >= CONF]
        for p, q, v in vc.match(O, I, 0.4):
            if p[8] < 30 or q[8] < 30: continue
            so = lin2srgb(p[5:8])
            if so[2] - so[0] > 18 and so[2] > 95 and (p[3] - p[1]) >= 60:
                si = lin2srgb(q[5:8])
                out.append((so, si, lum(np.array(q[5:8])) / max(lum(np.array(p[5:8])), 1e-4), si[2] - si[0] > 12 and si[2] > 80))
    if not out: return None
    return {"n": len(out), "orig_upper_srgb_median": [int(np.median([o[0][c] for o in out])) for c in range(3)],
            "isaac_upper_srgb_median": [int(np.median([o[1][c] for o in out])) for c in range(3)],
            "lum_ratio_median": round(float(np.median([o[2] for o in out])), 3), "frac_isaac_also_light_blue": round(float(np.mean([o[3] for o in out])), 3)}


def bgwin(J, t0, t1, key="mae"):
    if not J: return None
    R = [r for r in J["frames"] if t0 <= r["t"] < t1 and r.get(key) is not None]
    if not R: return None
    return {"n": len(R), key + "_median": round(float(np.median([r[key] for r in R])), 3), "masked_with_dets": J["masked_with_dets"],
            "ssim_median": round(float(np.median([r["ssim" if key == "mae" else "ssim_full"] for r in R])), 4)}


def per_id(fr, P, t0=-1e9, t1=1e9):
    """per track id (assigned to original boxes): n orig boxes, recall at IoU 0.3/0.5, foot offset and height ratio."""
    E = {}
    for f in fr:
        if not (t0 <= f["t"] < t1): continue
        O = [d for d in f["o"] if d[4] >= CONF]; I = [d for d in f["i"] if d[4] >= CONF]
        ids = an.ids_for(O, P, f["stamp"])
        m30 = {tuple(p[:4]): q for p, q, _ in vc.match(O, I, 0.3)}; m50 = {tuple(p[:4]) for p, q, _ in vc.match(O, I, 0.5)}
        for d, pid in zip(O, ids):
            e = E.setdefault(pid or "?", {"n": 0, "m30": 0, "m50": 0, "foot": [], "hr": []})
            e["n"] += 1; k = tuple(d[:4])
            if k in m30:
                e["m30"] += 1; q = m30[k]
                if not an.trunc(d) and not an.trunc(q):
                    e["foot"].append(math.hypot((q[0] + q[2] - d[0] - d[2]) / 2, q[3] - d[3])); e["hr"].append((q[3] - q[1]) / (d[3] - d[1]))
            e["m50"] += k in m50
    return {k: {"n": v["n"], "recall30": round(v["m30"] / v["n"], 3), "recall50": round(v["m50"] / v["n"], 3),
                "foot_px_median": round(float(np.median(v["foot"])), 1) if v["foot"] else None,
                "height_ratio_median": round(float(np.median(v["hr"])), 3) if v["hr"] else None} for k, v in sorted(E.items())}


def summary(root, S):
    vc.DETD, vc.OUTD = os.path.join(root, "dets"), os.path.join(root, "out")
    p = an.people(S)
    b = an.bgsum(S)
    if p is None: return None
    p.pop("_series", None)
    g = p.get("matched_geometry", {})
    a = p["appearance"]
    out = {"recall50": p["recall_iou50"], "precision50": p["precision_iou50"], "recall30": p["recall_iou30"], "precision30": p["precision_iou30"],
           "orig_dets": p["orig_dets"], "isaac_dets": p["isaac_dets"],
           "count_signed": p["count"]["mean_signed_diff_isaac_minus_orig"], "count_mae": p["count"]["mae"], "count_frac_equal": p["count"]["frac_equal"],
           "foot_px_median": g.get("foot_offset_px_median_abs"), "foot_px_p90": g.get("foot_offset_px_p90"),
           "foot_dx": g.get("foot_dx_median"), "foot_dy": g.get("foot_dy_median"), "height_ratio": g.get("height_ratio_median"), "width_ratio": g.get("width_ratio_median"),
           "app_pairs": a.get("n_pairs"),
           "upper_dE": a.get("upper", {}).get("dE_median"), "lower_dE": a.get("lower", {}).get("dE_median"),
           "upper_lum": a.get("upper", {}).get("lum_ratio_median"), "lower_lum": a.get("lower", {}).get("lum_ratio_median"),
           "upper_frac2x": a.get("upper", {}).get("frac_lum_off_2x"), "lower_frac2x": a.get("lower", {}).get("frac_lum_off_2x"),
           "per_id_appearance": {k: {"n": e["n"], "upper_dE": e["upper"]["dE"], "lower_dE": e["lower"]["dE"],
                                     "upper_lum": e["upper"]["lum_ratio"], "lower_lum": e["lower"]["lum_ratio"],
                                     "upper_orig": e["upper"]["orig_srgb"], "upper_isaac": e["upper"]["isaac_srgb"],
                                     "lower_orig": e["lower"]["orig_srgb"], "lower_isaac": e["lower"]["isaac_srgb"], "flag": e["flag"]}
                                 for k, e in a.get("per_id", {}).items()},
           "by_height_bin": p["by_height_bin"]}
    if b and b.get("all"):
        out["bg_mae"], out["bg_psnr"], out["bg_ssim"] = b["all"]["mae_median"], b["all"]["psnr_median"], b["all"]["ssim_median"]
        out["bg_mae_full"] = b["all"]["mae_full_frame_median"]
        out["bg_ratio_rgb"] = b["all"]["ratio_rgb_lin_median"]
    return out


res = {"cases": {}, "scenarios": {}}
for tag, root in ROOTS:
    e = {}
    s1, s2 = bgrows(root, "S01"), bgrows(root, "S02")
    e["S01_bg_full_frame_MAE_steady_0_26s"] = bgwin(s1, -1e9, 26, "mae_full")
    e["S01_bg_full_frame_MAE_move_26_41s"] = bgwin(s1, 26, 1e9, "mae_full")
    e["S01_bg_masked_MAE_steady_0_26s"] = bgwin(s1, -1e9, 26) if s1 and s1["masked_with_dets"] else None
    e["S01_bg_masked_MAE_move_26_41s"] = bgwin(s1, 26, 1e9) if s1 and s1["masked_with_dets"] else None
    e["S02_bg_masked_MAE_move_41_50.5s"] = bgwin(s2, -1e9, 50.5)
    e["S02_bg_masked_MAE_steady_after_50.5s"] = bgwin(s2, 50.5, 1e9)
    d3 = dets(root, "S03")
    e["S03_light_blue_puffer_pairs"] = lightblue(d3) if d3 else None
    d2 = dets(root, "S02")
    e["S02_41_46s"] = window(d2, 41, 46) if d2 else None
    e["S02_48_52s"] = window(d2, 48, 52) if d2 else None
    e["S02_rest_52s_on"] = window(d2, 52, 1e9) if d2 else None
    d6 = dets(root, "S06")
    e["S06_before_227s"] = window(d6, -1e9, 227) if d6 else None
    e["S06_after_227s"] = window(d6, 227, 1e9) if d6 else None
    d9 = dets(root, "S09")
    e["S09_338_343s"] = window(d9, 338, 343) if d9 else None
    d8 = dets(root, "S08")
    e["S08_all"] = window(d8, -1e9, 1e9) if d8 else None
    for S in ("S04", "S05", "S06"):
        d = dets(root, S)
        e[S + "_light_blue_puffer_pairs"] = lightblue(d) if d else None
    if d2: e["S02_per_id_48_52s"] = per_id(d2, an.load_tracks("S02"), 48, 52)
    if d6: e["S06_per_id_after_227s"] = per_id(d6, an.load_tracks("S06"), 227, 1e9)
    if d3: e["S03_per_id"] = per_id(d3, an.load_tracks("S03"))
    res["cases"][tag] = e
for S in an.SCN:
    res["scenarios"][S] = {tag: summary(root, S) for tag, root in ROOTS if os.path.exists(os.path.join(root, "dets", S + ".json"))}
vc.DETD, vc.OUTD = os.path.join(HERE, "dets"), os.path.join(HERE, "out")
res["notes"] = ("v1 = first build (S01 bg without person masks, dets only for S02-S06); v2 = second build (v2/); v3 = third build (v3/); v4 = fourth build (v4/); v5 = fifth build (v5/); v6 = sixth build (v6/); v7 = seventh build (v7/); v7b = v7 with S03/S06/S08 rebuilt (v7b/); v8 = current build. "
                "All re-analysed with the current code and current tracks_refined ids.")
json.dump(res, open(os.path.join(HERE, "compare.json"), "w"), indent=1)
print("compare ok")
