"""Aggregate dets/*.json + out/*_bg.json -> report.json + tables.md (people, appearance, background)."""
import sys, os, json, math
sys.dont_write_bytecode = True
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vc  # noqa
tc = vc.tc

CONF = 0.4
BINS = [("far <80px", 0, 80), ("mid 80-160", 80, 160), ("near 160-320", 160, 320), ("close >320", 320, 9999)]
SEGS = {"S01": [("rig_steady_0_26s", -1e9, 26.0), ("rig_move_26_41s", 26.0, 1e9)],
        "S02": [("rig_move_41_50.5s", -1e9, 50.5), ("rig_steady_after_50.5s", 50.5, 1e9)]}
RECBG = [(26.0, 29.3), (31.5, 32.8), (40.8, 50.5)]  # v2: recorded background + pasted people
SCN = ["S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08", "S09"]


def trunc(d):  # cut by the image border (near-camera half bodies)
    return d[3] >= 712 or d[0] <= 2 or d[2] >= 1278 or d[1] <= 2


def hbin(d):
    h = d[3] - d[1]
    for name, a, b in BINS:
        if a <= h < b: return name


def lin2lab(c):
    c = np.asarray(c, float)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = M @ c / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def lin2srgb(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055) * 255


def lum(c): return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def med(x): return float(np.median(x)) if len(x) else None


def r3(x): return None if x is None else round(x, 3)


def load_tracks(S):
    tp = os.path.join(vc.REAL, "tracks_refined", S + ".json")
    T = json.load(open(tp if os.path.exists(tp) else os.path.join(vc.REAL, "tracks", S + ".json"), encoding="utf-8"))
    P = []
    for p in T["people"]:
        s = np.array([[r[0], r[1], r[2]] for r in p["samples"]], float)
        P.append((p["id"], s))
    return P


def ids_for(dets, P, stamp):
    """assign track ids to (non-truncated) original detections by projected foot point."""
    cand = []
    for pid, s in P:
        j = np.searchsorted(s[:, 0], stamp)
        best = None
        for jj in (j - 1, j):
            if 0 <= jj < len(s) and abs(s[jj, 0] - stamp) < 6e7: best = jj if best is None or abs(s[jj, 0] - stamp) < abs(s[best, 0] - stamp) else best
        if best is None: continue
        xy = tc.world_to_rig_xy(s[best, 1:3], stamp)
        uv, z = tc.project_world(np.array([xy[0], xy[1], 0.0]))
        if z[0] > 0.3: cand.append((pid, uv[0]))
    out = [None] * len(dets)
    if not cand or not dets: return out
    C = np.full((len(dets), len(cand)), 9.0)
    for a, d in enumerate(dets):
        h = max(d[3] - d[1], 40)
        foot = np.array([(d[0] + d[2]) / 2, d[3]])
        for b, (pid, uv) in enumerate(cand):
            e = np.abs(foot - uv)
            if trunc(d): e[1] = 0 if uv[1] > 700 else e[1]
            C[a, b] = math.hypot(*e) / h
    for a, b in vc.hungarian(C):
        if C[a, b] < 0.6: out[a] = cand[b][0]
    return out


def people(S, t0=-1e9, t1=1e9):
    D = vc.load_dets(S)
    if D is None: return None
    P = load_tracks(S)
    fr = [D[k] for k in sorted(D) if t0 <= D[k]["t"] < t1]
    if not fr: return None
    cnt_o, cnt_i = [], []
    tot = {"o": 0, "i": 0, "m50": 0, "m30": 0, "m30_lenient": 0, "mcen": 0}
    binst = {b[0]: {"o": 0, "m30": 0, "m50": 0, "i": 0, "i_m30": 0} for b in BINS}
    binst["cut-off (border)"] = {"o": 0, "m30": 0, "m50": 0, "i": 0, "i_m30": 0}
    pairs = []
    unmatched_o, unmatched_i = [], []
    series = []
    for f in fr:
        O = [d for d in f["o"] if d[4] >= CONF]; I = [d for d in f["i"] if d[4] >= CONF]; IL = [d for d in f["i"] if d[4] >= 0.2]
        cnt_o.append(len(O)); cnt_i.append(len(I))
        m50 = vc.match(O, I, 0.5); m30 = vc.match(O, I, 0.3); ml = vc.match(O, IL, 0.3)
        tot["o"] += len(O); tot["i"] += len(I); tot["m50"] += len(m50); tot["m30"] += len(m30); tot["m30_lenient"] += len(ml)
        # centre-distance matching (scale-insensitive): dist < 0.5 * orig height
        if O and I:
            C = np.array([[math.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2) / max(a[3] - a[1], 20) for b in I] for a in O])
            tot["mcen"] += sum(1 for r, c in vc.hungarian(C) if C[r, c] < 0.5)
        ids = ids_for(O, P, f["stamp"])
        idmap = {tuple(d[:4]): ids[j] for j, d in enumerate(O)}
        s30 = {tuple(p[:4]) for p, q, _ in m30}; s50 = {tuple(p[:4]) for p, q, _ in m50}; si30 = {tuple(q[:4]) for p, q, _ in m30}
        for d in O:
            b = "cut-off (border)" if trunc(d) else hbin(d)
            binst[b]["o"] += 1; binst[b]["m30"] += tuple(d[:4]) in s30; binst[b]["m50"] += tuple(d[:4]) in s50
            if tuple(d[:4]) not in s30: unmatched_o.append((f["t"], d[:5], idmap.get(tuple(d[:4]))))
        for d in I:
            b = "cut-off (border)" if trunc(d) else hbin(d)
            binst[b]["i"] += 1; binst[b]["i_m30"] += tuple(d[:4]) in si30
            if tuple(d[:4]) not in si30: unmatched_i.append((f["t"], d[:5]))
        for p, q, v in m30:
            pairs.append({"t": f["t"], "o": p, "i": q, "iou": v, "id": idmap.get(tuple(p[:4])), "others": max([vc.iou(p, x) for x in O if x is not p] + [0])})
        series.append((f["t"], len(O), len(I), len(m30)))
    co, ci = np.array(cnt_o), np.array(cnt_i)
    res = {"frames": len(fr), "orig_dets": tot["o"], "isaac_dets": tot["i"],
           "count": {"orig_mean": r3(co.mean()), "isaac_mean": r3(ci.mean()), "mean_signed_diff_isaac_minus_orig": r3((ci - co).mean()),
                     "mae": r3(np.abs(ci - co).mean()), "frac_equal": r3((ci == co).mean()), "frac_absdiff_ge2": r3((np.abs(ci - co) >= 2).mean())},
           "recall_iou50": r3(tot["m50"] / max(tot["o"], 1)), "precision_iou50": r3(tot["m50"] / max(tot["i"], 1)),
           "recall_iou30": r3(tot["m30"] / max(tot["o"], 1)), "precision_iou30": r3(tot["m30"] / max(tot["i"], 1)),
           "recall_iou30_isaac_conf0.2": r3(tot["m30_lenient"] / max(tot["o"], 1)),
           "recall_centre_dist": r3(tot["mcen"] / max(tot["o"], 1))}
    bt = {}
    for b, v in binst.items():
        bt[b] = {"orig_n": v["o"], "recall30": r3(v["m30"] / v["o"]) if v["o"] else None, "recall50": r3(v["m50"] / v["o"]) if v["o"] else None,
                 "isaac_n": v["i"], "precision30": r3(v["i_m30"] / v["i"]) if v["i"] else None}
    res["by_height_bin"] = bt
    # geometry of matched pairs (non-truncated)
    G = [p for p in pairs if not trunc(p["o"]) and not trunc(p["i"])]
    if G:
        dc = np.array([[(p["i"][0] + p["i"][2] - p["o"][0] - p["o"][2]) / 2, (p["i"][1] + p["i"][3] - p["o"][1] - p["o"][3]) / 2] for p in G])
        df = np.array([[(p["i"][0] + p["i"][2] - p["o"][0] - p["o"][2]) / 2, p["i"][3] - p["o"][3]] for p in G])
        hr = np.array([(p["i"][3] - p["i"][1]) / (p["o"][3] - p["o"][1]) for p in G])
        wr = np.array([(p["i"][2] - p["i"][0]) / (p["o"][2] - p["o"][0]) for p in G])
        ho = np.array([p["o"][3] - p["o"][1] for p in G])
        res["matched_geometry"] = {"n": len(G), "median_iou": r3(med([p["iou"] for p in G])),
                                   "centre_offset_px_median_abs": r3(med(np.hypot(*dc.T))), "centre_dx_median": r3(med(dc[:, 0])), "centre_dy_median": r3(med(dc[:, 1])),
                                   "foot_offset_px_median_abs": r3(med(np.hypot(*df.T))), "foot_offset_px_p90": r3(float(np.percentile(np.hypot(*df.T), 90))),
                                   "foot_dx_median": r3(med(df[:, 0])), "foot_dy_median": r3(med(df[:, 1])),
                                   "foot_offset_rel_height_median": r3(med(np.hypot(*df.T) / ho)),
                                   "height_ratio_median": r3(med(hr)), "height_ratio_p10_p90": [r3(float(np.percentile(hr, 10))), r3(float(np.percentile(hr, 90)))],
                                   "width_ratio_median": r3(med(wr))}
        gb = {}
        for name, a, b in BINS:
            sel = (ho >= a) & (ho < b)
            if sel.sum() >= 5:
                gb[name] = {"n": int(sel.sum()), "foot_px": r3(med(np.hypot(*df[sel].T))), "height_ratio": r3(med(hr[sel]))}
        res["matched_geometry"]["by_bin"] = gb
    if pairs:
        co_ = np.array([p["o"][4] for p in pairs]); ci_ = np.array([p["i"][4] for p in pairs])
        res["confidence"] = {"orig_mean_matched": r3(co_.mean()), "isaac_mean_matched": r3(ci_.mean()), "frac_isaac_lower": r3((ci_ < co_).mean()),
                             "orig_mean_all": r3(np.mean([d[4] for f in fr for d in f["o"] if d[4] >= CONF] or [0])),
                             "isaac_mean_all": r3(np.mean([d[4] for f in fr for d in f["i"] if d[4] >= CONF] or [0]))}
    # near-camera / cut-off pairs and unmatched
    cut_o = [u for u in unmatched_o if trunc(u[1])]
    res["cut_off_unmatched_orig_times"] = sorted({round(u[0], 1) for u in cut_o})[:40]
    res["unmatched_orig_by_id"] = {}
    for u in unmatched_o:
        k = u[2] or "?"; res["unmatched_orig_by_id"][k] = res["unmatched_orig_by_id"].get(k, 0) + 1
    # appearance
    A = []
    for p in pairs:
        o, i = p["o"], p["i"]
        if trunc(o) or trunc(i) or (o[3] - o[1]) < 70 or p["others"] > 0.1 or p["iou"] < 0.4: continue
        rec = {"t": p["t"], "id": p["id"], "h": round(o[3] - o[1])}
        ok = True
        for part, off in (("upper", 5), ("lower", 9)):
            co_, ci_ = np.array(o[off:off + 3]), np.array(i[off:off + 3])
            if o[off + 3] < 30 or i[off + 3] < 30: ok = False; break
            rec[part] = {"ratio_rgb": [round(float(v), 3) for v in ci_ / np.maximum(co_, 1e-4)], "lum_ratio": round(lum(ci_) / max(lum(co_), 1e-4), 3),
                         "dE": round(float(np.linalg.norm(lin2lab(ci_) - lin2lab(co_))), 1),
                         "orig_srgb": [int(v) for v in lin2srgb(co_)], "isaac_srgb": [int(v) for v in lin2srgb(ci_)]}
        if ok: A.append(rec)
    app = {"n_pairs": len(A)}
    if A:
        for part in ("upper", "lower"):
            lr = np.array([a[part]["lum_ratio"] for a in A]); de = np.array([a[part]["dE"] for a in A])
            app[part] = {"lum_ratio_median": r3(med(lr)), "lum_ratio_p10_p90": [r3(float(np.percentile(lr, 10))), r3(float(np.percentile(lr, 90)))],
                         "rgb_ratio_median": [r3(med([a[part]["ratio_rgb"][c] for a in A])) for c in range(3)],
                         "dE_median": r3(med(de)), "frac_dE_gt20": r3((de > 20).mean()), "frac_lum_off_2x": r3((np.abs(np.log2(lr)) > 1).mean())}
        per = {}
        for a in A:
            if a["id"] is None: continue
            per.setdefault(a["id"], []).append(a)
        app["per_id"] = {}
        for pid, L in sorted(per.items()):
            if len(L) < 3: continue
            e = {"n": len(L)}
            for part in ("upper", "lower"):
                e[part] = {"lum_ratio": r3(med([a[part]["lum_ratio"] for a in L])), "dE": r3(med([a[part]["dE"] for a in L])),
                           "orig_srgb": [int(med([a[part]["orig_srgb"][c] for a in L])) for c in range(3)],
                           "isaac_srgb": [int(med([a[part]["isaac_srgb"][c] for a in L])) for c in range(3)]}
            e["flag"] = any(e[p]["dE"] > 20 or abs(math.log2(max(e[p]["lum_ratio"], 1e-3))) > 1 for p in ("upper", "lower"))
            app["per_id"][pid] = e
    res["appearance"] = app
    res["_series"] = series
    return res


def bgsum(S):
    p = os.path.join(vc.OUTD, f"{S}_bg.json")
    if not os.path.exists(p): return None
    J = json.load(open(p)); R = J["frames"]
    def summ(rows):
        if not rows: return None
        g = lambda k: [r[k] for r in rows if r.get(k) is not None]
        return {"n": len(rows), "psnr_median": r3(med(g("psnr"))), "mae_median": r3(med(g("mae"))), "mae_p90": r3(float(np.percentile(g("mae"), 90))),
                "ssim_median": r3(med(g("ssim"))), "mae_top_third": r3(med(g("mae_top"))), "mae_bottom_two_thirds": r3(med(g("mae_bottom"))),
                "ssim_top_third": r3(med(g("ssim_top"))), "ssim_bottom": r3(med(g("ssim_bottom"))),
                "ratio_rgb_lin_median": [r3(med([r["ratio_rgb"][c] for r in rows])) for c in range(3)],
                "frac_bg_px_absdiff_gt20": r3(med(g("frac_px_diff_gt20"))), "bg_frac_median": r3(med(g("bg_frac"))),
                "mae_full_frame_median": r3(med(g("mae_full")))}
    out = {"masked_with_dets": J["masked_with_dets"], "all": summ(R)}
    if S == "S01":
        out["rig_steady_0_26s"] = summ([r for r in R if r["t"] < 26]); out["rig_move_26_41s"] = summ([r for r in R if r["t"] >= 26])
        out["move_recorded_bg_windows"] = summ([r for r in R if any(a <= r["t"] < b for a, b in RECBG)])
        out["move_rendered_plate_windows"] = summ([r for r in R if r["t"] >= 26 and not any(a <= r["t"] < b for a, b in RECBG)])
    if S == "S02":
        out["rig_move_41_50.5s"] = summ([r for r in R if r["t"] < 50.5]); out["rig_steady_after_50.5s"] = summ([r for r in R if r["t"] >= 50.5])
    worst = sorted(R, key=lambda r: -r["mae"])[:5]
    out["worst_frames"] = [(r["t"], r["mae"], r["ssim"]) for r in worst]
    return out


if __name__ == "__main__":
    rep = {"detector": "yolo26m-seg (COCO, official weights), imgsz 1280, person class; counted/matched at conf>=%.1f" % CONF, "scenarios": {}}
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    for S in SCN:
        r = {"background": bgsum(S), "people": people(S)}
        if r["people"]:
            s = np.array(r["people"].pop("_series"))
            b = json.load(open(os.path.join(vc.OUTD, f"{S}_bg.json")))["frames"] if r["background"] else []
            fig, ax = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
            ax[0].plot(s[:, 0], s[:, 1], label="orig persons", color="#1f77b4"); ax[0].plot(s[:, 0], s[:, 2], label="Isaac persons", color="#d62728", alpha=.8)
            ax[0].plot(s[:, 0], s[:, 3], label="matched IoU>=0.3", color="#2ca02c", alpha=.7, lw=1); ax[0].legend(fontsize=8); ax[0].set_ylabel("count")
            if b: ax[1].plot([x["t"] for x in b], [x["mae"] for x in b], color="#555"); ax[1].set_ylabel("bg MAE (0-255)")
            ax[1].set_xlabel("t from recording start (s)"); fig.suptitle(S); fig.tight_layout()
            fig.savefig(os.path.join(vc.SHD, f"{S}_timeseries.png"), dpi=80); plt.close(fig)
        if S in SEGS:
            r["people_segments"] = {}
            for name, a, b_ in SEGS[S]:
                q = people(S, a, b_)
                if q:
                    q.pop("_series", None); q["appearance"].pop("per_id", None)
                r["people_segments"][name] = q
        rep["scenarios"][S] = r
    # pooled
    P = [rep["scenarios"][S]["people"] for S in SCN if rep["scenarios"][S]["people"]]
    if P:
        o = sum(p["orig_dets"] for p in P); i = sum(p["isaac_dets"] for p in P)
        rep["pooled"] = {"orig_dets": o, "isaac_dets": i,
                         "recall_iou50": r3(sum(p["recall_iou50"] * p["orig_dets"] for p in P) / o),
                         "recall_iou30": r3(sum(p["recall_iou30"] * p["orig_dets"] for p in P) / o),
                         "precision_iou50": r3(sum(p["precision_iou50"] * p["isaac_dets"] for p in P) / i),
                         "precision_iou30": r3(sum(p["precision_iou30"] * p["isaac_dets"] for p in P) / i)}
        bins = {}
        for p in P:
            for b, v in p["by_height_bin"].items():
                e = bins.setdefault(b, {"o": 0, "m30": 0, "m50": 0, "i": 0, "ip": 0})
                e["o"] += v["orig_n"]; e["i"] += v["isaac_n"]
                if v["orig_n"]: e["m30"] += v["recall30"] * v["orig_n"]; e["m50"] += v["recall50"] * v["orig_n"]
                if v["isaac_n"]: e["ip"] += v["precision30"] * v["isaac_n"]
        rep["pooled"]["by_height_bin"] = {b: {"orig_n": e["o"], "recall30": r3(e["m30"] / e["o"]) if e["o"] else None, "recall50": r3(e["m50"] / e["o"]) if e["o"] else None,
                                              "isaac_n": e["i"], "precision30": r3(e["ip"] / e["i"]) if e["i"] else None} for b, e in bins.items()}
    json.dump(rep, open(os.path.join(HERE, "report.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(rep.get("pooled"), indent=1))
