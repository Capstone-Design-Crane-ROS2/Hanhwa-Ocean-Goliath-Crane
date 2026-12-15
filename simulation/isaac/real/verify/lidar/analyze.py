"""Aggregate res/<S>.json -> metrics (per scenario + edge cases), plots, report.json, report.md."""
import glob, json, math, os, sys
import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "res")
HFOV2 = math.degrees(math.atan(640 / 903.995))  # camera half horizontal FOV (deg)
RBINS = [0, 5, 10, 15, 20, 35]


def q(a, ps=(50, 90)):
    a = np.asarray(a, float)
    return [round(float(np.percentile(a, p)), 3) for p in ps] if len(a) else [None] * len(ps)


def track(scans, side="o", gate=0.7, max_gap=3):
    """Simple Hungarian tracker over consecutive scans; writes rec['tid']."""
    tracks = {}  # tid -> dict(last_k, x, y)
    nid = 0
    for s in scans:
        cur = s[side]
        act = [tid for tid, tr in tracks.items() if s["k"] - tr["k"] <= max_gap * max(1, s.get("_step", 1))]
        if cur and act:
            A = np.array([[c["cx"], c["cy"]] for c in cur]); B = np.array([[tracks[t]["x"], tracks[t]["y"]] for t in act])
            D = np.linalg.norm(A[:, None] - B[None], axis=2)
            r, c = linear_sum_assignment(np.where(D < gate, D, 1e6))
            asg = {int(i): act[j] for i, j in zip(r, c) if D[i, j] < gate}
        else:
            asg = {}
        for i, c in enumerate(cur):
            tid = asg.get(i)
            if tid is None:
                tid = nid; nid += 1
                tracks[tid] = dict(k0=s["k"], n=0, x0=c["cx"], y0=c["cy"], disp=0.0)
            tr = tracks[tid]
            tr.update(k=s["k"], x=c["cx"], y=c["cy"]); tr["n"] += 1
            tr["disp"] = max(tr["disp"], math.hypot(c["cx"] - tr["x0"], c["cy"] - tr["y0"]))
            c["tid"] = tid
    return tracks


def fov_out(c, s):
    ang = math.degrees(math.atan2(c["cy"] - s["sy"], c["cx"] - s["sx"])) - s.get("yaw", 0.0)
    return abs((ang + 180) % 360 - 180) > HFOV2


def metrics(scans, trk_o=None, trk_i=None, min_track=10):
    """scans: list of scan records (already filtered). Returns dict."""
    no = ni = nm = 0
    rep_o = rep_m = gen_i = gen_m = 0
    untouched_o = 0; untouched_long_moving = 0
    trivial_i = ghost_i = 0
    spurious_gen = 0; missed_rep = 0
    miss_reason = dict(no_cluster_1m=0, merged_or_filtered=0)
    dist, ratio_bins, dz, dw, dd = [], {i: [] for i in range(len(RBINS) - 1)}, [], [], []
    resid = []
    fov = dict(in_o=0, in_m=0, out_o=0, out_m=0)
    crowd = dict(o=0, m=0, iso_o=0, iso_m=0, dist_crowd=[], dist_iso=[])
    cnt_diff = []
    for s in scans:
        O, I, M = s["o"], s["i"], s["m"]
        mo = {a: (b, d) for a, b, d in M}; mi = {b: a for a, b, d in M}
        no += len(O); ni += len(I); nm += len(M)
        cnt_diff.append(sum(c["resid"] < 0.5 for c in O) - sum(c["chg"] >= 0.5 for c in I))
        for a, c in enumerate(O):
            matched = a in mo
            if c["resid"] < 0.5:
                rep_o += 1; rep_m += matched
                resid.append(c["resid"])
                if not matched:
                    missed_rep += 1
                    if c.get("near_any", 99) > 1.0: miss_reason["no_cluster_1m"] += 1
                    else: miss_reason["merged_or_filtered"] += 1
                o_out = fov_out(c, s)
                fov["out_o" if o_out else "in_o"] += 1; fov["out_m" if o_out else "in_m"] += matched
                if c.get("nn", 99) < 1.5:
                    crowd["o"] += 1; crowd["m"] += matched
                else:
                    crowd["iso_o"] += 1; crowd["iso_m"] += matched
            else:
                untouched_o += 1
                if trk_o is not None and "tid" in c:
                    tr = trk_o[c["tid"]]
                    if tr["n"] >= 20 and tr["disp"] > 1.0: untouched_long_moving += 1
            if matched:
                b, d = mo[a]; ci = I[b]
                if ci["trivial"]:
                    continue
                dist.append(d)
                if c.get("nn", 99) < 1.5: crowd["dist_crowd"].append(d)
                else: crowd["dist_iso"].append(d)
                rb = np.searchsorted(RBINS, c["r"], side="right") - 1
                if 0 <= rb < len(RBINS) - 1: ratio_bins[rb].append(ci["n"] / c["n"])
                dz.append(ci["zmax"] - c["zmax"]); dw.append(ci["w"] - c["w"]); dd.append(ci["d"] - c["d"])
        for b, c in enumerate(I):
            if c["trivial"]: trivial_i += 1
            elif c["chg"] >= 0.5:
                gen_i += 1; gen_m += b in mi
                if b not in mi: spurious_gen += 1
            elif c["ghost"] >= 0.5: ghost_i += 1
    r = dict(scans=len(scans), orig_person_clusters=no, isaac_person_clusters=ni, matched=nm,
             recall_all=round(nm / no, 4) if no else None, precision_all=round(nm / ni, 4) if ni else None,
             orig_replaced=rep_o, recall_replaced=round(rep_m / rep_o, 4) if rep_o else None,
             isaac_generated=gen_i, precision_generated=round(gen_m / gen_i, 4) if gen_i else None,
             missed_replaced=missed_rep, miss_reason=miss_reason, spurious_generated=spurious_gen,
             orig_untouched=untouched_o, orig_untouched_on_long_moving_track=untouched_long_moving,
             isaac_trivial_identical=trivial_i, isaac_ghost_residual=ghost_i,
             residual_frac_of_replaced_orig_med_p90=q(resid),
             centroid_offset_m_med_p90=q(dist), n_pairs=len(dist),
             pts_ratio_isaac_over_orig_med_by_range={f"{RBINS[i]}-{RBINS[i+1]}m": [q(v, (50,))[0], len(v)] for i, v in ratio_bins.items()},
             zmax_diff_m_p10_p50_p90=q(dz, (10, 50, 90)), width_diff_m_p10_p50_p90=q(dw, (10, 50, 90)),
             depth_diff_m_p10_p50_p90=q(dd, (10, 50, 90)),
             recall_in_fov=round(fov["in_m"] / fov["in_o"], 4) if fov["in_o"] else None, n_in_fov=fov["in_o"],
             recall_out_fov=round(fov["out_m"] / fov["out_o"], 4) if fov["out_o"] else None, n_out_fov=fov["out_o"],
             recall_crowd=round(crowd["m"] / crowd["o"], 4) if crowd["o"] else None, n_crowd=crowd["o"],
             recall_isolated=round(crowd["iso_m"] / crowd["iso_o"], 4) if crowd["iso_o"] else None,
             offset_crowd_med_p90=q(crowd["dist_crowd"]), offset_isolated_med_p90=q(crowd["dist_iso"]),
             person_count_diff_orig_minus_isaac_mean_abs=round(float(np.mean(np.abs(cnt_diff))), 3) if cnt_diff else None)
    return r


def temporal(scans, trk_o, trk_i, min_track=10):
    cov = {}
    for s in scans:
        mo = {a for a, b, d in s["m"]}
        for a, c in enumerate(s["o"]):
            if c["resid"] >= 0.5: continue
            cov.setdefault(c["tid"], []).append(a in mo)
    covs = [np.mean(v) for tid, v in cov.items() if len(v) >= min_track]
    icov = {}
    for s in scans:
        mi = {b for a, b, d in s["m"]}
        for b, c in enumerate(s["i"]):
            if c["chg"] < 0.5: continue
            icov.setdefault(c["tid"], []).append(b in mi)
    icovs = [np.mean(v) for v in icov.values() if len(v) >= min_track]
    spur_tracks = [len(v) for v in icov.values() if len(v) >= min_track and np.mean(v) < 0.2]
    return dict(orig_tracks=len(covs), coverage_med=q(covs, (50,))[0], coverage_p10=q(covs, (10,))[0],
                frac_tracks_cov_ge_0p9=round(float(np.mean(np.array(covs) >= 0.9)), 3) if covs else None,
                frac_tracks_cov_lt_0p5=round(float(np.mean(np.array(covs) < 0.5)), 3) if covs else None,
                isaac_tracks=len(icovs), isaac_track_coverage_med=q(icovs, (50,))[0],
                isaac_spurious_tracks=len(spur_tracks), isaac_spurious_track_scans=int(sum(spur_tracks)),
                n_track_fragments_orig=len(cov), n_track_fragments_isaac=len(icov))


TRK_CACHE = {}
TRACKS_DIR = os.environ.get("TRACKS", "tracks_refined")


def near_track(sc, t, x, y):
    """Nearest builder-track person at time t (linear interp inside presence segments, as Isaac renders);
    src = sample src, or 'gapNs' when t falls in an inter-sample gap > 1 s (v1 tracks without segments)."""
    from vcommon import REC0, REAL
    if sc not in TRK_CACHE:
        tr = json.load(open(os.path.join(REAL, TRACKS_DIR, sc + ".json"), encoding="utf-8"))
        L = []
        for p in tr["people"]:
            S = p["samples"]
            if isinstance(S, str):
                import ast; S = ast.literal_eval(S)
            ts = np.array([q[0] for q in S], float)
            segs = p.get("segments") or [[ts[0], ts[-1]]]
            L.append((p["id"], ts, np.array([q[1:3] for q in S], float), [q[6] for q in S], segs))
        TRK_CACHE[sc] = L
    T = REC0 + t * 1e9; best = (9.0, None, None)
    for pid, ts, xy, src, segs in TRK_CACHE[sc]:
        if not any(a - 5e7 <= T <= b + 5e7 for a, b in segs):
            continue
        j = int(np.clip(np.searchsorted(ts, T), 1, len(ts) - 1))
        gap = (ts[j] - ts[j - 1]) / 1e9
        p = np.array([np.interp(T, ts, xy[:, 0]), np.interp(T, ts, xy[:, 1])])
        d = float(np.hypot(*(p - [x, y])))
        sr = f"gap{gap:.0f}s" if gap > 1.0 else src[j if abs(ts[j] - T) < abs(ts[j - 1] - T) else j - 1]
        if d < best[0]: best = (d, pid, sr)
    return best


def phantoms(scans, sc):
    """Any-shape change-involved clusters: Isaac-generated without an orig replaced cluster within 1 m (phantom) and
    orig replaced clusters without an Isaac-generated one within 1 m (vanished)."""
    n_ia = n_oa = 0; ph = []; va = []
    for s in scans:
        mi = {b for a, b, d in s["ma"]}; mo = {a for a, b, d in s["ma"]}
        n_ia += len(s["ia"]); n_oa += len(s["oa"])
        ph += [(s["t"], c) for b, c in enumerate(s["ia"]) if b not in mi]
        va += [(s["t"], c) for a, c in enumerate(s["oa"]) if a not in mo]
    iso = [(t, c) for t, c in ph if c.get("near_o", 99) >= 1.5]
    src = {}
    for t, c in iso:
        d, pid, sr = near_track(sc, t, c["cx"], c["cy"])
        key = f"{pid}/{sr}" if d < 1.0 else "no_track_within_1m"
        src[key] = src.get(key, 0) + 1
    top = sorted(src.items(), key=lambda kv: -kv[1])[:6]
    n = max(1, len(scans))
    return dict(isaac_generated_any=n_ia, phantom_any=len(ph), phantom_per_scan=round(len(ph) / n, 3),
                phantom_isolated_ge1p5m=len(iso), phantom_isolated_person_like=sum(c["pl"] for t, c in iso),
                phantom_isolated_contradicted_by_orig_rays=sum(c["o_far"] >= 0.5 for t, c in iso),
                phantom_isolated_pts_med=q([c["n"] for t, c in iso], (50,))[0],
                phantom_isolated_range_med=q([c["r"] for t, c in iso], (50,))[0],
                phantom_isolated_seconds=round(len({round(t, 1) for t, c in iso}) * 0.1, 1),
                phantom_isolated_by_track=top,
                orig_replaced_any=n_oa, vanished_any=len(va), vanished_person_like=sum(c["pl"] for t, c in va),
                vanished_pts_med=q([c["n"] for t, c in va], (50,))[0], vanished_range_med=q([c["r"] for t, c in va], (50,))[0])


def untouched_tracks(scans, sc, trk_o, min_n=20):
    """Orig person-like dynamic tracks whose points were left (mostly) unchanged in Isaac = real returns kept."""
    acc = {}
    for s in scans:
        for c in s["o"]:
            if c["resid"] >= 0.5 and "tid" in c:
                acc.setdefault(c["tid"], []).append((s["t"], c["cx"], c["cy"], c["n"], c["zmax"], c["r"]))
    out = []
    for tid, v in acc.items():
        if len(v) < min_n: continue
        v = np.array(v); tr = trk_o[tid]
        d, pid, sr = near_track(sc, float(np.median(v[:, 0])), float(np.median(v[:, 1])), float(np.median(v[:, 2])))
        out.append(dict(t0=round(float(v[0, 0]), 1), t1=round(float(v[-1, 0]), 1), scans=len(v), x=round(float(np.median(v[:, 1])), 2),
                        y=round(float(np.median(v[:, 2])), 2), pts_med=float(np.median(v[:, 3])), zmax_med=round(float(np.median(v[:, 4])), 2),
                        range_med=round(float(np.median(v[:, 5])), 1), track_disp_m=round(tr["disp"], 2),
                        nearest_builder_track=[pid, sr, round(d, 2)]))
    return sorted(out, key=lambda e: -e["scans"])


def refl_stats(h):
    h = np.asarray(h, float)
    if h.sum() == 0: return None
    c = np.cumsum(h) / h.sum(); v = np.arange(256)
    return dict(n=int(h.sum()), mean=round(float((h * v).sum() / h.sum()), 2),
                p10=int(np.searchsorted(c, 0.1)), p50=int(np.searchsorted(c, 0.5)), p90=int(np.searchsorted(c, 0.9)),
                frac_ge_100=round(float(h[100:].sum() / h.sum()), 4))


def ks(h1, h2):
    a, b = np.asarray(h1, float), np.asarray(h2, float)
    if a.sum() == 0 or b.sum() == 0: return None
    return round(float(np.abs(np.cumsum(a) / a.sum() - np.cumsum(b) / b.sum()).max()), 4)


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else ""
    out = {}
    for f in sorted(glob.glob(os.path.join(RES, f"S0?{tag}.json"))):
        R = json.load(open(f))
        sc = R["scenario"]; S = R["scans"]
        trk_o = track(S, "o"); trk_i = track(S, "i")
        pt = R["points"]; n = pt["n"]
        point = dict(scans=pt["scans"], points=n, identical_frac=round(pt["identical"] / n, 5), changed_frac=round(pt["changed"] / n, 5),
                     orig_zero_frac=round(pt["orig_zero"] / n, 4), isaac_zero_frac=round(pt["isa_zero"] / n, 4),
                     changed_ret_to_ret=pt["ret_ret"], changed_ret_to_zero=pt["ret_zero"], changed_zero_to_ret=pt["zero_ret"],
                     changed_to_above_ground=pt["isa_changed_above"], changed_to_ground=pt["isa_changed_ground"],
                     changed_farther_than_orig=pt["isa_changed_longer_than_orig"],
                     offset_time_changed=pt["offset_time_changed"], line_changed=pt["line_changed"],
                     ray_dir_max_deviation_deg=pt["ray_angle_deg_max"], pc2_custom_mismatch_scans=pt["pc2_mismatch_scans"])
        H = R["hist"]
        refl = {k: refl_stats(v) for k, v in H.items()}
        refl["KS_isaac_person_changed_vs_orig_person"] = ks(H["isa_person_changed"], H["orig_person"])
        refl["KS_groundfill_vs_orig_ground"] = ks(H["isa_groundfill"], H["orig_ground"])
        ent = dict(point=point, reflectivity=refl, ground_z_med_p10_p90_n_by_5m=R["ground_z_by_5m_bin"],
                   object=metrics(S, trk_o, trk_i), temporal=temporal(S, trk_o, trk_i), phantom=phantoms(S, sc), untouched_tracks=untouched_tracks(S, sc, trk_o))
        # edge cases
        t0 = S[0]["t"]
        if sc == "S01":
            ent["edge_rig_steady_0_26s"] = metrics([s for s in S if s["t"] < 26.0], trk_o)
            ent["edge_rig_move_26_41s"] = metrics([s for s in S if s["t"] >= 26.0], trk_o)
            ent["edge_rig_move_26_41s_temporal"] = temporal([s for s in S if s["t"] >= 26.0], trk_o, trk_i)
            ent["edge_rig_move_26_41s_phantom"] = phantoms([s for s in S if s["t"] >= 26.0], sc)
            ent["edge_rig_steady_0_26s_phantom"] = phantoms([s for s in S if s["t"] < 26.0], sc)
        if sc == "S02":
            ent["edge_rig_move_41_50p5s"] = metrics([s for s in S if s["t"] < 50.5], trk_o)
            ent["edge_rig_steady_50p5s_on"] = metrics([s for s in S if s["t"] >= 50.5], trk_o)
        if sc == "S09":
            ent["edge_near_rig_first_9s"] = metrics([s for s in S if s["t"] < t0 + 9.0], trk_o)
            ent["edge_near_rig_first_9s_phantom"] = phantoms([s for s in S if s["t"] < t0 + 9.0], sc)
            near = [dict(s, o=[c for c in s["o"]], m=s["m"]) for s in S]
            ent["edge_rest_9s_on"] = metrics([s for s in S if s["t"] >= t0 + 9.0], trk_o)
        # range < 5 m for all
        def rfilt(s, lo, hi):
            keep = [a for a, c in enumerate(s["o"]) if lo <= c["r"] < hi]
            remap = {a: j for j, a in enumerate(keep)}
            ikeep = [b for b, c in enumerate(s["i"]) if lo - 0.5 <= c["r"] < hi + 0.5]
            iremap = {b: j for j, b in enumerate(ikeep)}
            return dict(s, o=[s["o"][a] for a in keep], i=[s["i"][b] for b in ikeep],
                        m=[(remap[a], iremap[b], d) for a, b, d in s["m"] if a in remap and b in iremap])
        ent["range_lt5m"] = metrics([rfilt(s, 0, 5) for s in S])
        ent["range_ge15m"] = metrics([rfilt(s, 15, 99) for s in S])
        if sc == "S06":
            tl = S[-1]["t"]
            ent["edge_last_5s"] = metrics([s for s in S if s["t"] >= tl - 5], trk_o)
            ent["edge_last_5s_phantom"] = phantoms([s for s in S if s["t"] >= tl - 5], sc)
        out[sc] = ent
        print(sc, json.dumps(ent["object"]), json.dumps(ent["temporal"]), json.dumps(ent["phantom"]))
    json.dump(out, open(os.path.join(HERE, f"metrics{tag}.json"), "w"), indent=1)
