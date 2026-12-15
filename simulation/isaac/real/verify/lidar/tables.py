"""metrics.json -> markdown tables (tables.md) used in report.md."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
M = json.load(open(os.path.join(HERE, "metrics.json")))
V = json.load(open(os.path.join(HERE, "metrics_t06.json"))) if os.path.exists(os.path.join(HERE, "metrics_t06.json")) else {}
f = lambda v, d=3: "-" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else str(v))
pc = lambda v: "-" if v is None else f"{100*v:.1f}"
L = []
L.append("### Point level\n")
L.append("| scen | scans | points | identical % | changed % | zero-range orig % | zero-range Isaac % | chg ret->ret | chg 0->ret | chg ret->0 | chg->above gnd | chg->ground | offset_time/line changed | max ray dev (deg) | PC2==Custom |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for sc, e in M.items():
    p = e["point"]
    L.append(f"| {sc} | {p['scans']} | {p['points']:,} | {100*p['identical_frac']:.2f} | {100*p['changed_frac']:.2f} | {100*p['orig_zero_frac']:.2f} | {100*p['isaac_zero_frac']:.2f} | {p['changed_ret_to_ret']:,} | {p['changed_zero_to_ret']:,} | {p['changed_ret_to_zero']:,} | {p['changed_to_above_ground']:,} | {p['changed_to_ground']:,} | {p['offset_time_changed']}/{p['line_changed']} | {p['ray_dir_max_deviation_deg']:.1e} | {'yes' if p['pc2_custom_mismatch_scans']==0 else 'NO'} |")
L.append("\n### Reflectivity (0-255)\n")
L.append("| scen | orig person pts p10/p50/p90 (mean) | Isaac person changed pts p10/p50/p90 (mean) | KS | orig ground p10/p50/p90 | Isaac ground-fill p10/p50/p90 | KS |")
L.append("|---|---|---|---|---|---|---|")
for sc, e in M.items():
    r = e["reflectivity"]
    g = lambda k: "-" if not r[k] else f"{r[k]['p10']}/{r[k]['p50']}/{r[k]['p90']} ({r[k]['mean']:.0f})"
    L.append(f"| {sc} | {g('orig_person')} | {g('isa_person_changed')} | {f(r['KS_isaac_person_changed_vs_orig_person'])} | {g('orig_ground')} | {g('isa_groundfill')} | {f(r['KS_groundfill_vs_orig_ground'])} |")
L.append("\n### Object level (person-like dynamic clusters; Hungarian on centroid, gate 1 m)\n")
L.append("| scen | orig/Isaac person clusters | recall all | precision all | recall (replaced orig) | precision (Isaac-generated) | missed (no cl. / merged) | spurious gen. | centroid off. med/p90 (m) | pts ratio 0-5/5-10/10-15/15-20 m | zmax diff p10/p50/p90 | width diff p50 | depth diff p50 | |count diff|/scan |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for sc, e in M.items():
    o = e["object"]; pr = o["pts_ratio_isaac_over_orig_med_by_range"]
    rr = "/".join(f(pr[k][0], 2) for k in ("0-5m", "5-10m", "10-15m", "15-20m"))
    L.append(f"| {sc} | {o['orig_person_clusters']}/{o['isaac_person_clusters']} | {pc(o['recall_all'])} | {pc(o['precision_all'])} | {pc(o['recall_replaced'])} | {pc(o['precision_generated'])} | {o['missed_replaced']} ({o['miss_reason']['no_cluster_1m']}/{o['miss_reason']['merged_or_filtered']}) | {o['spurious_generated']} | {f(o['centroid_offset_m_med_p90'][0],2)}/{f(o['centroid_offset_m_med_p90'][1],2)} | {rr} | {'/'.join(f(x,2) for x in o['zmax_diff_m_p10_p50_p90'])} | {f(o['width_diff_m_p10_p50_p90'][1],2)} | {f(o['depth_diff_m_p10_p50_p90'][1],2)} | {f(o['person_count_diff_orig_minus_isaac_mean_abs'],2)} |")
L.append("\n### Untouched / phantom / vanished\n")
L.append("| scen | orig person cl. left untouched (real pts kept) | ...of which on long moving tracks | Isaac clusters identical to orig | phantom any-shape (per scan) | isolated phantom >=1.5 m (person-like) | ...contradicted by orig rays | isolated phantom seconds | top source track/src | vanished (person-like), median pts, median range |")
L.append("|---|---|---|---|---|---|---|---|---|---|")
for sc, e in M.items():
    o = e["object"]; p = e["phantom"]
    top = ", ".join(f"{k}:{v}" for k, v in p["phantom_isolated_by_track"][:3])
    L.append(f"| {sc} | {o['orig_untouched']} | {o['orig_untouched_on_long_moving_track']} | {o['isaac_trivial_identical']} | {p['phantom_any']} ({p['phantom_per_scan']}) | {p['phantom_isolated_ge1p5m']} ({p['phantom_isolated_person_like']}) | {p['phantom_isolated_contradicted_by_orig_rays']} | {p['phantom_isolated_seconds']} | {top} | {p['vanished_any']} ({p['vanished_person_like']}), {f(p['vanished_pts_med'],0)}, {f(p['vanished_range_med'],1)} m |")
L.append("\n### Temporal (orig person tracks >= 10 scans, replaced clusters only)\n")
L.append("| scen | orig tracks | coverage median | coverage p10 | tracks >= 90 % | tracks < 50 % | Isaac tracks | Isaac track coverage med | spurious Isaac tracks (scans) | fragments orig/Isaac |")
L.append("|---|---|---|---|---|---|---|---|---|---|")
for sc, e in M.items():
    t = e["temporal"]
    L.append(f"| {sc} | {t['orig_tracks']} | {pc(t['coverage_med'])} | {pc(t['coverage_p10'])} | {pc(t['frac_tracks_cov_ge_0p9'])} | {pc(t['frac_tracks_cov_lt_0p5'])} | {t['isaac_tracks']} | {pc(t['isaac_track_coverage_med'])} | {t['isaac_spurious_tracks']} ({t['isaac_spurious_track_scans']}) | {t['n_track_fragments_orig']}/{t['n_track_fragments_isaac']} |")
L.append("\n### FOV / crowd / range splits (recall over replaced orig person clusters)\n")
L.append("| scen | in camera FOV (n) | outside FOV (n) | crowd nn<1.5 m (n) | isolated | offset crowd med/p90 | offset isolated med/p90 | range <5 m recall / prec | range >=15 m recall / prec |")
L.append("|---|---|---|---|---|---|---|---|---|")
for sc, e in M.items():
    o = e["object"]; a = e["range_lt5m"]; b = e["range_ge15m"]
    L.append(f"| {sc} | {pc(o['recall_in_fov'])} ({o['n_in_fov']}) | {pc(o['recall_out_fov'])} ({o['n_out_fov']}) | {pc(o['recall_crowd'])} ({o['n_crowd']}) | {pc(o['recall_isolated'])} | {'/'.join(f(x,2) for x in o['offset_crowd_med_p90'])} | {'/'.join(f(x,2) for x in o['offset_isolated_med_p90'])} | {pc(a['recall_replaced'])} / {pc(a['precision_generated'])} | {pc(b['recall_replaced'])} / {pc(b['precision_generated'])} |")
L.append("\n### Edge-case windows\n")
L.append("| window | scans | recall repl. | precision gen. | centroid off. med/p90 | spurious gen. | missed | isolated phantoms (person-like) | phantom s |")
L.append("|---|---|---|---|---|---|---|---|---|")
for sc, e in M.items():
    for k, v in e.items():
        if not k.startswith("edge_") or k.endswith("_temporal") or k.endswith("_phantom"):
            continue
        ph = e.get(k + "_phantom")
        phs = f"{ph['phantom_isolated_ge1p5m']} ({ph['phantom_isolated_person_like']}) | {ph['phantom_isolated_seconds']}" if ph else "- | -"
        L.append(f"| {sc} {k[5:]} | {v['scans']} | {pc(v['recall_replaced'])} | {pc(v['precision_generated'])} | {'/'.join(f(x,2) for x in v['centroid_offset_m_med_p90'])} | {v['spurious_generated']} | {v['missed_replaced']} | {phs} |")
if V:
    L.append("\n### Sensitivity: clustering tolerance 0.6 m (team value) instead of 0.45 m\n")
    L.append("| scen | recall repl. 0.45 / 0.6 | precision gen. 0.45 / 0.6 | centroid med 0.45 / 0.6 |")
    L.append("|---|---|---|---|")
    for sc in M:
        if sc not in V: continue
        a, b = M[sc]["object"], V[sc]["object"]
        L.append(f"| {sc} | {pc(a['recall_replaced'])} / {pc(b['recall_replaced'])} | {pc(a['precision_generated'])} / {pc(b['precision_generated'])} | {f(a['centroid_offset_m_med_p90'][0],2)} / {f(b['centroid_offset_m_med_p90'][0],2)} |")
open(os.path.join(HERE, "tables.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
