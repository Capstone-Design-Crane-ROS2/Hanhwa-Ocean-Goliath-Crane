"""<prev>/metrics.json vs metrics.json -> before_after.md + before_after.json.
python before_after.py [prev_dir=v2] [label_prev=v2] [label_cur=v3]   (v1->v2 was: python before_after.py v1 v1 v2)"""
import glob, json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
PREV = sys.argv[1] if len(sys.argv) > 1 else "v2"
LA = sys.argv[2] if len(sys.argv) > 2 else "v2"
LB = sys.argv[3] if len(sys.argv) > 3 else "v3"
SUF = sys.argv[4] if len(sys.argv) > 4 else ""   # output suffix, e.g. _v2v4
A = json.load(open(os.path.join(H, PREV, "metrics.json"))); B = json.load(open(os.path.join(H, "metrics.json")))
TA = {os.path.basename(f)[:3]: json.load(open(f)) for f in sorted(glob.glob(os.path.join(H, PREV, "res", "S0?_team.json")))}
TB = {os.path.basename(f)[:3]: json.load(open(f)) for f in sorted(glob.glob(os.path.join(H, "res", "S0?_team.json")))}
pc = lambda v: "-" if v is None else f"{100*v:.1f}"
f2 = lambda v: "-" if v is None else f"{v:.2f}"
AR = "→"
tot = lambda M, f: sum(f(e) for e in M.values())


def untouched_any(e, min_scans=20):
    """cluster-scans of orig person-like tracks (>= min_scans) left as real returns, any displacement"""
    return sum(u["scans"] for u in e["untouched_tracks"] if u["scans"] >= min_scans)


def gfill_spread(e):
    """ground-fill and orig-ground z spread (p90-p10, m), median over 5 m range bins with n >= 200 (5-35 m)"""
    G = e["ground_z_med_p10_p90_n_by_5m"]; out = {}
    for k in ("orig", "fill"):
        v = [b[2] - b[1] for b in G[k][1:] if b and b[3] >= 200]
        out[k] = round(float(np.median(v)), 3) if v else None
    return out


def row(e):
    o, p, t, r = e["object"], e["phantom"], e["temporal"], e["reflectivity"]
    pr = o["pts_ratio_isaac_over_orig_med_by_range"]
    return dict(identical=e["point"]["identical_frac"], recall=o["recall_replaced"], precision=o["precision_generated"],
                off=o["centroid_offset_m_med_p90"], iso=p["phantom_isolated_ge1p5m"], iso_pl=p["phantom_isolated_person_like"],
                contra=p["phantom_isolated_contradicted_by_orig_rays"], ph_s=p["phantom_isolated_seconds"],
                unrepl_moving=o["orig_untouched_on_long_moving_track"], unrepl_any=untouched_any(e), untouched=o["orig_untouched"],
                vanished=p["vanished_any"], vanished_pl=p["vanished_person_like"],
                ratio={k: pr[k][0] for k in ("0-5m", "5-10m", "10-15m", "15-20m")},
                width=o["width_diff_m_p10_p50_p90"][1], depth=o["depth_diff_m_p10_p50_p90"], zmax=o["zmax_diff_m_p10_p50_p90"],
                ks_person=r["KS_isaac_person_changed_vs_orig_person"], ks_ground=r["KS_groundfill_vs_orig_ground"],
                refl_med=(r["orig_person"]["p50"] if r["orig_person"] else None, r["isa_person_changed"]["p50"] if r["isa_person_changed"] else None),
                gfill=gfill_spread(e), cov=(t["coverage_med"], t["coverage_p10"]), spurious=o["spurious_generated"], missed=o["missed_replaced"])


L = [f"| scen | identical % | recall repl. | precision gen. | centroid med/p90 (m) | isolated phantoms (person-like) | contradicted | phantom s | unreplaced real people: moving tracks / any track >=20 scans | vanished | track cov. med/p10 |",
     "|---|---|---|---|---|---|---|---|---|---|---|"]
L2 = [f"| scen | pts ratio 5-10 m | pts ratio 10-15 m | pts ratio 15-20 m | width diff p50 (m) | depth diff p50 (m) | zmax diff p10 (m) | refl. KS person | refl. p50 orig / Isaac | refl. KS ground-fill | ground z spread p90-p10 orig / fill (m) |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
js = {}
for sc in B:
    a, b = row(A[sc]), row(B[sc]); js[sc] = {LA: a, LB: b}
    L.append(f"| {sc} | {100*a['identical']:.2f}{AR}{100*b['identical']:.2f} | {pc(a['recall'])}{AR}{pc(b['recall'])} | {pc(a['precision'])}{AR}{pc(b['precision'])} | "
             f"{f2(a['off'][0])}/{f2(a['off'][1])}{AR}{f2(b['off'][0])}/{f2(b['off'][1])} | {a['iso']} ({a['iso_pl']}){AR}{b['iso']} ({b['iso_pl']}) | {a['contra']}{AR}{b['contra']} | "
             f"{a['ph_s']}{AR}{b['ph_s']} | {a['unrepl_moving']} / {a['unrepl_any']}{AR}{b['unrepl_moving']} / {b['unrepl_any']} | {a['vanished']}{AR}{b['vanished']} | "
             f"{pc(a['cov'][0])}/{pc(a['cov'][1])}{AR}{pc(b['cov'][0])}/{pc(b['cov'][1])} |")
    L2.append(f"| {sc} | {f2(a['ratio']['5-10m'])}{AR}{f2(b['ratio']['5-10m'])} | {f2(a['ratio']['10-15m'])}{AR}{f2(b['ratio']['10-15m'])} | {f2(a['ratio']['15-20m'])}{AR}{f2(b['ratio']['15-20m'])} | "
              f"{f2(a['width'])}{AR}{f2(b['width'])} | {f2(a['depth'][1])}{AR}{f2(b['depth'][1])} | {f2(a['zmax'][0])}{AR}{f2(b['zmax'][0])} | "
              f"{a['ks_person']:.3f}{AR}{b['ks_person']:.3f} | {a['refl_med'][0]}/{a['refl_med'][1]}{AR}{b['refl_med'][0]}/{b['refl_med'][1]} | {a['ks_ground']:.3f}{AR}{b['ks_ground']:.3f} | "
              f"{f2(a['gfill']['orig'])}/{f2(a['gfill']['fill'])}{AR}{f2(b['gfill']['orig'])}/{f2(b['gfill']['fill'])} |")


def pool(M):
    o = tot(M, lambda e: e["object"]["orig_replaced"]); i = tot(M, lambda e: e["object"]["isaac_generated"])
    return dict(recall=round(tot(M, lambda e: e["object"]["recall_replaced"] * e["object"]["orig_replaced"]) / o, 4),
                precision=round(tot(M, lambda e: e["object"]["precision_generated"] * e["object"]["isaac_generated"]) / i, 4),
                orig_replaced=o, isaac_generated=i,
                iso_phantoms=tot(M, lambda e: e["phantom"]["phantom_isolated_ge1p5m"]), iso_phantoms_person=tot(M, lambda e: e["phantom"]["phantom_isolated_person_like"]),
                contradicted=tot(M, lambda e: e["phantom"]["phantom_isolated_contradicted_by_orig_rays"]),
                phantom_s=round(tot(M, lambda e: e["phantom"]["phantom_isolated_seconds"]), 1),
                untouched_moving=tot(M, lambda e: e["object"]["orig_untouched_on_long_moving_track"]), untouched_any=tot(M, untouched_any),
                untouched_clusters=tot(M, lambda e: e["object"]["orig_untouched"]),
                vanished=tot(M, lambda e: e["phantom"]["vanished_any"]), vanished_pl=tot(M, lambda e: e["phantom"]["vanished_person_like"]),
                missed=tot(M, lambda e: e["object"]["missed_replaced"]), spurious=tot(M, lambda e: e["object"]["spurious_generated"]),
                identical=round(tot(M, lambda e: e["point"]["identical_frac"] * e["point"]["points"]) / tot(M, lambda e: e["point"]["points"]), 5))


p1, p2 = pool(A), pool(B)
js["pooled"] = {LA: p1, LB: p2}
L.append(f"| **pooled** | {100*p1['identical']:.2f}{AR}{100*p2['identical']:.2f} | {pc(p1['recall'])}{AR}{pc(p2['recall'])} | {pc(p1['precision'])}{AR}{pc(p2['precision'])} | | "
         f"{p1['iso_phantoms']} ({p1['iso_phantoms_person']}){AR}{p2['iso_phantoms']} ({p2['iso_phantoms_person']}) | {p1['contradicted']}{AR}{p2['contradicted']} | {p1['phantom_s']}{AR}{p2['phantom_s']} | "
         f"{p1['untouched_moving']} / {p1['untouched_any']}{AR}{p2['untouched_moving']} / {p2['untouched_any']} | {p1['vanished']}{AR}{p2['vanished']} | |")
L3 = [f"| scen | recall touched | precision touched | centroid med/p90 (m) | recall all | precision all |", "|---|---|---|---|---|---|"]
js["team"] = {}
for sc in TB:
    a, b = TA.get(sc), TB[sc]
    if not a: continue
    oa, ob = a["centroid_offset_touched_med_p90"] or [None, None], b["centroid_offset_touched_med_p90"] or [None, None]
    L3.append(f"| {sc} | {pc(a['recall_touched'])}{AR}{pc(b['recall_touched'])} | {pc(a['precision_touched'])}{AR}{pc(b['precision_touched'])} | {f2(oa[0])}/{f2(oa[1])}{AR}{f2(ob[0])}/{f2(ob[1])} | "
              f"{pc(a['recall_all'])}{AR}{pc(b['recall_all'])} | {pc(a['precision_all'])}{AR}{pc(b['precision_all'])} |")
    js["team"][sc] = {LA: a, LB: b}
for lab, T in ((LA, TA), (LB, TB)):
    o_t = sum(v["o_t"] for v in T.values()); i_t = sum(v["i_t"] for v in T.values()); m_t = sum(v["m_t"] for v in T.values())
    js["team"].setdefault("pooled", {})[lab] = dict(recall_touched=round(m_t / max(1, o_t), 4), precision_touched=round(m_t / max(1, i_t), 4))
tp = js["team"]["pooled"]
L3.append(f"| **pooled** | {pc(tp[LA]['recall_touched'])}{AR}{pc(tp[LB]['recall_touched'])} | {pc(tp[LA]['precision_touched'])}{AR}{pc(tp[LB]['precision_touched'])} | | | |")
txt = "\n".join([f"### Object / phantom ({LA}{AR}{LB})", ""] + L + ["", f"### Density / shape / reflectivity / ground fill ({LA}{AR}{LB})", ""] + L2 +
                ["", f"### Team chain, every 2nd scan ({LA}{AR}{LB})", ""] + L3) + "\n"
open(os.path.join(H, f"before_after{SUF}.md"), "w", encoding="utf-8").write(txt)
json.dump(js, open(os.path.join(H, f"before_after{SUF}.json"), "w"), indent=1)
print(txt)
