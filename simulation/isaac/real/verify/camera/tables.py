"""report.json -> tables.md (markdown tables pasted into report.md)."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "report.json"), encoding="utf-8"))
L = []
f = lambda v: "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))

L.append("### Background (pixels outside dilated person boxes of either image)\n")
L.append("| scen | frames | bg frac | PSNR dB | MAE (0-255) | MAE p90 | SSIM | MAE top 1/3 | MAE bottom 2/3 | lin RGB ratio Isaac/orig | full-frame MAE |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|")
for S, r in R["scenarios"].items():
    b = r["background"]
    if not b: continue
    for key in [k for k in b if k not in ("masked_with_dets", "worst_frames") and b[k]]:
        a = b[key]
        L.append(f"| {S} {'' if key == 'all' else key} | {a['n']} | {f(a['bg_frac_median'])} | {f(a['psnr_median'])} | {f(a['mae_median'])} | {f(a['mae_p90'])} | {f(a['ssim_median'])} | {f(a['mae_top_third'])} | {f(a['mae_bottom_two_thirds'])} | {' / '.join(f(x) for x in a['ratio_rgb_lin_median'])} | {f(a['mae_full_frame_median'])} |")

L.append("\n### People: counts and box matching (Isaac boxes vs original boxes, conf >= 0.4)\n")
L.append("| scen | frames | mean n orig | mean n Isaac | mean(Isaac-orig) | count MAE | frames equal | recall@0.5 | prec@0.5 | recall@0.3 | prec@0.3 | recall@0.3 (Isaac conf>=0.2) | recall centre-dist |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for S, r in R["scenarios"].items():
    p = r["people"]
    if not p: continue
    c = p["count"]
    L.append(f"| {S} | {p['frames']} | {f(c['orig_mean'])} | {f(c['isaac_mean'])} | {f(c['mean_signed_diff_isaac_minus_orig'])} | {f(c['mae'])} | {f(c['frac_equal'])} | {f(p['recall_iou50'])} | {f(p['precision_iou50'])} | {f(p['recall_iou30'])} | {f(p['precision_iou30'])} | {f(p['recall_iou30_isaac_conf0.2'])} | {f(p['recall_centre_dist'])} |")
if "pooled" in R:
    q = R["pooled"]
    L.append(f"| **pooled** | | | | | | | {f(q['recall_iou50'])} | {f(q['precision_iou50'])} | {f(q['recall_iou30'])} | {f(q['precision_iou30'])} | | |")

L.append("\n### People: matched-box geometry (IoU >= 0.3, boxes not cut by the image border)\n")
L.append("| scen | pairs | median IoU | centre offset px | foot offset px (median / p90) | foot dx, dy px | foot offset / box h | height ratio Isaac/orig (p10-p90) | width ratio | conf orig / Isaac (matched) |")
L.append("|---|---|---|---|---|---|---|---|---|---|")
for S, r in R["scenarios"].items():
    p = r["people"]
    if not p or "matched_geometry" not in p: continue
    g = p["matched_geometry"]; c = p.get("confidence", {})
    L.append(f"| {S} | {g['n']} | {f(g['median_iou'])} | {f(g['centre_offset_px_median_abs'])} | {f(g['foot_offset_px_median_abs'])} / {f(g['foot_offset_px_p90'])} | {f(g['foot_dx_median'])}, {f(g['foot_dy_median'])} | {f(g['foot_offset_rel_height_median'])} | {f(g['height_ratio_median'])} ({f(g['height_ratio_p10_p90'][0])}-{f(g['height_ratio_p10_p90'][1])}) | {f(g['width_ratio_median'])} | {f(c.get('orig_mean_matched'))} / {f(c.get('isaac_mean_matched'))} |")

L.append("\n### People by distance (original box height) - pooled over scenarios\n")
L.append("| bin | orig boxes | recall@0.3 | recall@0.5 | Isaac boxes | precision@0.3 |")
L.append("|---|---|---|---|---|---|")
for b, v in R.get("pooled", {}).get("by_height_bin", {}).items():
    L.append(f"| {b} | {v['orig_n']} | {f(v['recall30'])} | {f(v['recall50'])} | {v['isaac_n']} | {f(v['precision30'])} |")
L.append("\nPer scenario (recall@0.3 / precision@0.3, n orig):\n")
bins = list(R.get("pooled", {}).get("by_height_bin", {}).keys())
L.append("| scen | " + " | ".join(bins) + " |"); L.append("|---|" + "---|" * len(bins))
for S, r in R["scenarios"].items():
    p = r["people"]
    if not p: continue
    cells = []
    for b in bins:
        v = p["by_height_bin"].get(b)
        cells.append("-" if not v or not v["orig_n"] else f"{f(v['recall30'])} / {f(v['precision30'])} (n={v['orig_n']})")
    L.append(f"| {S} | " + " | ".join(cells) + " |")

L.append("\n### Appearance (matched, unoccluded, box h >= 70 px; median linear-RGB colour of the person mask in the upper 18-50 % / lower 55-88 % of the box)\n")
L.append("| scen | pairs | upper lum ratio Isaac/orig (p10-p90) | upper RGB ratio | upper frac >2x off | lower lum ratio (p10-p90) | lower RGB ratio | lower frac >2x off |")
L.append("|---|---|---|---|---|---|---|---|")
for S, r in R["scenarios"].items():
    p = r["people"]
    if not p or not p["appearance"].get("upper"): continue
    a = p["appearance"]; u, l = a["upper"], a["lower"]
    L.append(f"| {S} | {a['n_pairs']} | {f(u['lum_ratio_median'])} ({f(u['lum_ratio_p10_p90'][0])}-{f(u['lum_ratio_p10_p90'][1])}) | {' / '.join(f(x) for x in u['rgb_ratio_median'])} | {f(u['frac_lum_off_2x'])} | {f(l['lum_ratio_median'])} ({f(l['lum_ratio_p10_p90'][0])}-{f(l['lum_ratio_p10_p90'][1])}) | {' / '.join(f(x) for x in l['rgb_ratio_median'])} | {f(l['frac_lum_off_2x'])} |")
L.append("\nPer person (track id from projecting real/tracks/Sxx.json foot points onto the original boxes), flagged when a median luminance ratio is off by >2x or dE76 > 20. sRGB medians orig -> Isaac:\n")
L.append("| scen | id | n | upper orig -> Isaac (lum ratio) | lower orig -> Isaac (lum ratio) | flag |")
L.append("|---|---|---|---|---|---|")
for S, r in R["scenarios"].items():
    p = r["people"]
    if not p: continue
    for pid, e in p["appearance"].get("per_id", {}).items():
        L.append(f"| {S} | {pid} | {e['n']} | {e['upper']['orig_srgb']} -> {e['upper']['isaac_srgb']} ({f(e['upper']['lum_ratio'])}) | {e['lower']['orig_srgb']} -> {e['lower']['isaac_srgb']} ({f(e['lower']['lum_ratio'])}) | {'**FLAG**' if e['flag'] else ''} |")
open(os.path.join(HERE, "tables.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("ok", len(L))
