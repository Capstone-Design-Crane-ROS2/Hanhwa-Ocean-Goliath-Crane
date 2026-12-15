"""Aggregate results/*.json -> report.json + report.md"""
import glob
import json
import os

import numpy as np
# paths: folders of this repository unless set in the environment (see README)
_ISAAC_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
RDIR = os.environ.get("REPORT_DIR", HERE)  # where report.md / report.json are written
ISA = os.path.join(_ISAAC_DIR, "out", "real_bags")


def load(p):
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def cmin_v(curve, fn):
    """integer arg-extremum offset + parabolic sub-frame vertex"""
    c = np.asarray(curve, float)
    j = int(fn(c))
    v = float(j)
    if 0 < j < len(c) - 1:
        den = c[j - 1] - 2 * c[j] + c[j + 1]
        if den != 0:
            v = j + 0.5 * (c[j - 1] - c[j + 1]) / den
    return j - len(c) // 2, v - len(c) // 2


def cmin(curve, fn):
    return "%+d (%+.2f)" % cmin_v(curve, fn)


rows, full = [], {}
ONLY = os.environ.get("ONLY", "").split()  # optional scenario filter, e.g. "S03 S06 S08"
for p in sorted(glob.glob(os.path.join(RES, "*.json"))):
    if p.endswith((".rosbags.json", ".align.json", ".timing.json", ".lidarz.json", ".stale.json", ".labels.json")):
        continue
    R = load(p)
    if ONLY and R["scenario"][:3] not in ONLY:
        continue
    bag = R["bag"]
    rb = load(p[:-5] + ".rosbags.json")
    al = load(p[:-5] + ".align.json")
    tm = load(p[:-5] + ".timing.json")
    lz = load(p[:-5] + ".lidarz.json")
    lb = load(p[:-5] + ".labels.json")
    rep = load(os.path.join(os.path.dirname(R["isaac"]), "isaac_bag_report.json"))
    mm = R["mismatches"]
    has = lambda pre: sum(v["count"] for k, v in mm.items() if k.startswith(pre))
    hdr_bad = sum(v["count"] for k, v in mm.items() if k.endswith(("_stamp", "_fid", "_header")) or k in
                  ("camera_info_header", "tf_header"))
    bi = R["byte_identical_messages_per_topic"]
    L, P, I = R["lidar"], R["points"], R["image"]
    chk = dict(
        sqlite_tables=R["sqlite_master_equal"] and R["schema_table_equal"] and R["metadata_table_equal"],
        topics_types_qos=R["topics_table_equal"],
        counts=R["counts"]["orig"] == R["counts"]["isaac"],
        index_topic_ts_order=R["index_identical"] and not has("row"),
        header_stamps_frame_ids=hdr_bad == 0,
        metadata_yaml=R["metadata_yaml_identical"],
        image_geometry=has("image_") == 0,
        images_differ=I["byte_identical_to_orig"] == 0,
        lidar_structure=has("lidar_") == 0,
        points_structure=has("points_") == 0,
        points_vs_lidar_isaac=P["frac_consistent_isaac"] == 1.0,
        camera_info_identical=bi["/camera/camera/color/camera_info"]["identical"] == bi["/camera/camera/color/camera_info"]["total"],
        tf_static_identical=bi["/tf_static"]["identical"] == bi["/tf_static"]["total"],
        unchanged_lidar_pts_fully_identical=L["other_fields_changed_where_xyz_equal"] == 0,
        no_nonfinite=L["nonfinite_isaac"] == 0,
        sqlite_quick_check=R["isaac_integrity_check"] == "ok",
        rosbags_reader=bool(rb and rb["connections_equal"] and rb["duration_start_count_equal"]
                            and rb["header_fields_mismatch"] == 0),
    )
    if lb is not None:  # labels_isaac.json beside bag/ + bag/ holds only the original files (check_labels.py)
        chk["labels_isaac"] = lb["pass"]
        chk["bag_dir_only_original_files"] = lb["bag_dir_equal_to_orig"]
    row = dict(scenario=R["scenario"], bag=bag, checks=chk, all_pass=all(chk.values()),
               n_messages=R["n_messages"]["isaac"], counts=R["counts"]["isaac"],
               image_mad=I["mean_abs_diff"], image_frac_px_equal_mean=I["frac_pixels_equal"]["mean"],
               image_frames_identical_to_previous=I["frames_identical_to_previous"],
               lidar=dict(scans=L["scans"], pts=L["pts"], frac_xyz_bytes_equal=L["frac_xyz_bytes_equal"],
                          changed=L["pts"] - L["xyz_bytes_equal"], zero_to_return=L["zero_to_ret"],
                          return_to_zero=L["ret_to_zero"], return_moved=L["ret_moved"],
                          frac_zero_orig=L["frac_zero_orig"], frac_zero_isaac=L["frac_zero_isaac"],
                          changed_per_scan=L["changed_per_scan"], refl_changed=L["pts"] - L["refl_equal"],
                          tag_changed=L["pts"] - L["tag_equal"]),
               points_consistent=dict(isaac=P["frac_consistent_isaac"], orig=P["frac_consistent_orig"]),
               mismatches=mm, rosbags=rb, align=al, timing_probe=tm, lidar_z_probe=lz, labels=lb, isaac_bag_report=rep, file_size=R["file_size"])
    rows.append(row)
    full[bag] = R

json.dump(dict(bags=rows), open(os.path.join(RDIR, "report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

Y = lambda b: "OK" if b else "**FAIL**"
md = ["# Isaac real-bag format verification", "",
      "Independent check of `out/real_bags/<S>/<bag>/bag` against the original 2026-11-19 bags. "
      "Main checker `verify_bag.py` uses its own sqlite + CDR parsing (no `bagio_real`); `rosbags_check.py` "
      "re-reads every message of both bags with the third-party `rosbags` package; `align_check.py` is a content-"
      "timing sanity check; `probe_timing.py` (image foreground masks) and `probe_lidar_z.py` (above-ground LiDAR changes) are sharper person-timing probes. Per-bag details: `results/`.", "",
      "## Format (pass/fail)", "",
      "| Scen | msgs | tables/topics/QoS | counts | (topic,ts) order | stamps+frame_ids | metadata.yaml | "
      "image h/w/enc/step | lidar struct (n, offset_time, line, pads) | points struct | points==lidar | "
      "camera_info / tf_static byte-identical | rosbags reader | labels_isaac.json | bag/ only db3+yaml | all |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    c = r["checks"]
    md.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
        r["scenario"][:3], r["n_messages"], Y(c["sqlite_tables"] and c["topics_types_qos"]), Y(c["counts"]),
        Y(c["index_topic_ts_order"]), Y(c["header_stamps_frame_ids"]), Y(c["metadata_yaml"]),
        Y(c["image_geometry"]), Y(c["lidar_structure"]), Y(c["points_structure"]), Y(c["points_vs_lidar_isaac"]),
        Y(c["camera_info_identical"] and c["tf_static_identical"]), Y(c["rosbags_reader"]),
        Y(c["labels_isaac"]) if "labels_isaac" in c else "-",
        Y(c["bag_dir_only_original_files"]) if "bag_dir_only_original_files" in c else "-", Y(r["all_pass"])))
md += ["", "## Content (what is allowed to differ)", "",
       "| Scen | images | img MAD mean (min-max) | px exactly equal | LiDAR pts | xyz byte-identical | changed pts "
       "(ret moved / 0->ret / ret->0) | changed/scan median (max) | zero-range orig / isaac | img timing argmin "
       "(mean curve) | LiDAR timing argmax |",
       "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    L, m, a = r["lidar"], r["image_mad"], r["align"] or {}
    ia, la = a.get("image", {}), a.get("lidar", {})
    md.append("| %s | %d | %.2f (%.2f-%.2f) | %.2f%% | %d | %.3f%% | %d (%d / %d / %d) | %d (%d) | %.2f%% / %.2f%% | "
              "%s | %s |" % (
                  r["scenario"][:3], r["counts"]["/camera/camera/color/image_raw"], m["mean"], m["min"], m["max"],
                  100 * r["image_frac_px_equal_mean"], L["pts"], 100 * L["frac_xyz_bytes_equal"], L["changed"],
                  L["return_moved"], L["zero_to_return"], L["return_to_zero"], L["changed_per_scan"]["median"],
                  L["changed_per_scan"]["max"], 100 * L["frac_zero_orig"], 100 * L["frac_zero_isaac"],
                  cmin(ia["mean_curve"], np.argmin) if ia else "-",
                  cmin(la["mean_iou_curve"], np.argmax) if la else "-"))
md += ["", "Notes: img MAD = mean |Isaac - original| over all pixels and channels (0-255). Timing columns: offset d "
       "(in frames / scans) at which the Isaac message best matches the original message k+d after removing the "
       "static background (image: per-pixel temporal median; LiDAR: IoU of 0.5 m world-xy voxels of changed "
       "points); 0 = aligned, -1 = Isaac shows the state of one message earlier.", ""]
bad = [(r["scenario"], r["mismatches"]) for r in rows if r["mismatches"]]
md += ["## Mismatches", ""] + (["- %s: `%s`" % (s, json.dumps(m)[:600]) for s, m in bad] or ["None in any bag."])

# ---- PREV -> CUR comparison (previous results kept in PREV/report.json)
PREV, CUR = os.environ.get("PREV", "v7b"), os.environ.get("CUR", "v8")
VP = load(os.path.join(HERE, PREV, "report.json"))
cmp_rows = []


def probe_img(t):
    return None if not t or "vertex" not in t else (t["argmax"], t["vertex"], t["vertex_ms"])


def probe_lz(t):
    return None if not t or "vertex" not in t else (t["argmax"], t["vertex"])


if VP:
    prev = {r["bag"]: r for r in VP["bags"]}
    prev.update({r["bag"]: r for r in (VP.get("v7b") or {}).get("bags", [])})  # v7b rebuilt S03/S06/S08
    md += ["", "## %s -> %s comparison" % (PREV, CUR), "",
           "| Scen | img timing (align) {a} -> {b} | img fg-mask probe {a} -> {b}: frames (ms) | img argmin=0 {a} / {b} | "
           "LiDAR timing (align) {a} -> {b} | LiDAR z>0.3 m probe {a} -> {b} | img MAD {a} -> {b} | px equal {a} -> {b} | "
           "xyz identical {a} -> {b} | changed pts {a} -> {b} | refl changed {a} -> {b} |".format(a=PREV, b=CUR),
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        p = prev.get(r["bag"])
        if not p:
            continue
        ia2, ia3 = (p["align"] or {}).get("image"), (r["align"] or {}).get("image")
        la2, la3 = (p["align"] or {}).get("lidar"), (r["align"] or {}).get("lidar")
        t2, t3 = cmin_v(ia2["mean_curve"], np.argmin), cmin_v(ia3["mean_curve"], np.argmin)
        l2, l3 = cmin_v(la2["mean_iou_curve"], np.argmax), cmin_v(la3["mean_iou_curve"], np.argmax)
        people = not r["scenario"].startswith("S08")
        pi2, pi3 = probe_img(p.get("timing_probe")), probe_img(r.get("timing_probe"))
        pl2, pl3 = probe_lz(p.get("lidar_z_probe")), probe_lz(r.get("lidar_z_probe"))
        c = dict(scenario=r["scenario"], bag=r["bag"], has_people=people,
                 img_timing=[t2, t3], img_shift=t3[1] - t2[1],
                 img_probe=[pi2, pi3], lidar_z_probe=[pl2, pl3],
                 img_frac_argmin0=[ia2["frac_argmin_0"], ia3["frac_argmin_0"]],
                 lidar_timing=[l2, l3],
                 img_mad=[p["image_mad"]["mean"], r["image_mad"]["mean"]],
                 px_equal=[p["image_frac_px_equal_mean"], r["image_frac_px_equal_mean"]],
                 xyz_identical=[p["lidar"]["frac_xyz_bytes_equal"], r["lidar"]["frac_xyz_bytes_equal"]],
                 changed=[p["lidar"]["changed"], r["lidar"]["changed"]],
                 refl_changed=[p["lidar"]["refl_changed"], r["lidar"]["refl_changed"]])
        cmp_rows.append(c)
        fi = lambda t: "-" if not t else "%+d (%+.2f, %+.0f ms)" % t
        fl = lambda t: "-" if not t else "%+d (%+.2f)" % t
        md.append("| %s | %+d (%+.2f) -> %+d (%+.2f) | %s | %.0f%% / %.0f%% | %+d (%+.2f) -> %+d (%+.2f) | %s -> %s | "
                  "%.2f -> %.2f | %.2f%% -> %.2f%% | %.3f%% -> %.3f%% | %d -> %d | %d -> %d |" % (
                      r["scenario"][:3], *t2, *t3,
                      ("%s -> %s" % (fi(pi2), fi(pi3))) if people else "n/a (no people)",
                      100 * c["img_frac_argmin0"][0], 100 * c["img_frac_argmin0"][1], *l2, *l3, fl(pl2), fl(pl3),
                      *c["img_mad"], 100 * c["px_equal"][0], 100 * c["px_equal"][1],
                      100 * c["xyz_identical"][0], 100 * c["xyz_identical"][1], *c["changed"], *c["refl_changed"]))
    P = [c for c in cmp_rows if c["has_people"]]
    v = np.array([c["img_timing"][0][1] for c in P]), np.array([c["img_timing"][1][1] for c in P])
    md += ["", "Bags with people (S08 excluded). Image timing, align mean-curve optimum (frames): %s %+.2f..%+.2f "
           "(median %+.2f), %s %+.2f..%+.2f (median %+.2f); median shift %+.2f frame." % (
               PREV, v[0].min(), v[0].max(), np.median(v[0]), CUR, v[1].min(), v[1].max(), np.median(v[1]),
               np.median(v[1] - v[0]))]
    q = [(c["img_probe"][0], c["img_probe"][1]) for c in P if c["img_probe"][0] and c["img_probe"][1]]
    if q:
        a, b = np.array([x[0][1] for x in q]), np.array([x[1][1] for x in q])
        am, bm = np.array([x[0][2] for x in q]), np.array([x[1][2] for x in q])
        md += ["Image fg-mask probe vertex (frames): %s %+.2f..%+.2f (median %+.2f, %+.0f ms), %s %+.2f..%+.2f "
               "(median %+.2f, %+.0f ms)." % (PREV, a.min(), a.max(), np.median(a), np.median(am), CUR, b.min(),
                                               b.max(), np.median(b), np.median(bm))]
    rep = json.load(open(os.path.join(RDIR, "report.json"), encoding="utf-8"))
    rep["%s_to_%s" % (PREV, CUR)] = cmp_rows
    json.dump(rep, open(os.path.join(RDIR, "report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
open(os.path.join(RDIR, "report.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))

FINDINGS = """
## Findings (manual, v8 bags built 2026-11-28 08:28-08:59; baseline v7b = v7 + rebuilt S03/S06/S08, in `v7b/`)

- **Format: all 9 bags pass every check; no regression vs v7b.** sqlite DDL, `schema` (3, humble), `metadata` and
  `topics` tables (ids, names, types, serialization format, QoS strings) are identical; per-topic counts, every row's
  (id, topic_id, record timestamp) in id order, every header stamp and frame_id, image height/width/encoding/
  is_bigendian/step/data length, all non-pixel bytes of Image blobs, and metadata.yaml (byte-for-byte) are identical.
  camera_info and tf_static messages are byte-identical. The .db3 files have the same byte size as the originals;
  `pragma quick_check` = ok. No Isaac frame equals its original or repeats the previous frame; images_missing 0.
- **/livox/lidar**: header, timebase, point_num, lidar_id, rsvd, sequence length, every point's offset_time, line
  and stride pad byte, and all bytes outside the point array are identical. Unchanged-xyz points have unchanged
  reflectivity and tag (0 exceptions). No NaN/Inf; no changed point above world z 2.5 m (Isaac max 1.88 m).
  Changed-point counts equal the generator report in 8 bags; in S04 the generator counts 1 more (harmless).
- **/livox/points**: 100 % of points consistent with CustomMsg (xyz bitwise, intensity = reflectivity, tag, line,
  timestamp = timebase + offset_time); header/fields/steps/width/is_dense identical.
- **Independent reader**: `rosbags` 0.11.10 opens all 9 Isaac bags; connections, duration/start/end/message count
  equal the originals; every message of both bags deserializes with 0 header/field mismatches.
- **New: labels_isaac.json (`check_labels.py`) passes in all 9 bags.** It sits beside bag/ (none inside bag/); its
  frame keys are exactly the Isaac bag's image header stamps (0 missing, 0 extra; 242-1819 frames); the generator
  report has label_frames == images_from_isaac == bag image count and label_frames_missing 0. All 62,529 boxes are
  valid: numeric, 0 <= x1 < x2 <= 1280, 0 <= y1 < y2 <= 720 (x2/y2 are exclusive, = pixel max + 1 in make_bag.py,
  so 1280/720 at the image edge is correct), visible_px within the box area, visible_fraction in (0, 1], no pid
  twice in a frame. Frames without any box: S09 204, S03/S04/S05 1 each, others 0.
- **New: bag/ holds only bag_0.db3 and metadata.yaml in all 9 bags**, the same file set as the original bag/.
- **Content v7b -> v8**: essentially identical. img MAD within +-0.01 except S08 2.66 -> 3.04 (median 2.26 -> 2.33,
  max 8.46 -> 7.11: some frames changed content); exactly-equal pixels within 0.03 pt; LiDAR changed points
  within -0.8..+0.1 %; S06 generator frames_ball_bag_recorded 87 -> 104.
- **Timing (unchanged)**: LiDAR at 0 in all 9 bags (above-ground probe -0.04..+0.04 scan). Image fg-mask probe:
  S01/S02 0 ms, S04 +2, S05 +2, S06 -2, S07 +2, S09 -2 ms; S03 +28 ms as before (squat-transition offset, see
  `v6/report.md`).
"""
open(os.path.join(RDIR, "report.md"), "a", encoding="utf-8").write(FINDINGS)
