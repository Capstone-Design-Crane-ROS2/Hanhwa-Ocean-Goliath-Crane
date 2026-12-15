# Isaac real-bag format verification

Independent check of `out/real_bags/<S>/<bag>/bag` against the original 2026-11-19 bags. Main checker `verify_bag.py` uses its own sqlite + CDR parsing (no `bagio_real`); `rosbags_check.py` re-reads every message of both bags with the third-party `rosbags` package; `align_check.py` is a content-timing sanity check; `probe_timing.py` (image foreground masks) and `probe_lidar_z.py` (above-ground LiDAR changes) are sharper person-timing probes. Per-bag details: `results/`.

## Format (pass/fail)

| Scen | msgs | tables/topics/QoS | counts | (topic,ts) order | stamps+frame_ids | metadata.yaml | image h/w/enc/step | lidar struct (n, offset_time, line, pads) | points struct | points==lidar | camera_info / tf_static byte-identical | rosbags reader | labels_isaac.json | bag/ only db3+yaml | all |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S01 | 2622 | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK |
| S02 | 1985 | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK |
| S03 | 1173 | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK |
| S04 | 5241 | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK |
| S05 | 2894 | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK |
| S06 | 952 | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK |
| S07 | 721 | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK |
| S08 | 5372 | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK |
| S09 | 3272 | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK |

## Content (what is allowed to differ)

| Scen | images | img MAD mean (min-max) | px exactly equal | LiDAR pts | xyz byte-identical | changed pts (ret moved / 0->ret / ret->0) | changed/scan median (max) | zero-range orig / isaac | img timing argmin (mean curve) | LiDAR timing argmax |
|---|---|---|---|---|---|---|---|---|---|---|
| S01 | 895 | 6.55 (2.89-11.81) | 12.65% | 8218656 | 98.223% | 146038 (145404 / 634 / 0) | 336 (626) | 45.25% / 45.24% | +0 (-0.05) | +0 (+0.07) |
| S02 | 674 | 9.21 (5.13-19.25) | 22.86% | 6198912 | 97.249% | 170516 (169829 / 687 / 0) | 544 (758) | 51.24% / 51.23% | +0 (+0.00) | +0 (-0.01) |
| S03 | 404 | 8.52 (6.91-14.08) | 0.77% | 3599712 | 98.065% | 69649 (69092 / 557 / 0) | 348 (579) | 51.73% / 51.71% | +1 (+0.66) | +0 (-0.05) |
| S04 | 1781 | 10.09 (6.37-18.33) | 1.14% | 16598016 | 96.962% | 504316 (498329 / 5987 / 0) | 607 (869) | 51.53% / 51.49% | +0 (+0.05) | +0 (-0.04) |
| S05 | 984 | 9.50 (8.04-16.55) | 1.21% | 9199104 | 97.297% | 248618 (246702 / 1915 / 1) | 503 (834) | 51.52% / 51.50% | +0 (+0.10) | +0 (-0.02) |
| S06 | 324 | 4.73 (1.62-10.26) | 2.27% | 2999712 | 98.172% | 54825 (53325 / 1500 / 0) | 298 (658) | 51.56% / 51.51% | +0 (-0.20) | +0 (-0.11) |
| S07 | 242 | 7.62 (3.42-9.67) | 1.29% | 2319936 | 97.908% | 48533 (48077 / 456 / 0) | 432 (577) | 51.52% / 51.50% | +0 (+0.04) | +0 (+0.06) |
| S08 | 1819 | 3.04 (1.73-7.11) | 2.08% | 16998432 | 99.287% | 121170 (119707 / 1463 / 0) | 118 (422) | 51.65% / 51.64% | +0 (+0.28) | +0 (+0.02) |
| S09 | 1107 | 3.27 (1.55-8.77) | 2.66% | 10459104 | 99.150% | 88944 (88591 / 353 / 0) | 161 (267) | 51.48% / 51.48% | +0 (+0.07) | +0 (+0.01) |

Notes: img MAD = mean |Isaac - original| over all pixels and channels (0-255). Timing columns: offset d (in frames / scans) at which the Isaac message best matches the original message k+d after removing the static background (image: per-pixel temporal median; LiDAR: IoU of 0.5 m world-xy voxels of changed points); 0 = aligned, -1 = Isaac shows the state of one message earlier.

## Mismatches

None in any bag.

## v7b -> v8 comparison

| Scen | img timing (align) v7b -> v8 | img fg-mask probe v7b -> v8: frames (ms) | img argmin=0 v7b / v8 | LiDAR timing (align) v7b -> v8 | LiDAR z>0.3 m probe v7b -> v8 | img MAD v7b -> v8 | px equal v7b -> v8 | xyz identical v7b -> v8 | changed pts v7b -> v8 | refl changed v7b -> v8 |
|---|---|---|---|---|---|---|---|---|---|---|
| S01 | +0 (-0.05) -> +0 (-0.05) | +0 (+0.00, +0 ms) -> +0 (+0.00, +0 ms) | 21% / 21% | +0 (+0.06) -> +0 (+0.07) | +0 (-0.00) -> +0 (-0.00) | 6.55 -> 6.55 | 12.65% -> 12.65% | 98.223% -> 98.223% | 146046 -> 146038 | 40343 -> 40240 |
| S02 | +0 (+0.00) -> +0 (+0.00) | +0 (+0.01, +0 ms) -> +0 (+0.01, +0 ms) | 26% / 26% | +0 (+0.00) -> +0 (-0.01) | +0 (+0.04) -> +0 (+0.04) | 9.21 -> 9.21 | 22.86% -> 22.86% | 97.248% -> 97.249% | 170565 -> 170516 | 51481 -> 51545 |
| S03 | +1 (+0.69) -> +1 (+0.66) | +1 (+0.84, +28 ms) -> +1 (+0.83, +28 ms) | 11% / 11% | +0 (-0.03) -> +0 (-0.05) | +0 (+0.04) -> +0 (+0.03) | 8.52 -> 8.52 | 0.75% -> 0.77% | 98.063% -> 98.065% | 69727 -> 69649 | 21042 -> 21085 |
| S04 | +0 (+0.05) -> +0 (+0.05) | +0 (+0.06, +2 ms) -> +0 (+0.06, +2 ms) | 32% / 32% | +0 (-0.03) -> +0 (-0.04) | +0 (-0.04) -> +0 (-0.04) | 10.09 -> 10.09 | 1.14% -> 1.14% | 96.960% -> 96.962% | 504568 -> 504316 | 141158 -> 140896 |
| S05 | +0 (+0.11) -> +0 (+0.10) | +0 (+0.07, +2 ms) -> +0 (+0.07, +2 ms) | 27% / 27% | +0 (-0.01) -> +0 (-0.02) | +0 (+0.02) -> +0 (+0.02) | 9.50 -> 9.50 | 1.21% -> 1.21% | 97.298% -> 97.297% | 248567 -> 248618 | 66567 -> 66536 |
| S06 | +0 (-0.20) -> +0 (-0.20) | +0 (-0.03, -1 ms) -> +0 (-0.04, -2 ms) | 42% / 42% | +0 (-0.15) -> +0 (-0.11) | +0 (-0.05) -> +0 (-0.04) | 4.73 -> 4.73 | 2.24% -> 2.27% | 98.170% -> 98.172% | 54880 -> 54825 | 18709 -> 18658 |
| S07 | +0 (+0.03) -> +0 (+0.04) | +0 (+0.07, +2 ms) -> +0 (+0.07, +2 ms) | 67% / 67% | +0 (+0.06) -> +0 (+0.06) | +0 (-0.04) -> +0 (-0.04) | 7.62 -> 7.62 | 1.29% -> 1.29% | 97.910% -> 97.908% | 48498 -> 48533 | 18744 -> 18835 |
| S08 | +0 (+0.25) -> +0 (+0.28) | n/a (no people) | 8% / 9% | +0 (-0.01) -> +0 (+0.02) | +0 (-0.00) -> +0 (-0.01) | 2.66 -> 3.04 | 2.09% -> 2.08% | 99.282% -> 99.287% | 122110 -> 121170 | 27206 -> 27038 |
| S09 | +0 (+0.07) -> +0 (+0.07) | +0 (-0.07, -2 ms) -> +0 (-0.07, -2 ms) | 31% / 31% | +0 (+0.01) -> +0 (+0.01) | +0 (+0.03) -> +0 (+0.02) | 3.26 -> 3.27 | 2.66% -> 2.66% | 99.143% -> 99.150% | 89617 -> 88944 | 13988 -> 13973 |

Bags with people (S08 excluded). Image timing, align mean-curve optimum (frames): v7b -0.20..+0.69 (median +0.04), v8 -0.20..+0.66 (median +0.04); median shift +0.00 frame.
Image fg-mask probe vertex (frames): v7b -0.07..+0.84 (median +0.03, +1 ms), v8 -0.07..+0.83 (median +0.03, +1 ms).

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
