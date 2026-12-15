# Camera verification of the Isaac bags: v8 (final), 2026-11-28

This summary was written from the verification subagent's report; the subagent could not write .md files itself.

- **Numbers:** report.json, tables.md, compare.json (v1–v8), out\lag.txt, edgecheck.txt, lcheck.txt, labelcheck.json
- **Images:** sheets\ (uncaptioned), video\
- **Earlier rounds:** v1\ .. v7\, v7b\

## Method
The method is unchanged:
- 2,424 paired frames
- yolo26m-seg at imgsz 1280, conf 0.4
- IoU matching at 0.5 and 0.3
- lag.py, edgecheck, and a colour check (dE)

S01–S03 were detected on the GPU. S04–S09 were detected on the CPU at full precision, because the GPU was taken by YOLO training. Their original-image detections were reused from v7b. Unchanged scenarios moved by ≤ 0.003, so the effect of the device change is negligible.

## Results
| Item | v2 | v7b | v8 | Verdict |
|---|---|---|---|---|
| Pooled recall/precision @0.5 | 0.819/0.847 | 0.845/0.875 | **0.849/0.877** | best so far |
| Pooled recall/precision @0.3 | 0.910/0.942 | 0.917/0.949 | **0.922/0.952** | best so far |
| Horizontal lag | −42.7 ms | +5.4 ms | +5.6 ms | unchanged |
| S08 P09 recall @0.3/@0.5 | 0.87/0.80 | 0.43/0.34 | **0.82/0.72** | much improved |
| S08 recall/precision @0.5 | 0.688/0.606 | 0.498/0.509 | **0.630/0.569** | improved |
| S08 edge person height/area ratio | 0.94/1.23 | 1.04/0.92 | 1.13/1.66 | too large in some frames |
| S08 P11 at 320–345 s | dark | dark (0 % light blue) | **light blue in 100 % of frames**, brightness 1.23× | fixed |
| S06 after 227 s, extra people per frame | +0.75 | +0.87 | **+0.35** | improved |
| S06 P12 detected (of 94 frames; original: 1) | 94 | 73 | **26** | improved; now mostly behind the pole |
| S06 hoop paste | – | stair-steps | **mostly smooth** | improved |
| S03 squat height ratio, all (P02) | 1.02 (1.21) | 1.016 (1.19) | 1.016 (**1.126**) | improved |
| S03 P02 lower body dE / brightness | 25.2 / 4.5× | 12.8 / 2.35× | **10.9 / 2.16×** | improved; still flagged |
| S03 P02 upper body dE | 7.45 | 7.7 | 9.0 | slightly worse (green tint) |
| S09 duplicate, extra people per frame | +0.22 | +0.17 | **+0.09** | improved |
| Colour-flagged people | 11 | 1 | 1 (S03 P02 lower body) | unchanged |
| Background MAE | 1.64–3.48 | 1.64–3.30 | 1.64–3.30 | unchanged |

## Per scenario, recall/precision @0.5 (v2 / v7b / v8)
| | v2 | v7b | v8 |
|---|---|---|---|
| S01 | 0.872/0.931 | 0.883/0.950 | 0.879/0.947 |
| S02 | 0.808/0.828 | 0.845/0.862 | 0.845/0.864 |
| S03 | 0.681/0.757 | 0.768/0.845 | 0.767/0.845 |
| S04 | 0.867/0.904 | 0.887/0.917 | 0.887/0.917 |
| S05 | 0.883/0.907 | 0.882/0.903 | 0.885/0.905 |
| S06 | 0.897/0.870 | 0.883/0.868 | 0.886/**0.901** |
| S07 | 0.866/0.851 | 0.891/0.869 | 0.889/0.860 |
| S08 | 0.688/0.606 | 0.498/0.509 | **0.630/0.569** |
| S09 | 0.948/0.904 | 0.961/0.929 | 0.963/0.931 |

## Regressions in v8
1. **S07 ball bag:** YOLO again labels the ball bag on the stand as a person, in 40 frames (v7b: 1). S07 precision dropped from 0.869 to 0.860.
   - The render labels (labels_isaac.json) do not include this box.
2. **S08 edge person too large in some frames:** the box fit falls back to a fixed offset where no fit was found. For example, at 313.6 s the original shows only a sleeve at the edge, but Isaac shows his head and shoulders inside the frame.
3. **S03 P02 upper body:** a slight green tint (dE 7.7 → 9.0).

## labels_isaac.json (new; per-frame Isaac person boxes)
**Fit:** the render-label boxes match YOLO boxes on the Isaac images.
- Median IoU 0.971–0.979
- Offset 0.0–0.1 px
- 95–98 % of visible labels matched at IoU 0.5
- 95–99.8 % of YOLO boxes covered by a label

**Exceptions:**
- **S08:** 74 % of labels are matched. The unmatched labels are thin left-edge slivers and P09's hooded back, which YOLO also misses in the original.
- **Fully hidden people** have no label, which is correct.

**visible_fraction:**
- It counts only occlusion by the stand and chair pastes. Person-on-person occlusion is already reflected in the instance map, which holds visible pixels only.
- For filtering, use visible_px; YOLO v3's build_real19.py does.

## Still open (minor)
- **Timing:** S03 walkers lead by +151 ms. S02 trails by −61 ms after 50.5 s (n = 40).
- **S08 P11:** bare, outstretched hands.
- **Asset limits:** appearance is limited by the 7 character assets.
