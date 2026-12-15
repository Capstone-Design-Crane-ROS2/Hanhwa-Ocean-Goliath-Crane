# LiDAR fidelity of the Isaac-rebuilt real bags (2026-11-19) vs the originals — v8 (final), 2026-11-28

This summary was written from the verification subagent's report; the subagent cannot write .md files itself.

- **Numbers:** report.json, before_after_v7bv8.md/.json, before_after_v2v8.md/.json, diag_v8.json, extra_v8.json, tables.md, plots/.
- **Earlier rounds:** v1/ .. v7/, v7b/.

**Method** (unchanged since v2): all 3,830 scans, Hungarian matching with a 1 m gate, and the team chain run on every 2nd scan.

## Verdict
**v8 is effectively identical to v7b.** Every change from v7b to v8 is within the run-to-run noise of a rebuild. v8 remains the best version, and is better than v2 on the main metrics.

**How the noise was measured:** S05 had no input change, and rebuilding it alone shifted the results by:
- ±3 phantoms;
- ±3 vanished clusters;
- ±0.3 points of precision.

## Overall
| Metric | v2 | v7b | v8 |
|---|---|---|---|
| Recall | 94.6 % | 95.9 % | **96.0 %** |
| Precision | 92.4 % | 94.4 % | **94.4 %** |
| Team chain recall / precision | 91.2 / 92.6 % | 94.1 / 93.9 % | 94.0 / 93.8 % |
| P recall / L recall | 94.6 % / – | 95.2 / 98.4 % | 95.2 / 98.4 % |
| Isolated phantoms (contradicted) | 261 (97) | 257 (97) | 263 (102) |
| Vanished clusters | 1,356 | 1,301 | **1,298** |
| Identical points | 98.28 % | 98.11 % | 98.10 % (lower by design) |

## Per scenario
| | S01 | S02 | S03 | S04 | S05 | S06 | S07 | S08 | S09 |
|---|---|---|---|---|---|---|---|---|---|
| Recall (v8) | 96.7 | 97.5 | 97.0 | 96.2 | 90.2 | 89.9 | 90.8 | 97.4 | 98.2 |
| Precision (v2) | 94.9 | 96.9 | 98.1 | 93.9 | 79.6 | 92.2 | 91.6 | 91.6 | 89.1 |
| Precision (v8) | 95.2 | 97.3 | 98.3 | 94.3 | 81.0 | 93.0 | 92.7 | 97.0 | 96.7 |

## Effect of the v8 changes
- **L keep-real rule** (S08 2,340 / S09 1,836 cases):
  - Vanished L clusters fell from 100 to 93.
  - The S08/S09 vanished-cluster gap remains (145/95 vs v2's 93/70). Most of it comes from far P people whose Isaac returns fall below the cluster size.
- **S08 P02 → P11:** spurious clusters on P11 fell from 30 to 26.
- **S08 P09 box-fit:** 38 replaced, 0 missed.
- **S06 P12 position fix:** S06 recall rose from 89.5 to 89.9 %, and track coverage p10 from 62.3 to 66.8 %.

## Still worse than v2
All the gaps below are small.
- **S08/S09:**
  - Vanished clusters 145/95 (v2: 93/70).
  - Isolated phantoms 52/23 (v2: 44/15), mostly the far P13 in S08.
- **Pooled isolated phantoms:** 263, against v2's 261. The extra ones come from rebuild noise in S05 and S08.
  - Most phantoms have real returns on the same rays, so they are density mismatches rather than empty space.
- **Team chain precision:**
  - S01: 94.9 % (v2: 96.0 %), from spurious clusters on P04/P01 near the rig.
  - Other scenarios: up to 0.6 points below v2.
- **S01 track coverage p10:** 81.5 % (v2: 88.1 %).

## Caveat
L people (LiDAR-only, outside the camera view) are replace-only, and they keep their real returns wherever Isaac misses them. Because of this, the L size match and part of the L recall come from the method itself rather than from the simulation.
