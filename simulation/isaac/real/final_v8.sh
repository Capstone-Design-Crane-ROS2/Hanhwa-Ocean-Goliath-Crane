#!/bin/bash
# paths: this repository's folders unless set in the environment (see README)
HERE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$HERE_DIR/../../.." && pwd)}"
CAPSTONE_YOLO="${CAPSTONE_YOLO:-$REPO_DIR/training/yolo}"
CAPSTONE_LIDAR="${CAPSTONE_LIDAR:-$REPO_DIR/training/lidar}"
CAPSTONE_ISAAC="${CAPSTONE_ISAAC:-$REPO_DIR/simulation/isaac}"
# v8: S03 P02 squat/colour/collar, S06 P12 behind the pole + soft stand edge, S08 P09 per-frame box fit + white trim,
# S08 late P02 -> P11, L people keep real returns when Isaac covers them only partly, per-person instance maps ->
# labels_isaac.json (YOLO training labels). All 9 scenarios: render, then the bags.
cd "$CAPSTONE_ISAAC"
unset PYTHONPATH
PY=$CAPSTONE_YOLO/venv/Scripts/python.exe
bash real/render_all_real.sh S08 S06 S03 S09 S01 S02 S04 S05 S07
for sc in S01 S02 S03 S04 S05 S06 S07 S08 S09; do
  echo "== $sc bag $(date +%T)"
  PYTHONIOENCODING=utf-8 PYTHONPATH=$CAPSTONE_LIDAR/pylibs $PY real/make_bag.py $sc 2>&1 | tail -1 | cut -c1-900
done
echo "== BAGS DONE $(date +%T)"
