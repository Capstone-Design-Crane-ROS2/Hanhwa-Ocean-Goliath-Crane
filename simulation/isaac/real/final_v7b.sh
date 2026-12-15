#!/bin/bash
# paths: this repository's folders unless set in the environment (see README)
HERE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$HERE_DIR/../../.." && pwd)}"
CAPSTONE_YOLO="${CAPSTONE_YOLO:-$REPO_DIR/training/yolo}"
CAPSTONE_LIDAR="${CAPSTONE_LIDAR:-$REPO_DIR/training/lidar}"
CAPSTONE_ISAAC="${CAPSTONE_ISAAC:-$REPO_DIR/simulation/isaac}"
# v7b: S06/S08 track fixes + S03 colour recalibration (render S03 S06 S08, calibrate S03 colours, re-render S03, bags)
cd "$CAPSTONE_ISAAC"
unset PYTHONPATH
PY=$CAPSTONE_YOLO/venv/Scripts/python.exe
bash real/render_all_real.sh S06 S08 S03
echo "== S03 colour calibration $(date +%T)"
PYTHONUTF8=1 PYTHONPATH=$CAPSTONE_LIDAR/pylibs $PY real/tools/calib_colors.py S03 2>&1 | tail -3
bash real/render_all_real.sh S03
for sc in S03 S06 S08; do
  echo "== $sc bag $(date +%T)"
  PYTHONIOENCODING=utf-8 PYTHONPATH=$CAPSTONE_LIDAR/pylibs $PY real/make_bag.py $sc 2>&1 | tail -1 | cut -c1-900
done
echo "== BAGS DONE $(date +%T)"
