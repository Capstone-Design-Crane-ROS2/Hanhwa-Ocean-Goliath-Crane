#!/bin/bash
# paths: this repository's folders unless set in the environment (see README)
HERE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$HERE_DIR/../../.." && pwd)}"
CAPSTONE_YOLO="${CAPSTONE_YOLO:-$REPO_DIR/training/yolo}"
CAPSTONE_LIDAR="${CAPSTONE_LIDAR:-$REPO_DIR/training/lidar}"
# Render every scenario in Isaac and assemble its bag (frames are deleted once the bag is written).
cd "$(dirname "$0")/.."
ISAAC=~/anaconda3/envs/env_isaacsim42/python.exe
PY=$CAPSTONE_YOLO/venv/Scripts/python.exe
for sc in ${@:-S01 S02 S03 S04 S05 S06 S07 S08 S09}; do
  echo "== $sc render $(date +%T)"
  PYTHONUTF8=1 $ISAAC real/run_real.py --scenario $sc 2>&1 | grep -E "\[real\] (recording|done)|Traceback|Error:" | grep -v "omni.isaac.sensor"
  echo "== $sc bag $(date +%T)"
  PYTHONIOENCODING=utf-8 PYTHONPATH=$CAPSTONE_LIDAR/pylibs $PY real/make_bag.py $sc 2>&1 | tail -1
done
echo "== ALL DONE $(date +%T)"
