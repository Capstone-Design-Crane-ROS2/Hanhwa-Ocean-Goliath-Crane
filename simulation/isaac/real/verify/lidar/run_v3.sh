#!/bin/bash
# paths: this repository's folders unless set in the environment (see README)
HERE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$HERE_DIR/../../../../.." && pwd)}"
CAPSTONE_YOLO="${CAPSTONE_YOLO:-$REPO_DIR/training/yolo}"
CAPSTONE_LIDAR="${CAPSTONE_LIDAR:-$REPO_DIR/training/lidar}"
CAPSTONE_ISAAC="${CAPSTONE_ISAAC:-$REPO_DIR/simulation/isaac}"
# v3 rerun: compare (tol 0.45 and 0.6) + team chain on all 9 scenarios, 3 scenarios in parallel
cd "$CAPSTONE_ISAAC"/real/verify/lidar
export PYTHONPATH=$CAPSTONE_LIDAR/pylibs
PY=$CAPSTONE_YOLO/venv/Scripts/python.exe
one() {
  S=$1
  $PY compare.py $S > logs_v3/$S.log 2>&1
  $PY compare.py $S --tol 0.6 --tag _t06 > logs_v3/${S}_t06.log 2>&1
  $PY team_variant.py $S > logs_v3/${S}_team.log 2>&1
  echo "$(date +%T) done $S $(tail -1 logs_v3/$S.log | cut -c1-100)"
}
mkdir -p logs_v3
for g in "S01 S02 S03" "S04 S05 S06" "S07 S08 S09"; do
  for S in $g; do one $S & done
  wait
done
echo "$(date +%T) ALL COMPARED"
