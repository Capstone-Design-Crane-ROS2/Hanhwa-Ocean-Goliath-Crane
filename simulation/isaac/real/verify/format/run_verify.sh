#!/bin/bash
# paths: this repository's folders unless set in the environment (see README)
HERE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$HERE_DIR/../../../../.." && pwd)}"
CAPSTONE_YOLO="${CAPSTONE_YOLO:-$REPO_DIR/training/yolo}"
CAPSTONE_ISAAC="${CAPSTONE_ISAAC:-$REPO_DIR/simulation/isaac}"
# wait for each Isaac bag (its isaac_bag_report.json appears after the bag is closed), then verify it
cd "$(dirname "$0")"
PY=$CAPSTONE_YOLO/venv/Scripts/python.exe
RB=${RB_PY:?set RB_PY to a python that has the rosbags package}  # separate venv used only for rosbags_check.py
export PYTHONUTF8=1
for sc in ${@:-S01 S02 S03 S04 S05 S06 S07 S08 S09}; do
  until ls $CAPSTONE_ISAAC/out/real_bags/${sc}_*/*/isaac_bag_report.json >/dev/null 2>&1; do sleep 120; done
  sleep 15
  echo "== $sc $(date +%T)"
  [ -n "$SKIP_FORMAT" ] || $PY verify_bag.py $sc
  $PY align_check.py $sc | cut -c1-400
  $RB rosbags_check.py $sc | cut -c1-600
  $PY probe_timing.py $sc | cut -c1-400
  $PY probe_lidar_z.py $sc | cut -c1-400
  $PY probe_stale.py ${LEAD_MS:-20} $sc | cut -c1-400
  $PY check_labels.py $sc | cut -c1-400
done
echo "== VERIFY DONE $(date +%T)"
