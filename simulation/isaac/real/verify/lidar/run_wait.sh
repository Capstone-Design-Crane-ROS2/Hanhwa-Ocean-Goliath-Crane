#!/bin/bash
# paths: this repository's folders unless set in the environment (see README)
HERE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$HERE_DIR/../../../../.." && pwd)}"
CAPSTONE_YOLO="${CAPSTONE_YOLO:-$REPO_DIR/training/yolo}"
CAPSTONE_LIDAR="${CAPSTONE_LIDAR:-$REPO_DIR/training/lidar}"
CAPSTONE_ISAAC="${CAPSTONE_ISAAC:-$REPO_DIR/simulation/isaac}"
# wait for each Isaac bag to be finished (next scenario's render started, or ALL DONE), then compare it
cd "$CAPSTONE_ISAAC"/real/verify/lidar
export PYTHONPATH=$CAPSTONE_LIDAR/pylibs
PY=$CAPSTONE_YOLO/venv/Scripts/python.exe
LOG=$CAPSTONE_ISAAC/out/real/run_all.log
for n in 1 2 3 4 5 6 7 8 9; do
  S=S0$n; N=S0$((n+1))
  until grep -q "== $N render" $LOG || grep -q "ALL DONE" $LOG; do sleep 120; done
  echo "$(date +%T) compare $S"
  $PY compare.py $S | tail -1 | cut -c1-120
  $PY compare.py $S --tol 0.6 --tag _t06 | tail -1 | cut -c1-60
done
echo "$(date +%T) ALL COMPARED"
