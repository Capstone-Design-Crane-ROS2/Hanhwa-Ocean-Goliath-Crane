#!/bin/bash
# paths: this repository's folders unless set in the environment (see README)
HERE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$HERE_DIR/../../../.." && pwd)}"
CAPSTONE_YOLO="${CAPSTONE_YOLO:-$REPO_DIR/training/yolo}"
CAPSTONE_LIDAR="${CAPSTONE_LIDAR:-$REPO_DIR/training/lidar}"
CAPSTONE_ISAAC="${CAPSTONE_ISAAC:-$REPO_DIR/simulation/isaac}"
# v8.1 re-verification of the three rebuilt bags (S03 S07 S08); the other six are byte-identical to v8.
# v8 results are archived first (camera/v8, lidar/v8). Needs the GPU free.
cd "$CAPSTONE_ISAAC"/real/verify
export PYTHONDONTWRITEBYTECODE=1
PY=$CAPSTONE_YOLO/venv/Scripts/python.exe
SC="${SC:-S03 S07 S08}"

# --- archive v8
if [ ! -d camera/v8 ]; then mkdir -p camera/v8 lidar/v8
cp -r camera/dets camera/out camera/report.json camera/report.md camera/tables.md camera/compare.json camera/v8/
cp -r lidar/res lidar/metrics.json lidar/metrics_t06.json lidar/report.json lidar/report.md lidar/tables.md lidar/v8/ 2>/dev/null; fi

# --- camera
cd camera
for S in $SC; do $PY vc.py $S det bg sheet 2>&1 | grep -vE "^S0. [0-9]+$|deprecated"; done
$PY analyze.py > /dev/null && $PY tables.py > /dev/null && $PY compare.py > /dev/null && echo "camera aggregate done"
for S in $SC; do $PY idcrops.py $S 4; done
$PY lag.py > out/lag.txt 2>&1; $PY lcheck.py > out/lcheck.txt 2>&1; $PY edgecheck.py > out/edgecheck.txt 2>&1
cd ..

# --- lidar
cd lidar
export PYTHONPATH=$CAPSTONE_LIDAR/pylibs
L=logs_v8_1; mkdir -p $L/gl
for S in $SC; do
  ( $PY compare.py $S > $L/$S.log 2>&1
    $PY compare.py $S --tol 0.6 --tag _t06 > $L/${S}_t06.log 2>&1
    $PY team_variant.py $S > $L/${S}_team.log 2>&1
    echo "$(date +%T) lidar done $S $(tail -1 $L/$S.log | cut -c1-100)" ) &
done
wait
$PY analyze.py > $L/analyze.log 2>&1
$PY analyze.py _t06 > $L/analyze_t06.log 2>&1
$PY tables.py > /dev/null
$PY before_after.py v8 v8 v8.1 _v8v81 > /dev/null
$PY before_after.py v2 v2 v8.1 _v2v81 > /dev/null
echo "$(date +%T) VERIFY DONE"
