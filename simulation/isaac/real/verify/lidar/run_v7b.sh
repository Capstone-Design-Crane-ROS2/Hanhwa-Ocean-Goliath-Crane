#!/bin/bash
# paths: this repository's folders unless set in the environment (see README)
HERE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$HERE_DIR/../../../../.." && pwd)}"
CAPSTONE_YOLO="${CAPSTONE_YOLO:-$REPO_DIR/training/yolo}"
CAPSTONE_LIDAR="${CAPSTONE_LIDAR:-$REPO_DIR/training/lidar}"
CAPSTONE_ISAAC="${CAPSTONE_ISAAC:-$REPO_DIR/simulation/isaac}"
# v7b: S03/S06/S08 rebuilt -> rerun those three (compare 0.45/0.6, team chain, gfill); other six reuse v7 res (copied in place)
cd "$CAPSTONE_ISAAC"/real/verify/lidar
export PYTHONPATH=$CAPSTONE_LIDAR/pylibs
PY=$CAPSTONE_YOLO/venv/Scripts/python.exe
L=logs_v7b; mkdir -p $L/gl
one() {
  S=$1
  $PY compare.py $S > $L/$S.log 2>&1
  $PY compare.py $S --tol 0.6 --tag _t06 > $L/${S}_t06.log 2>&1
  $PY team_variant.py $S > $L/${S}_team.log 2>&1
  $PY gfill_local.py $S > $L/gl/$S.log 2>&1
  echo "$(date +%T) done $S $(tail -1 $L/$S.log | cut -c1-80)"
}
for S in S03 S06 S08; do one $S & done; wait
$PY analyze.py > $L/analyze.log 2>&1
$PY analyze.py _t06 > $L/analyze_t06.log 2>&1
$PY tables.py > /dev/null
$PY before_after.py v7 v7 v7b _v7v7b > /dev/null
$PY before_after.py v2 v2 v7b _v2v7b > /dev/null
$PY diag_v3.py v2=v2 v7=v7 v7b=. --out diag_v7b.json > $L/diag.log 2>&1
$PY extra_split.py v2=v2 v7=v7 v7b=. --out extra_v7b.json > $L/extra.log 2>&1
$PY lag_check.py S03 S06 S08 > $L/lag_check.log 2>&1
$PY - <<'PY'
import json, glob
R = json.load(open('v7/gfill_local.json'))
for f in sorted(glob.glob('logs_v7b/gl/S0?.log')):
    for line in open(f):
        if line.startswith('S0') and '{' in line:
            sc, js = line.split(' ', 1); R[sc] = json.loads(js)
json.dump(R, open('gfill_local.json', 'w'), indent=1)
PY
for S in S06 S08; do $PY probe_phantom.py $S > $L/phantom_$S.log 2>&1 & done; wait
$PY bev.py S03 75.0 82.0 > $L/bev_S03.log 2>&1 &
$PY bev.py S06 226.1 231.9 > $L/bev_S06.log 2>&1 &
$PY bev.py S08 250.3 255.1 282.0 315.0 > $L/bev_S08.log 2>&1 &
wait
echo "$(date +%T) ALL DONE"
