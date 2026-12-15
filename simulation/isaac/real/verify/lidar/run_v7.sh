#!/bin/bash
# paths: this repository's folders unless set in the environment (see README)
HERE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$HERE_DIR/../../../../.." && pwd)}"
CAPSTONE_YOLO="${CAPSTONE_YOLO:-$REPO_DIR/training/yolo}"
CAPSTONE_LIDAR="${CAPSTONE_LIDAR:-$REPO_DIR/training/lidar}"
CAPSTONE_ISAAC="${CAPSTONE_ISAAC:-$REPO_DIR/simulation/isaac}"
# v7 rerun: compare (tol 0.45 and 0.6) + team chain on all 9 scenarios, 3 in parallel; then aggregate
cd "$CAPSTONE_ISAAC"/real/verify/lidar
export PYTHONPATH=$CAPSTONE_LIDAR/pylibs
PY=$CAPSTONE_YOLO/venv/Scripts/python.exe
L=logs_v7; mkdir -p $L/gl
one() {
  S=$1
  $PY compare.py $S > $L/$S.log 2>&1
  $PY compare.py $S --tol 0.6 --tag _t06 > $L/${S}_t06.log 2>&1
  $PY team_variant.py $S > $L/${S}_team.log 2>&1
  $PY gfill_local.py $S > $L/gl/$S.log 2>&1
  echo "$(date +%T) done $S $(tail -1 $L/$S.log | cut -c1-100)"
}
for g in "S01 S02 S03" "S04 S05 S06" "S07 S08 S09"; do
  for S in $g; do one $S & done
  wait
done
$PY analyze.py > $L/analyze.log 2>&1
$PY analyze.py _t06 > $L/analyze_t06.log 2>&1
$PY tables.py > /dev/null
$PY before_after.py v6 v6 v7 _v6v7 > /dev/null
$PY before_after.py v2 v2 v7 _v2v7 > /dev/null
$PY diag_v3.py v2=v2 v6=v6 v7=. --out diag_v7.json > $L/diag.log 2>&1
$PY lag_check.py > $L/lag_check.log 2>&1
$PY - <<'PY'
import json, glob
R = {}
for f in sorted(glob.glob('logs_v7/gl/S0?.log')):
    for line in open(f):
        if line.startswith('S0') and '{' in line:
            sc, js = line.split(' ', 1); R[sc] = json.loads(js)
json.dump(R, open('gfill_local.json', 'w'), indent=1)
PY
$PY extra_split.py v2=v2 v6=v6 v7=. --out extra_v7.json > $L/extra.log 2>&1
for S in S01 S04 S05 S08 S09; do $PY probe_phantom.py $S > $L/phantom_$S.log 2>&1 & done; wait
echo "$(date +%T) ALL DONE"
