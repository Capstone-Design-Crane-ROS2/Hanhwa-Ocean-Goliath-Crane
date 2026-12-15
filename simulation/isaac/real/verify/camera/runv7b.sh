#!/bin/bash
# paths: this repository's folders unless set in the environment (see README)
HERE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$HERE_DIR/../../../../.." && pwd)}"
CAPSTONE_YOLO="${CAPSTONE_YOLO:-$REPO_DIR/training/yolo}"
# v7b: rerun S03/S06/S08 only (other scenarios reuse v7 dets/out), then analyze/tables/compare + extras
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
PY=$CAPSTONE_YOLO/venv/Scripts/python.exe
for S in S03 S06 S08; do $PY vc.py $S det bg sheet 2>&1 | grep -vE "^S0. [0-9]+$|deprecated"; done
$PY analyze.py > /dev/null && $PY tables.py && $PY compare.py > /dev/null && echo ANALYSIS DONE
for S in S03 S06 S08; do $PY idcrops.py $S 4; done
$PY lag.py > out/lag.txt 2>&1; $PY lcheck.py > out/lcheck.txt 2>&1; $PY edgecheck.py > out/edgecheck.txt 2>&1
echo V7B DONE
