#!/bin/bash
# paths: this repository's folders unless set in the environment (see README)
HERE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$HERE_DIR/../../../../.." && pwd)}"
CAPSTONE_YOLO="${CAPSTONE_YOLO:-$REPO_DIR/training/yolo}"
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
PY=$CAPSTONE_YOLO/venv/Scripts/python.exe
bash runall.sh
for S in S01 S02 S03 S04 S05 S06 S07 S08 S09; do $PY idcrops.py $S 4; done
$PY lag.py > out/lag.txt 2>&1; $PY lcheck.py > out/lcheck.txt 2>&1; $PY edgecheck.py > out/edgecheck.txt 2>&1
$PY sbs.py
echo V8 DONE
