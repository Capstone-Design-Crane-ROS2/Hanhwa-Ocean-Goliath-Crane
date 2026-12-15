#!/bin/bash
# paths: this repository's folders unless set in the environment (see README)
HERE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$HERE_DIR/../../../../.." && pwd)}"
CAPSTONE_YOLO="${CAPSTONE_YOLO:-$REPO_DIR/training/yolo}"
# full rerun on the current bags (needs the GPU free)
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
PY=$CAPSTONE_YOLO/venv/Scripts/python.exe
for S in S01 S02 S03 S04 S05 S06 S07 S08 S09; do $PY vc.py $S det bg sheet 2>&1 | grep -vE "^S0. [0-9]+$|deprecated"; done
$PY vc.py S01 video; $PY vc.py S04 video
$PY analyze.py > /dev/null && $PY tables.py && $PY compare.py > /dev/null && echo RUNALL DONE
