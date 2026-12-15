#!/bin/bash
# paths: this repository's folders unless set in the environment (see README)
HERE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$HERE_DIR/../../../../.." && pwd)}"
CAPSTONE_YOLO="${CAPSTONE_YOLO:-$REPO_DIR/training/yolo}"
# v8 continuation on CPU (GPU reserved for training): S04-S09 Isaac-image detection on CPU, original detections reused from v7b
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 VC_DEVICE=cpu VC_REUSE_ORIG=v7b/dets CUDA_VISIBLE_DEVICES=
PY=$CAPSTONE_YOLO/venv/Scripts/python.exe
for S in S04 S05 S06 S07 S08 S09; do $PY vc.py $S det bg sheet 2>&1 | grep -vE "^S0. [0-9]+$|deprecated"; done
$PY vc.py S01 video; $PY vc.py S04 video
$PY analyze.py > /dev/null && $PY tables.py && $PY compare.py > /dev/null && echo ANALYSIS DONE
for S in S01 S02 S03 S04 S05 S06 S07 S08 S09; do $PY idcrops.py $S 4; done
$PY lag.py > out/lag.txt 2>&1; $PY lcheck.py > out/lcheck.txt 2>&1; $PY edgecheck.py > out/edgecheck.txt 2>&1
$PY sbs.py; $PY labelcheck.py stats overlay
echo V8 DONE
