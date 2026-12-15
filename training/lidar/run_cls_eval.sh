#!/bin/bash
# paths: this repository's folders unless set in the environment (see README)
HERE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$HERE_DIR/../.." && pwd)}"
CAPSTONE_YOLO="${CAPSTONE_YOLO:-$REPO_DIR/training/yolo}"
CAPSTONE_LIDAR="${CAPSTONE_LIDAR:-$REPO_DIR/training/lidar}"
# Classifier again after the dropout fix (first run crashed at epoch 18), then the evaluation.
cd "$CAPSTONE_LIDAR"
mkdir -p logs  # logs/ is git-ignored, so a fresh clone does not have it
export PYTHONUTF8=1 PYTHONPATH=pylibs
PY="$CAPSTONE_YOLO/venv/Scripts/python.exe"
log() { echo "$1 $(date +%T)" >> logs/pipeline.log; }
log CLS_RERUN_START
$PY train_cls.py > logs/train_cls.log 2>&1; log "CLS_EXIT $?"
$PY eval_all.py > logs/eval.log 2>&1; log "EVAL_EXIT $?"
log CLS_EVAL_DONE
