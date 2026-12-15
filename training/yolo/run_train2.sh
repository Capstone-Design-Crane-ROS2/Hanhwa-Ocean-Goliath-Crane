#!/bin/bash
# paths: this repository's folders unless set in the environment (see README)
HERE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$HERE_DIR/../.." && pwd)}"
CAPSTONE_YOLO="${CAPSTONE_YOLO:-$REPO_DIR/training/yolo}"
cd "$CAPSTONE_YOLO"
MODE=real_only ./venv/Scripts/python.exe train.py > train_real_only.log 2>&1; echo "REAL_ONLY_EXIT $?" >> pipeline.log
MODE=real_synth ./venv/Scripts/python.exe train.py > train_real_synth.log 2>&1; echo "REAL_SYNTH_EXIT $?" >> pipeline.log
MODE=real_only ./venv/Scripts/python.exe eval_holdout.py > eval_real_only.log 2>&1; echo "EVAL_ONLY_EXIT $?" >> pipeline.log
MODE=real_synth ./venv/Scripts/python.exe eval_holdout.py > eval_real_synth.log 2>&1; echo "EVAL_SYNTH_EXIT $?" >> pipeline.log
