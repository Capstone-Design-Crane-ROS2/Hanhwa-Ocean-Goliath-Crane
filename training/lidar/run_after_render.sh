#!/bin/bash
# paths: this repository's folders unless set in the environment (see README)
HERE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$HERE_DIR/../.." && pwd)}"
CAPSTONE_YOLO="${CAPSTONE_YOLO:-$REPO_DIR/training/yolo}"
CAPSTONE_LIDAR="${CAPSTONE_LIDAR:-$REPO_DIR/training/lidar}"
# Run once the video render has released the GPU: remaining Isaac LiDAR, preprocessing, both trainings, evaluation.
# PYTHONPATH=pylibs only for the training venv: Isaac must not see that scipy (it breaks omni.isaac.core).
cd "$CAPSTONE_LIDAR"
mkdir -p logs  # logs/ is git-ignored, so a fresh clone does not have it
export OMNI_KIT_ACCEPT_EULA=YES PYTHONUTF8=1
unset PYTHONPATH
ISAAC=~/anaconda3/envs/env_isaacsim42/python.exe
PY="$CAPSTONE_YOLO/venv/Scripts/python.exe"
log() { echo "$1 $(date +%T)" >> logs/pipeline.log; }
need() { n=$(ls "$1" 2>/dev/null | wc -l); if [ "$n" -lt "$2" ]; then log "FAIL $1 has $n of $2"; exit 1; fi; }
log START
rm -f STOP_GPU  # GPU is ours again
./run_gen_synth.sh >> logs/run_gen_synth.log 2>&1; log "SYNTH_GEN_EXIT $?"
need data/synth/train/meta 6000
n=$(ls data/synth_v/train/meta 2>/dev/null | wc -l)
if [ "$n" -lt 6000 ]; then rm -rf data/synth_v/train; $ISAAC gen_lidar.py --n 6000 --split train --dataset synth_v --seed 11 --vary > logs/gen_v_train.log 2>&1; log "GEN_V_EXIT $?"; fi
need data/synth_v/train/meta 6000
n=$(ls data/synth_v/vtest/meta 2>/dev/null | wc -l)
if [ "$n" -lt 300 ]; then rm -rf data/synth_v/vtest; $ISAAC gen_lidar.py --n 300 --split vtest --dataset synth_v --seed 99 --vary > logs/gen_v_test.log 2>&1; log "GEN_VT_EXIT $?"; fi
need data/synth_v/vtest/meta 300
PYTHONPATH=pylibs $PY prep_synth.py synth/train synth_v/train synth_v/vtest > logs/prep_synth_all.log 2>&1; log "PREP_EXIT $?"
need data/prep/synth/train 6000
need data/prep/synth_v/train 6000
PYTHONPATH=pylibs $PY train_cls.py > logs/train_cls.log 2>&1 &
A=$!
PYTHONPATH=pylibs $PY train_det.py > logs/train_det.log 2>&1; log "DET_EXIT $?"
wait $A; log "CLS_EXIT $?"
PYTHONPATH=pylibs $PY eval_all.py > logs/eval.log 2>&1; log "EVAL_EXIT $?"
log PIPELINE_DONE
