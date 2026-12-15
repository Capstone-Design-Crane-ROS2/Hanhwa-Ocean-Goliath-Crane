#!/bin/bash
# paths: this repository's folders unless set in the environment (see README)
HERE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$HERE_DIR/../.." && pwd)}"
CAPSTONE_YOLO="${CAPSTONE_YOLO:-$REPO_DIR/training/yolo}"
CAPSTONE_LIDAR="${CAPSTONE_LIDAR:-$REPO_DIR/training/lidar}"
mkdir -p "$CAPSTONE_LIDAR/logs"  # git-ignored there, so a fresh clone does not have it
# After run_v2_gen.sh: LiDAR prep of synth2*, YOLO v2 training, then both LiDAR v2 trainings. Early stopping on real tune only.
cd "$CAPSTONE_YOLO"
export PYTHONUTF8=1
log() { echo "$1 $(date +%T)" >> v2_pipeline.log; }
need() { n=$(ls "$1" 2>/dev/null | wc -l); if [ "$n" -lt "$2" ]; then log "FAIL $1 has $n of $2"; exit 1; fi; }
until grep -q V2_GEN_END v2_pipeline.log; do sleep 60; done
need dataset/synth2/train/images 6000; need dataset/synth2/train/labels 6000; need dataset/synth2/train/meta 6000
need dataset/synth2_v/train/images 6000; need dataset/synth2_v/train/meta 6000; need dataset/synth2_v/vtest/meta 300
log TRAIN_STAGE_START
# LiDAR prep on the CPU while YOLO trains on the GPU
( cd "$CAPSTONE_LIDAR" && SRC_DIR="$CAPSTONE_YOLO/dataset" PYTHONPATH=pylibs CUDA_VISIBLE_DEVICES= \
  $CAPSTONE_YOLO/venv/Scripts/python.exe prep_synth.py synth2/train synth2_v/train synth2_v/vtest > logs/prep_synth2.log 2>&1; \
  echo "LIDAR_PREP_EXIT $? $(date +%T)" >> $CAPSTONE_YOLO/v2_pipeline.log ) &
PREP=$!
./venv/Scripts/python.exe train2.py > train_v2.log 2>&1; log "YOLO_TRAIN_EXIT $?"
wait $PREP
cd "$CAPSTONE_LIDAR"
n=$(ls data/prep/synth2/train | wc -l); m=$(ls data/prep/synth2_v/train | wc -l); log "LIDAR_PREP_COUNTS $n $m"
V2=1 OUT_DIR=runs/cls_v2 CACHE_DIR=data/cls_cache_v2 PYTHONPATH=pylibs $CAPSTONE_YOLO/venv/Scripts/python.exe train_cls.py > logs/train_cls_v2.log 2>&1 &
A=$!
V2=1 OUT_DIR=runs/det_v2 PYTHONPATH=pylibs $CAPSTONE_YOLO/venv/Scripts/python.exe train_det.py > logs/train_det_v2.log 2>&1; log "LIDAR_DET_EXIT $?"
wait $A; log "LIDAR_CLS_EXIT $?"
log V2_TRAIN_END
