#!/bin/bash
# paths: this repository's folders unless set in the environment (see README)
HERE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$HERE_DIR/../.." && pwd)}"
CAPSTONE_YOLO="${CAPSTONE_YOLO:-$REPO_DIR/training/yolo}"
CAPSTONE_LIDAR="${CAPSTONE_LIDAR:-$REPO_DIR/training/lidar}"
mkdir -p "$CAPSTONE_LIDAR/logs"  # git-ignored there, so a fresh clone does not have it
# LiDAR v2 trainings (fused-object frames excluded), then V2_TRAIN_END releases run_v2_yolo.sh.
cd "$CAPSTONE_LIDAR"
log() { echo "$1 $(date +%T)" >> $CAPSTONE_YOLO/v2_pipeline.log; }
rm -rf data/cls_cache_v2 runs/cls_v2 runs/det_v2
log LIDAR2_START
V2=1 OUT_DIR=runs/cls_v2 CACHE_DIR=data/cls_cache_v2 PYTHONPATH=pylibs $CAPSTONE_YOLO/venv/Scripts/python.exe train_cls.py > logs/train_cls_v2.log 2>&1 &
A=$!
V2=1 OUT_DIR=runs/det_v2 PYTHONPATH=pylibs $CAPSTONE_YOLO/venv/Scripts/python.exe train_det.py > logs/train_det_v2.log 2>&1; log "LIDAR_DET_EXIT $?"
wait $A; log "LIDAR_CLS_EXIT $?"
log V2_TRAIN_END
