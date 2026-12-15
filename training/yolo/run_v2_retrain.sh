#!/bin/bash
# paths: this repository's folders unless set in the environment (see README)
HERE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$HERE_DIR/../.." && pwd)}"
CAPSTONE_YOLO="${CAPSTONE_YOLO:-$REPO_DIR/training/yolo}"
CAPSTONE_LIDAR="${CAPSTONE_LIDAR:-$REPO_DIR/training/lidar}"
mkdir -p "$CAPSTONE_LIDAR/logs"  # git-ignored there, so a fresh clone does not have it
# v2 retrain with the larger real tune set (S4 + S1b + S2 tune + b2 S03): LiDAR, YOLO, OpenVINO 960, evaluations.
export PYTHONUTF8=1
log() { echo "$1 $(date +%T)" >> $CAPSTONE_YOLO/v2_pipeline.log; }
PY=$CAPSTONE_YOLO/venv/Scripts/python.exe
log RETRAIN_START
cd "$CAPSTONE_LIDAR"
rm -rf data/cls_cache_v2 runs/cls_v2 runs/det_v2
V2=1 OUT_DIR=runs/cls_v2 CACHE_DIR=data/cls_cache_v2 PYTHONPATH=pylibs $PY train_cls.py > logs/train_cls_v2.log 2>&1 &
A=$!
V2=1 OUT_DIR=runs/det_v2 PYTHONPATH=pylibs $PY train_det.py > logs/train_det_v2.log 2>&1; log "LIDAR_DET_EXIT $?"
wait $A; log "LIDAR_CLS_EXIT $?"
cd "$CAPSTONE_YOLO"
find dataset -maxdepth 4 -name "labels.cache" \( -path "*synth2*" -o -path "*real_v2*" -o -path "*real_b2*" \) -delete
$PY train2.py > train_v2.log 2>&1; log "YOLO2_TRAIN_EXIT $?"
W=runs/yolo26s_v2/weights/best.pt
[ -f $W ] || { log "FAIL no best.pt"; exit 1; }
CUDA_VISIBLE_DEVICES= $PY -c "from ultralytics import YOLO; YOLO('$W').export(format='openvino', imgsz=960, half=False, device='cpu')" > export_v2.log 2>&1; log "OPENVINO_EXPORT_EXIT $?"
$PY eval2.py > eval_v2.log 2>&1; log "YOLO_EVAL_EXIT $?"
cd "$CAPSTONE_LIDAR"
PYTHONPATH=pylibs $PY tools/make_v2_local.py > logs/make_v2_local.log 2>&1; log "LIDAR_LOCAL_EXIT $?"
PYTHONPATH=pylibs $PY eval_v2.py > logs/eval_v2.log 2>&1; log "LIDAR_EVAL_EXIT $?"
log RETRAIN_END
