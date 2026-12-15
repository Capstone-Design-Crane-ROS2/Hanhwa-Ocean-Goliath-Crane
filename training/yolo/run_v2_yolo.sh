#!/bin/bash
# paths: this repository's folders unless set in the environment (see README)
HERE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$HERE_DIR/../.." && pwd)}"
CAPSTONE_YOLO="${CAPSTONE_YOLO:-$REPO_DIR/training/yolo}"
# YOLO v2 after the LiDAR v2 trainings free the GPU (labels fixed by fix_v2_labels.py + fix_v2_bg.py), then OpenVINO 960.
cd "$CAPSTONE_YOLO"
export PYTHONUTF8=1
log() { echo "$1 $(date +%T)" >> v2_pipeline.log; }
until grep -q V2_TRAIN_END v2_pipeline.log; do sleep 60; done
find dataset -maxdepth 4 -name "labels.cache" \( -path "*synth2*" -o -path "*real_v2*" -o -path "*real_b2*" \) -delete
log YOLO2_START
./venv/Scripts/python.exe train2.py > train_v2.log 2>&1; log "YOLO2_TRAIN_EXIT $?"
W=runs/yolo26s_v2/weights/best.pt
[ -f $W ] || { log "FAIL no best.pt"; exit 1; }
CUDA_VISIBLE_DEVICES= ./venv/Scripts/python.exe -c "from ultralytics import YOLO; YOLO('$W').export(format='openvino', imgsz=960, half=False, device='cpu')" > export_v2.log 2>&1
log "OPENVINO_EXPORT_EXIT $?"
log V2_YOLO_END
