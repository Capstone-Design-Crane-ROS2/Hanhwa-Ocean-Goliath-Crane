#!/bin/bash
# paths: this repository's folders unless set in the environment (see README)
HERE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$HERE_DIR/../.." && pwd)}"
CAPSTONE_YOLO="${CAPSTONE_YOLO:-$REPO_DIR/training/yolo}"
# After YOLO v2 training: OpenVINO export at 960 (CPU), same as the NUC uses.
cd "$CAPSTONE_YOLO"
until grep -q YOLO_TRAIN_EXIT v2_pipeline.log; do sleep 60; done
W=runs/yolo26s_v2/weights/best.pt
[ -f $W ] || { echo "EXPORT_FAIL no best.pt $(date +%T)" >> v2_pipeline.log; exit 1; }
CUDA_VISIBLE_DEVICES= ./venv/Scripts/python.exe -c "from ultralytics import YOLO; YOLO('$W').export(format='openvino', imgsz=960, half=False, device='cpu')" > export_v2.log 2>&1
echo "OPENVINO_EXPORT_EXIT $? $(date +%T)" >> v2_pipeline.log
