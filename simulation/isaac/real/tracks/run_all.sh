#!/bin/bash
# paths: this repository's folders unless set in the environment (see README)
HERE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$HERE_DIR/../../../.." && pwd)}"
CAPSTONE_YOLO="${CAPSTONE_YOLO:-$REPO_DIR/training/yolo}"
# Full pipeline after detection (det.py), LiDAR cache (lidar_cache.py), tracklets (tracklets.py), embeddings (embed.py).
set -e
cd "$(dirname "$0")"
PY=$CAPSTONE_YOLO/venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
$PY lc2.py            # LiDAR static removal + clustering (uses rig_pose.json if present)
$PY ident.py | tail -1
$PY assign.py
$PY fuse.py > cache/fuse.log
$PY output.py > cache/output.log; tail -9 cache/output.log
$PY people.py > cache/people.log
$PY -c "import verify; verify.main(); verify.overlays(2)"
$PY bevplot.py
