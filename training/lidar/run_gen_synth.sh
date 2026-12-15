#!/bin/bash
# paths: this repository's folders unless set in the environment (see README)
HERE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$HERE_DIR/../.." && pwd)}"
CAPSTONE_LIDAR="${CAPSTONE_LIDAR:-$REPO_DIR/training/lidar}"
# Same chunks and seeds as the YOLO synth run (seed s -> start 1500*(s-1)), LiDAR on. Stops before a chunk that would
# run past DEADLINE (HH:MM local) so the video render keeps the GPU; rerun to continue, finished chunks are skipped.
cd "$CAPSTONE_LIDAR"
mkdir -p logs  # logs/ is git-ignored, so a fresh clone does not have it
export OMNI_KIT_ACCEPT_EULA=YES PYTHONUTF8=1
PY=~/anaconda3/envs/env_isaacsim42/python.exe
DEADLINE=${DEADLINE:-}
for s in 1 2 3 4; do
  start=$(( (s-1)*1500 ))
  n=$(ls data/synth/train/meta/s${s}_*.json 2>/dev/null | wc -l)
  if [ "$n" -ge 1500 ]; then echo "chunk $s done already"; continue; fi
  if [ -n "$DEADLINE" ]; then
    now=$(date +%s); end=$(date -d "$(date +%F) $DEADLINE" +%s)
    if [ $((now + 15*60)) -gt "$end" ]; then echo "STOP_BEFORE_CHUNK $s (deadline $DEADLINE)"; exit 0; fi
  fi
  echo "chunk $s start $(date +%T)"
  $PY gen_lidar.py --split train --dataset synth --seed $s --start $start --n 1500 > logs/gen_synth_s$s.log 2>&1
  echo "chunk $s exit $? $(date +%T) files $(ls data/synth/train/meta/s${s}_*.json | wc -l)"
done
echo SYNTH_LIDAR_DONE
