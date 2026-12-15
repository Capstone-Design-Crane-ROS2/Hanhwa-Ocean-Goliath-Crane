#!/bin/bash
# paths: this repository's folders unless set in the environment (see README)
HERE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$HERE_DIR/../.." && pwd)}"
CAPSTONE_YOLO="${CAPSTONE_YOLO:-$REPO_DIR/training/yolo}"
# Isaac GT -> YOLO training. Each chunk is its own process: a crash loses at most one chunk.
cd "$CAPSTONE_YOLO"
export OMNI_KIT_ACCEPT_EULA=YES PYTHONUTF8=1
PY=~/anaconda3/envs/env_isaacsim42/python.exe
gen() { # split seed start n
  for try in 1 2 3; do
    $PY gen_synth.py --split $1 --seed $2 --start $3 --n $4 >> gen_$1.log 2>&1 && break
    echo "gen retry $1 $2" >> pipeline.log; sleep 10
  done
}
gen tune 900 0 300
s=1; for start in 0 1500 3000 4500; do gen train $s $start 1500; s=$((s+1)); done
echo "SYNTH_ALL_DONE $(ls dataset/synth/train/images | wc -l) $(ls dataset/synth/tune/images | wc -l)" >> pipeline.log
./venv/Scripts/python.exe train.py > train.log 2>&1
echo "TRAIN_EXIT $?" >> pipeline.log
