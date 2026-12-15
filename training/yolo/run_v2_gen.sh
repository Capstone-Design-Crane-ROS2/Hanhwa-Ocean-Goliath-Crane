#!/bin/bash
# paths: this repository's folders unless set in the environment (see README)
HERE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$HERE_DIR/../.." && pwd)}"
CAPSTONE_YOLO="${CAPSTONE_YOLO:-$REPO_DIR/training/yolo}"
# v2 synthetic data: same seeds/layouts as v1, distractors labelled, LiDAR + meta for every image.
cd "$CAPSTONE_YOLO"
export OMNI_KIT_ACCEPT_EULA=YES PYTHONUTF8=1
unset PYTHONPATH
PY=~/anaconda3/envs/env_isaacsim42/python.exe
log() { echo "$1 $(date +%T)" >> v2_pipeline.log; }
gen() { # dataset split seed start n [--vary]
  for try in 1 2 3; do
    $PY gen_synth2.py --dataset $1 --split $2 --seed $3 --start $4 --n $5 $6 >> gen2_$1_$2.log 2>&1 && return 0
    log "gen retry $1 $2 $3 $4"; sleep 10
  done
  log "GEN_FAIL $1 $2 $3 $4"; return 1
}
log V2_GEN_START
s=1; for start in 0 1500 3000 4500; do gen synth2 train $s $start 1500; s=$((s+1)); done
log "SYNTH2_DONE $(ls dataset/synth2/train/images | wc -l)"
gen synth2_v train 11 0 6000 --vary
log "SYNTH2_V_DONE $(ls dataset/synth2_v/train/images | wc -l)"
gen synth2_v vtest 99 0 300 --vary
log "VTEST2_DONE $(ls dataset/synth2_v/vtest/images | wc -l)"
log V2_GEN_END
