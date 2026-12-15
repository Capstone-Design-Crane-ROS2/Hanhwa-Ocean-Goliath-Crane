#!/bin/bash
# paths: this repository's folders unless set in the environment (see README)
HERE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$HERE_DIR/../.." && pwd)}"
CAPSTONE_YOLO="${CAPSTONE_YOLO:-$REPO_DIR/training/yolo}"
# Varied Isaac data -> train -> evaluate on the originals. Isaac test numbers are reported apart.
cd "$CAPSTONE_YOLO"
export OMNI_KIT_ACCEPT_EULA=YES PYTHONUTF8=1
ISAAC_PY=~/anaconda3/envs/env_isaacsim42/python.exe
rm -rf dataset/_vtry
$ISAAC_PY gen_synth.py --n 6000 --split train --dataset synth_v --seed 11 --vary > gen_v_train.log 2>&1; echo "GEN_V_TRAIN_EXIT $?" >> pipeline.log
$ISAAC_PY gen_synth.py --n 300 --split vtest --dataset synth_v --seed 99 --vary > gen_v_test.log 2>&1; echo "GEN_V_TEST_EXIT $?" >> pipeline.log
MODE=real_synth_v ./venv/Scripts/python.exe train.py > train_real_synth_v.log 2>&1; echo "TRAIN_V_EXIT $?" >> pipeline.log
MODE=real_synth_v ./venv/Scripts/python.exe eval_holdout.py > eval_real_synth_v.log 2>&1; echo "EVAL_V_EXIT $?" >> pipeline.log
MODE=real_synth ./venv/Scripts/python.exe eval_scenarios.py > scen_real_synth.log 2>&1; echo "SCEN_EXIT $?" >> pipeline.log
MODE=real_synth_v ./venv/Scripts/python.exe eval_scenarios.py > scen_real_synth_v.log 2>&1; echo "SCEN_V_EXIT $?" >> pipeline.log
./venv/Scripts/python.exe eval_vtest.py > eval_vtest.log 2>&1; echo "VTEST_EXIT $?" >> pipeline.log
