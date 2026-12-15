#!/bin/bash
# Render every scenario in Isaac (frames + person_hits) without assembling bags (make_bag.py separately).
# Isaac 4.2's RTX-lidar node aborts the process now and then: rerun with --resume (200-event chunks) until done.
cd "$(dirname "$0")/.."
ISAAC=~/anaconda3/envs/env_isaacsim42/python.exe
for sc in ${@:-S01 S02 S03 S04 S05 S06 S07 S08 S09}; do
  echo "== $sc render $(date +%T)"
  bag=$(python -c "import json;print(json.load(open('real/tracks_refined/$sc.json',encoding='utf-8'))['bag'])")
  mark=out/real/.start_$sc; touch $mark
  opt=""
  for attempt in 1 2 3 4 5 6 7 8; do
    PYTHONUTF8=1 $ISAAC real/run_real.py --scenario $sc $opt 2>&1 | grep -E "\[real\] (recording|done|sites|resuming)|Traceback|Error:|Fatal Python" | grep -v "omni.isaac.sensor"
    if [ out/real/$bag/isaac_run.json -nt $mark ]; then break; fi
    echo "   $sc attempt $attempt died, resuming $(date +%T)"
    opt="--resume"
  done
  rm -f $mark
done
echo "== RENDER DONE $(date +%T)"
