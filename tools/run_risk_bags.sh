#!/usr/bin/env bash
# Replay bags through launch/crane_safety.launch.py (LiDAR chain + risk node)
# and evaluate each with tools/risk_topic_monitor.py + tools/eval_risk_gt.py.
#
# Usage:
#   tools/run_risk_bags.sh <params.yaml> <out_dir> <bag_dir>... [-- launch args]
#   e.g. tools/run_risk_bags.sh config/system/dataset_20261122.yaml \
#            /tmp/risk_runs <dataset>/S04_*/*/
# Each bag_dir contains bag/ and gt.json. ROS must be sourced; ROS_DOMAIN_ID
# defaults to 11. Extra launch arguments go after "--".
set -euo pipefail
if [ $# -lt 3 ]; then
    sed -n '2,10p' "$0"; exit 2
fi
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PARAMS="$(realpath "$1")"; OUT="$2"; shift 2
BAGS=(); EXTRA=()
while [ $# -gt 0 ]; do
    if [ "$1" = "--" ]; then shift; EXTRA=("$@"); break; fi
    BAGS+=("$1"); shift
done
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-11}"
mkdir -p "$OUT"
for BAG in "${BAGS[@]}"; do
    NAME="$(basename "$(realpath "$BAG")")"
    echo "=== $NAME"
    cat "$BAG/bag/bag_0.db3" > /dev/null   # warm read: cold reads drop frames
    ros2 launch "$REPO/launch/crane_safety.launch.py" \
        params_file:="$PARAMS" bag_path:="$BAG/bag" exit_on_bag_end:=true \
        monitor_out:="$OUT/$NAME.monitor.json" "${EXTRA[@]}" \
        > "$OUT/$NAME.launch.log" 2>&1 || true
    python3 "$REPO/tools/eval_risk_gt.py" "$OUT/$NAME.monitor.json" "$BAG" \
        --json "$OUT/$NAME.eval.json" > /dev/null \
        || echo "eval failed for $NAME"
done
