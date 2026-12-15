#!/usr/bin/env bash
# Replay the real recording (캡스톤디자인2_ROSbag_실측_20261119) through the
# whole system (LiDAR chain + risk node) with config/system/real_20261119.yaml
# and record:
#   <out>/<bag>.chain.json    tools/lidar_chain_monitor.py (frame delivery
#                             per stage, reference /point_cloud_A)
#   <out>/<bag>.objects.json  tools/object_topic_monitor.py (/lidar/objects)
#   <out>/<bag>.monitor.json  tools/risk_topic_monitor.py (/risk/*)
#   <out>/<bag>.launch.log    node logs
# No GT: tools/eval_risk_gt.py is not run. No /clock: the bag is played
# without --clock and no node uses use_sim_time.
#
#   tools/run_real_bags.sh <out_dir> <bag_dir>... [-- extra launch args]
#   e.g. tools/run_real_bags.sh /tmp/real ~/capstone_data/<실측>/S01_*/*/
# REAL_TOPICS overrides the played topics (default: scans and tf_static;
# no colour images, see below).
# ROS_DOMAIN_ID: current value, else 11.
set -euo pipefail
if [ $# -lt 2 ]; then
    sed -n '2,19p' "$0"; exit 2
fi
repo=$(cd "$(dirname "$0")/.." && pwd)
out=$1; shift
bags=(); extra=()
while [ $# -gt 0 ]; do
    if [ "$1" = "--" ]; then shift; extra=("$@"); break; fi
    bags+=("$1"); shift
done
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-11}"
# Colour images are NOT played by default: reading them makes the player
# fall ~1 s behind at start and then send the late scans at once (S04: 14
# scans within 300 ms with images, 3 without), which overflowed the depth-5
# subscriptions of the chain and lost 1-4 scans per bag. The LiDAR chain
# and risk node never read images (with camera_trigger false they only feed
# /lidar/merge_sync). For camera / fusion work set REAL_TOPICS to include
# /camera/camera/color/image_raw.
# -d 2: the player sleeps 2 s after creating its publishers (Humble
# rosbag2 player.cpp), so the nodes are matched before the first scan; once
# in ~17 demo-window runs the first 1.5 s of scans were lost without it
# (rare DDS discovery delay, 2026-12-06; see demo/start_check.py).
topics=${REAL_TOPICS:-"/livox/points /tf_static"}
remaps="/livox/points:=/point_cloud_A /camera/camera/color/image_raw:=/rgb"
# world -> camera_link from the README ground plane (derivation in the YAML).
static_tf="-0.035717 0.021043 2.846782 0.018209 0.24351 -0.023934 0.969432 world camera_link"
mkdir -p "$out"
set +u  # setup.bash reads unset variables
source /opt/ros/humble/setup.bash
set -u

for bag in "${bags[@]}"; do
    bag=${bag%/}
    name=$(basename "$bag")
    echo "== $name"
    cat "$bag"/bag/*.db3 > /dev/null   # warm read: cold reads drop frames
    python3 "$repo/tools/lidar_chain_monitor.py" \
        --out "$out/$name.chain.json" --reference /point_cloud_A &
    chain=$!
    python3 "$repo/tools/object_topic_monitor.py" \
        --out "$out/$name.objects.json" &
    objmon=$!
    sleep 2
    ros2 launch "$repo/launch/crane_safety.launch.py" \
        params_file:="$repo/config/system/real_20261119.yaml" \
        bag_path:="$bag/bag" exit_on_bag_end:=true \
        bag_topics:="$topics" bag_remaps:="$remaps" static_tf:="$static_tf" \
        bag_play_args:="--wait-for-all-acked 2000 -d 2" bag_delay_s:=8.0 \
        monitor_out:="$out/$name.monitor.json" "${extra[@]}" \
        > "$out/$name.launch.log" 2>&1 || echo "launch exit $?"
    sleep 1
    kill -INT "$chain" "$objmon" 2>/dev/null || true
    wait "$chain" "$objmon" || true
    grep -o "Counts=.*" "$out/$name.launch.log" | head -1 || true
done
