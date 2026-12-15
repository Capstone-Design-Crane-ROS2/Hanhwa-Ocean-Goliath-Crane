#!/usr/bin/env bash
# Open the demo window (demo/crane_demo.py) with ROS 2 Humble, ROS_DOMAIN_ID
# 11 (or the current value). One line from any terminal:
#   ~/Hanhwa-Ocean-Goliath-Crane-fusion/demo/crane_demo.sh
set -e
set +u   # setup.bash reads unset variables
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-11}"
export PYTHONDONTWRITEBYTECODE=1
exec /usr/bin/python3 "$(cd "$(dirname "$0")" && pwd)/crane_demo.py" "$@"
