#!/usr/bin/env bash
# Open a finished SLAM map the ROS 2 way: Nav2 map_server loads map.yaml, RViz shows it with the SLAM path.
# Usage: bash show_map.sh [A|B] [RESULT_DIR]
#   RESULT_DIR defaults to the latest run_offline_wsl.sh result (/root/results/LATEST)
set -eo pipefail
G=${1:-A}
RES=${2:-$(cat /root/results/LATEST)}
source /opt/ros/jazzy/setup.bash
HERE=/mnt/c/Users/17664/research_ws/ros2_demo
PIDS=()
cleanup() { kill "${PIDS[@]}" 2>/dev/null || true; wait 2>/dev/null || true; }
trap cleanup EXIT INT TERM

ros2 run tf2_ros static_transform_publisher --frame-id map --child-frame-id odom > /dev/null 2>&1 &
PIDS+=($!)
MAP_DIR=$RES/nav2_$G
[ -f $RES/nav2_${G}_clean/map.yaml ] && MAP_DIR=$RES/nav2_${G}_clean   # map rebuilt with the 2026-12-01 rules
ros2 run nav2_map_server map_server --ros-args -p yaml_filename:=$MAP_DIR/map.yaml > /tmp/map_server.log 2>&1 &
PIDS+=($!)
ros2 run nav2_lifecycle_manager lifecycle_manager --ros-args -p node_names:="['map_server']" -p autostart:=true \
  > /tmp/lifecycle.log 2>&1 &
PIDS+=($!)
/root/envs/main/bin/python $HERE/publish_path.py --csv $RES/slam_$G/trajectories.csv --topic /slam/path --frame map &
PIDS+=($!)
rviz2 -d $HERE/mono_live.rviz > /tmp/rviz.log 2>&1 &
PIDS+=($!)
echo "map_server: $MAP_DIR/map.yaml ; Ctrl+C to stop"
wait
