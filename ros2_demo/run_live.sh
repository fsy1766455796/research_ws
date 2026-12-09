#!/usr/bin/env bash
# Live demo in ROS 2 (WSL): play one lab sequence as a camera, compute depth + monocular odometry + map live,
# watch it in RViz.  Ctrl+C stops everything.
# Usage: bash run_live.sh [SEQUENCE] [--stored-depth]
#   SEQUENCE       lab2-1 ... lab2-6 (default lab2-1)
#   --stored-depth use the floor-curve DA3 depth computed beforehand instead of running DA3 live (faster)
set -eo pipefail
SEQ=${1:-lab2-1}
MODE=${2:-}
source /opt/ros/jazzy/setup.bash
export PYTHONPATH=/mnt/c/Users/17664/research_ws/src/orbbec_bev_odometry:$PYTHONPATH
HERE=/mnt/c/Users/17664/research_ws/ros2_demo
ROOT=/mnt/d/dataset/lab2_femto_20261116
SEQDIR=$ROOT/lab2/$SEQ
OUT=/root/results/live_${SEQ}_$(date +%Y%m%d_%H%M%S)
PIDS=()
cleanup() { kill "${PIDS[@]}" 2>/dev/null || true; wait 2>/dev/null || true; }
trap cleanup EXIT INT TERM

rviz2 -d $HERE/mono_live.rviz > /tmp/rviz.log 2>&1 &
PIDS+=($!)
if [ "$MODE" = "--stored-depth" ]; then
  DEPTH_ARG="--depth-dir /mnt/d/dataset/lab2_da3rc_depth_20261116/$SEQ/color"
else
  DEPTH_ARG=""
  /root/envs/da3/bin/python $HERE/da3_depth_node.py --seq-dir $SEQDIR --height 0.345 &
  PIDS+=($!)
fi
/root/envs/main/bin/python $HERE/mono_slam_live.py --dataset-root $ROOT --sequence $SEQ --output-dir $OUT &
PIDS+=($!)
/root/envs/main/bin/python $HERE/camera_player.py --seq-dir $SEQDIR $DEPTH_ARG &
PIDS+=($!)
echo "running $SEQ ${MODE:-(live DA3)}; results -> $OUT ; Ctrl+C to stop"
wait
