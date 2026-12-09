#!/usr/bin/env bash
# Rebuild the offline SLAM maps of the latest WSL run with the legacy and the new (2026-12-01) map rules.
set -e
set +u; source /opt/ros/jazzy/setup.bash; set -u
export PYTHONPATH=/mnt/c/Users/17664/research_ws/src/orbbec_bev_odometry:$PYTHONPATH
RUN=$( [ -d /root/results/LATEST ] && readlink -f /root/results/LATEST || cat /root/results/LATEST )
OUT=$RUN/map_rules_$(date +%Y%m%d_%H%M%S)
mkdir -p $OUT
ls $RUN
for G in A B; do
  T=$(ls $RUN/slam_$G/*trajectories*.csv 2>/dev/null | head -1)
  echo "group $G: $T"
  /root/envs/main/bin/python -m orbbec_bev_odometry.export_nav2_map --trajectories $T --output-dir $OUT/${G}_legacy --legacy-rules | grep -E "occupied_cells|free_cells"
  /root/envs/main/bin/python -m orbbec_bev_odometry.export_nav2_map --trajectories $T --output-dir $OUT/${G}_new | grep -E "occupied_cells|free_cells"
done
echo OUT=$OUT
