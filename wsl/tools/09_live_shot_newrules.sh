#!/usr/bin/env bash
# Run the live demo on one sequence and screenshot the RViz window midway and near the end.
set -eo pipefail
SEQ=${1:-lab2-1}
bash /mnt/c/Users/17664/research_ws/ros2_demo/run_live.sh $SEQ > /tmp/live.log 2>&1 &
P=$!
shot() { WID=$(xwininfo -root -tree | grep -i "rviz" | grep -o "0x[0-9a-f]*" | head -1); xwd -id "$WID" -silent | xwdtopnm 2>/dev/null | pnmtopng > "$1"; echo "shot $1"; }
sleep 70; shot /mnt/c/Users/17664/research_ws/wsl/live_mid_newrules.png
until grep -q "finished:" /tmp/live.log; do sleep 2; done
sleep 3; shot /mnt/c/Users/17664/research_ws/wsl/live_end_newrules.png
grep -a -E "finished:|camera_player\]: [0-9]+ frames|PnP ok" /tmp/live.log | tail -3
kill $P 2>/dev/null; pkill -f rviz2; pkill -f camera_player.py; pkill -f da3_depth_node.py; pkill -f mono_slam_live.py; true
