#!/usr/bin/env bash
bash /mnt/c/Users/17664/research_ws/ros2_demo/show_map.sh A > /tmp/show_map.log 2>&1 &
P=$!
sleep 20
cat /tmp/show_map.log | head -3
grep -a -i -E "loading|read map|yaml|error" /tmp/map_server.log | head -5
kill $P 2>/dev/null; sleep 2
pkill -f rviz2; pkill -f map_server; pkill -f lifecycle_manager; pkill -f static_transform_publisher; pkill -f publish_path.py
sleep 2; pgrep -fa "rviz2|map_server|lifecycle|publish_path|camera_player|mono_slam_live|da3_depth" | grep -v pgrep || echo "all stopped"
