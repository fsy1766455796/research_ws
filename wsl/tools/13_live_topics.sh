#!/usr/bin/env bash
# Run run_live.sh lab2-1 to the end, list the ROS 2 topics while it runs, then stop everything.
stop_all() { pkill -f run_live.sh; pkill -f camera_player; pkill -f mono_slam_live; pkill -f da3_depth_node; pkill -f mono_live.rviz; sleep 2; }
stop_all
timeout 260 bash /mnt/c/Users/17664/research_ws/ros2_demo/run_live.sh lab2-1 > /tmp/live_check.log 2>&1 &
sleep 60
set +u; source /opt/ros/jazzy/setup.bash
echo "=== ros2 topic list ==="; ros2 topic list
echo "=== ros2 node list ==="; ros2 node list
for i in $(seq 1 40); do
  grep -aq "finished:" /tmp/live_check.log && break
  sleep 5
done
sleep 3
stop_all
pgrep -fa "camera_player|mono_slam_live|da3_depth_node|rviz2" | grep -v pgrep || echo "all stopped"
echo "=== log tail ==="
grep -a -i -e "frames/s" -e "finished:" -e "error" /tmp/live_check.log | tail -4
