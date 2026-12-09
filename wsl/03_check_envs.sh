#!/usr/bin/env bash
# Quick check that both Python envs see ROS 2 and the project code.
set -e
sed -i 's/include-system-site-packages = false/include-system-site-packages = true/' /root/envs/da3/pyvenv.cfg
source /opt/ros/jazzy/setup.bash
export PYTHONPATH=/mnt/c/Users/17664/research_ws/src/orbbec_bev_odometry:$PYTHONPATH
/root/envs/da3/bin/python -c "import rclpy, numpy, torch, depth_anything_3; from orbbec_bev_odometry.scale_da3_by_floor_curve import fit_curve; print('da3+ros ok', numpy.__version__, torch.cuda.is_available())"
/root/envs/main/bin/python -c "import rclpy, numpy, lightglue, tf2_ros, torch; from orbbec_bev_odometry.multichannel_bev import depth_to_multichannel_bev; from orbbec_bev_odometry import appearance_slam, multi_scene_pnp; print('main+ros ok', numpy.__version__, torch.cuda.is_available())"
