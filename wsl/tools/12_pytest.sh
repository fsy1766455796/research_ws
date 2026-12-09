#!/usr/bin/env bash
set +u; source /opt/ros/jazzy/setup.bash
cd /mnt/c/Users/17664/research_ws/src/orbbec_bev_odometry
PYTHONPATH=.:$PYTHONPATH /root/envs/main/bin/python -m pytest -q -p no:cacheprovider test -k 'not flake8 and not pep257' 2>&1 | tail -4
