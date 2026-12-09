#!/usr/bin/env bash
# Import every module of the package and run the unit tests (used after the 2026-12-01 clean-up).
set +u; source /opt/ros/jazzy/setup.bash
export PYTHONPATH=/mnt/c/Users/17664/research_ws/src/orbbec_bev_odometry:$PYTHONPATH
cd /mnt/c/Users/17664/research_ws/src/orbbec_bev_odometry
for f in orbbec_bev_odometry/*.py; do m=$(basename $f .py); [ $m = __init__ ] && continue
  /root/envs/main/bin/python -c "import orbbec_bev_odometry.$m" 2>&1 | tail -1 | sed "s/^/$m: /"; done
echo "imports checked"
/root/envs/main/bin/python -m pytest -q -p no:cacheprovider test --ignore=test/test_flake8.py --ignore=test/test_pep257.py --ignore=test/test_copyright.py 2>&1 | tail -5
