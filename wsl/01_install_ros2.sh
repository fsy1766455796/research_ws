#!/usr/bin/env bash
# Install ROS 2 Jazzy (desktop = includes RViz2) + Nav2 map server on Ubuntu 24.04 (WSL). Run as root.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y software-properties-common curl locales
locale-gen en_US.UTF-8
add-apt-repository -y universe
V=$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest | grep -F tag_name | awk -F\" '{print $4}')
curl -L -o /tmp/ros2-apt-source.deb "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${V}/ros2-apt-source_${V}.$(. /etc/os-release && echo $VERSION_CODENAME)_all.deb"
apt-get install -y /tmp/ros2-apt-source.deb
apt-get update
apt-get install -y ros-jazzy-desktop ros-jazzy-nav2-map-server ros-jazzy-nav2-lifecycle-manager \
  python3-venv python3-pip python3-colcon-common-extensions
grep -q "ros/jazzy/setup.bash" /root/.bashrc || echo "source /opt/ros/jazzy/setup.bash" >> /root/.bashrc
echo ROS2_INSTALL_DONE
