#!/usr/bin/env bash
# Python environments for the pipeline inside WSL (run as root after 01_install_ros2.sh).
#   /root/envs/main : pipeline (SuperPoint+LightGlue, PnP, DINOv2 SLAM, maps); sees ROS 2 rclpy
#   /root/envs/da3  : Depth Anything 3 only (same split as on Windows)
# Model weights are copied from the Windows caches, so nothing large is downloaded twice.
set -euo pipefail
WIN=/mnt/c/Users/17664
TORCH_IDX=https://download.pytorch.org/whl/cu128
mkdir -p /root/envs /root/.cache/huggingface/hub /root/.cache/torch/hub/checkpoints

# model caches
cp -rn $WIN/.cache/huggingface/hub/models--depth-anything--DA3METRIC-LARGE /root/.cache/huggingface/hub/ || true
cp -rn $WIN/.cache/huggingface/hub/models--facebook--dinov2-base /root/.cache/huggingface/hub/ || true
cp -n $WIN/.cache/torch/hub/checkpoints/*.pth /root/.cache/torch/hub/checkpoints/ || true

# main env (system site packages so that rclpy from /opt/ros/jazzy is importable)
if [ ! -d /root/envs/main ]; then python3 -m venv --system-site-packages /root/envs/main; fi
M=/root/envs/main/bin/pip
$M install -U pip
$M install torch==2.11.0 torchvision==0.26.0 --index-url $TORCH_IDX
$M install "numpy<2.5" scipy matplotlib pillow opencv-python-headless pyyaml kornia \
  transformers==5.22.2 huggingface_hub safetensors rosbags==0.11.3
$M install "git+https://github.com/cvg/LightGlue.git@5a650c444718caffc2669dc0094cde908f42dd73"
$M install --ignore-installed scipy matplotlib pillow   # system copies (seen via --system-site-packages) are too old for numpy 2
$M install -e /mnt/c/Users/17664/research_ws/src/orbbec_bev_odometry --no-deps || echo "editable install failed; will use PYTHONPATH"

# DA3 env
if [ ! -d /root/envs/da3 ]; then python3 -m venv --system-site-packages /root/envs/da3; fi
D=/root/envs/da3/bin/pip
$D install -U pip
$D install torch==2.11.0 torchvision==0.26.0 --index-url $TORCH_IDX
$D install xformers==0.0.35 --index-url $TORCH_IDX || $D install xformers==0.0.35 || echo "xformers skipped"
if [ ! -d /root/src/Depth-Anything-3 ]; then
  mkdir -p /root/src && git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git /root/src/Depth-Anything-3
fi
git -C /root/src/Depth-Anything-3 checkout 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
$D install -e /root/src/Depth-Anything-3
$D install $(cat /mnt/c/Users/17664/research_ws/wsl/da3_win_pkgs.txt)   # same package set as the Windows DA3 env (addict etc.)
$D install "numpy==1.26.4" "opencv-python-headless==4.11.0.86"

/root/envs/main/bin/python -c "import torch, lightglue, cv2, transformers; print('main ok', torch.__version__, torch.cuda.is_available())"
/root/envs/da3/bin/python -c "import torch, depth_anything_3; print('da3 ok', torch.__version__, torch.cuda.is_available())"
echo ENVS_DONE
