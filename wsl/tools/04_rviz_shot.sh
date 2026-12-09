#!/usr/bin/env bash
# Open the saved map in RViz for ~25 s, take a screenshot of the WSL display (only WSL windows), close.
# usage: bash 04_rviz_shot.sh OUT_PNG [extra env, e.g. LIBGL_ALWAYS_SOFTWARE=1]
set -eo pipefail
command -v xwd > /dev/null || (apt-get install -y -qq x11-apps netpbm > /dev/null)
OUT=$1; shift || true
for kv in "$@"; do export "$kv"; done
timeout 40 bash /mnt/c/Users/17664/research_ws/ros2_demo/show_map.sh > /tmp/show_map.log 2>&1 &
sleep 25
WID=$(xwininfo -root -tree | grep -i "rviz" | grep -o "0x[0-9a-f]*" | head -1)
echo "window $WID"
xwd -id "$WID" -silent | xwdtopnm 2>/dev/null | pnmtopng > "$OUT"
grep -a -i "error" /tmp/rviz.log | sort -u | head -5 || true
wait || true
echo shot "$OUT"
