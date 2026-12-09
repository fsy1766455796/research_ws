#!/usr/bin/env bash
# Group-meeting demo: export the SLAM maps for Nav2 and score the trajectories against LiDAR,
# starting from SLAM trajectories that were computed beforehand. Takes a few seconds.
# The front end (about 5 min per sequence) is not run here; see run_lab2_da3rc.sh.
# Group A = lab2-1..3 (slam/), group B = lab2-4..6 (slam_B/).
# usage: bash scripts/demo_lab2_backend.sh [RESULT_DIR_NAME]
set -euo pipefail

SRC=D:/dataset/openloris_bev_results/${1:-lab2_da3rc_v9_20261116}
LIDAR=D:/dataset/openloris_bev_results/lab2_lidar_ref_deskew_20261116
OUT=D:/dataset/openloris_bev_results/demo_$(date +%Y%m%d_%H%M%S)
PKG=C:/Users/17664/research_ws/src/orbbec_bev_odometry
PY=C:/Users/17664/research_ws/.venv/Scripts/python.exe

test ! -e "$OUT" || { echo "refuse to overwrite $OUT"; exit 1; }
cd "$PKG"
mkdir -p "$OUT"

for G in A B; do
  if [ "$G" = A ]; then SL=slam; else SL=slam_B; fi
  TR="$SRC/$SL/trajectories.csv"
  test -f "$TR" || { echo "missing $TR"; exit 1; }
  echo "== group $G =="
  # build_global_map.py (grey-level diagnostic figure) is left out on purpose: on the lab data its
  # "ground truth" panel stacks every frame at the origin because groundtruth.txt is an all-zero placeholder.
  echo "[1/2] Nav2 map (PGM + YAML)"
  "$PY" -m orbbec_bev_odometry.export_nav2_map --trajectories "$TR" --output-dir "$OUT/$G/nav2" > "$OUT/$G.nav2.log" 2>&1
  echo "[2/2] compare with LiDAR"
  "$PY" -m orbbec_bev_odometry.evaluate_lidar_ref --trajectories "$TR" --lidar-ref "$LIDAR" \
    --output "$OUT/$G/eval.json" --label "demo $G" > "$OUT/$G.eval.log" 2>&1
done

"$PY" -c "
import json, sys
a = json.load(open(sys.argv[1])); b = json.load(open(sys.argv[2]))
print()
print('front-end ATE (mean of 6): %.1f cm' % (100 * a['mean']['frontend_ate_m']))
print('SLAM whole-map ATE  A    : %.1f cm' % (100 * a['slam_whole_map_ate_m']))
print('SLAM whole-map ATE  B    : %.1f cm' % (100 * b['slam_whole_map_ate_m']))
print('path length ratio        : %.3f' % a['mean']['frontend_len_ratio'])
" "$OUT/A/eval.json" "$OUT/B/eval.json"
# map.pgm is the raw Nav2 map (1 pixel = 1 cell, no text). Save the same pixels as PNG so Windows can open it,
# enlarged 4x with nearest-neighbour so cells stay sharp; nothing is drawn on it.
"$PY" -c "
import sys
from PIL import Image
for p in sys.argv[1:]:
    im = Image.open(p + '/map.pgm')
    im.save(p + '/map_raw.png')
    im.resize((im.width * 4, im.height * 4), Image.NEAREST).save(p + '/map_raw_x4.png')
" "$OUT/A/nav2" "$OUT/B/nav2"
echo "raw  : $OUT/A/nav2/map_raw_x4.png  $OUT/B/nav2/map_raw_x4.png"
echo "nav2 : $OUT/A/nav2/map.pgm + map.yaml  $OUT/B/nav2/map.pgm + map.yaml"
