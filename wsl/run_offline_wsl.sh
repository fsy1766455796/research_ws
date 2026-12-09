#!/usr/bin/env bash
# Whole lab2 pipeline inside WSL, from colour images to Nav2 maps and LiDAR scores (same steps and settings
# as run_lab2_da3rc.sh on Windows). Run as root in Ubuntu-24.04 after 01/02 scripts.
#   STEP 1 DA3 depth (DA3 env)  2 floor range curve  3 front end (SuperPoint+LightGlue PnP)
#   4 BEV cache  5 appearance SLAM, group A (lab2-1..3) and group B (lab2-4..6)  6 Nav2 maps  7 LiDAR evaluation
# Usage: bash run_offline_wsl.sh [--reuse-da3]
#   --reuse-da3 : skip step 1 and read the DA3 depth computed on Windows (saves ~30-60 min)
# Outputs go to the Linux disk: /root/results/lab2_wsl_<time>/ (never overwritten).
set -euo pipefail
set +u; source /opt/ros/jazzy/setup.bash; set -u
export PYTHONPATH=/mnt/c/Users/17664/research_ws/src/orbbec_bev_odometry:$PYTHONPATH
PY=/root/envs/main/bin/python
PYDA3=/root/envs/da3/bin/python
PKG=/mnt/c/Users/17664/research_ws/src/orbbec_bev_odometry/orbbec_bev_odometry
ROOT=/mnt/d/dataset/lab2_femto_20261116
LIDAR=/mnt/d/dataset/openloris_bev_results/lab2_lidar_ref_deskew_20261116
OUT=/root/results/lab2_wsl_$(date +%Y%m%d_%H%M%S)
SEQS="lab2-1 lab2-2 lab2-3 lab2-4 lab2-5 lab2-6"
test ! -e "$OUT"
mkdir -p "$OUT"
cd /root
echo "results: $OUT"

if [ "${1:-}" = "--reuse-da3" ]; then
  DA3=/mnt/d/dataset/lab2_da3_depth_20261116
  echo "[1/7] DA3 depth: reused from $DA3"
else
  DA3=$OUT/da3_depth
  echo "[1/7] DA3 depth (about 1500 frames per sequence)"
  for s in $SEQS; do
    read FX FY < <($PY -c "import json;c=json.load(open('$ROOT/lab2/$s/conversion.json'));print(*c['intrinsics_fx_fy_cx_cy'][:2])")
    $PYDA3 $PKG/gen_da3_depth.py --sequence-dir $ROOT/lab2/$s --out-dir $DA3/$s --fx $FX --fy $FY --out-scale 0.5 \
      > $OUT/da3_$s.log 2>&1
    tail -1 $OUT/da3_$s.log
  done
fi

echo "[2/7] floor range curve"
DEP=$OUT/da3rc_depth
time $PY -m orbbec_bev_odometry.scale_da3_by_floor_curve --dataset-root $ROOT/lab2 --da3-root $DA3 --out-root $DEP \
  --sequences ${SEQS// /,} --height 0.345 --pitch-down-deg 0 --window 15 > $OUT/floor_curve.log 2>&1

echo "[3/7] front end"
for g in "g1 lab2-1,lab2-2,lab2-3" "g2 lab2-4,lab2-5,lab2-6"; do
  set -- $g
  $PY -m orbbec_bev_odometry.multi_scene_pnp --dataset-root $ROOT --da3-root $DEP --sequences $2 --max-step-m 0.4 \
    --matcher superpoint_lightglue --output-dir $OUT/$1 > $OUT/front_$1.txt 2>&1
  grep -o '"seconds": [0-9.]*' $OUT/front_$1.txt || true
done

echo "[4/7] BEV cache"
C=$OUT/bev_cache
for n in 1 2 3 4 5 6; do
  p=$(ls $OUT/g*/lab2-$n/predictions.csv)
  $PY -m orbbec_bev_odometry.multi_scene_bev_prep --predictions $p --dataset-root $ROOT --da3-root $DEP \
    --cache-root $C --manifest $C/manifests/lab2-$n.jsonl > $OUT/prep_lab2-$n.txt 2>&1
done

for G in A B; do
  if [ $G = A ]; then NS="1 2 3"; else NS="4 5 6"; fi
  args=""
  for n in $NS; do args="$args --input $(ls $OUT/g*/lab2-$n/predictions.csv) $C/manifests/lab2-$n.jsonl"; done
  echo "[5/7] appearance SLAM, group $G"
  $PY -m orbbec_bev_odometry.appearance_slam $args --dataset-root $ROOT --depth-source da3 --da3-root $DEP \
    --model-dir /mnt/d/models/dinov2-base --output-dir $OUT/slam_$G --set top_k 6 --set min_similarity 0.5 \
    --set consistency_window 3 --set odom_sigma_m 0.01 --set odom_sigma_deg 0.2 --set loop_sigma_m 0.15 \
    --set loop_sigma_deg 3.0 > $OUT/slam_$G.log 2>&1
  echo "[6/7] Nav2 map, group $G"
  # map rules: occupancy_rules.DEFAULTS (2026-12-01); add --legacy-rules for the old maps
  $PY -m orbbec_bev_odometry.export_nav2_map --trajectories $OUT/slam_$G/trajectories.csv --output-dir $OUT/nav2_$G \
    > $OUT/nav2_$G.log 2>&1
  echo "[7/7] LiDAR evaluation, group $G"
  $PY -m orbbec_bev_odometry.evaluate_lidar_ref --trajectories $OUT/slam_$G/trajectories.csv --lidar-ref $LIDAR \
    --output $OUT/eval_$G.json --label "wsl $G" > $OUT/eval_$G.log 2>&1
done

$PY -c "
import json, sys
a = json.load(open(sys.argv[1])); b = json.load(open(sys.argv[2]))
s = {**a['sessions'], **b['sessions']}
mean = lambda k: sum(v[k] for v in s.values()) / len(s)
print()
print('front-end ATE (mean of %d): %.1f cm' % (len(s), 100 * mean('frontend_ate_m')))
print('SLAM whole-map ATE  A    : %.1f cm' % (100 * a['slam_whole_map_ate_m']))
print('SLAM whole-map ATE  B    : %.1f cm' % (100 * b['slam_whole_map_ate_m']))
print('path length ratio        : %.3f' % mean('frontend_len_ratio'))
" $OUT/eval_A.json $OUT/eval_B.json
echo "maps: $OUT/nav2_A/map.yaml  $OUT/nav2_B/map.yaml"
echo "$OUT" > /root/results/LATEST
