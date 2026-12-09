#!/usr/bin/env bash
set -e
R=/root/results/lab2_wsl_20261130_181820
for G in A B; do [ -e $R/nav2_${G}_clean ] || cp -r $R/map_rules_20261201_224700/${G}_new $R/nav2_${G}_clean; done
ls $R; ls $R/nav2_A_clean; cat /root/results/LATEST
