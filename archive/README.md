# archive

Earlier work moved here on 2026-12-01 so the main tree only holds the current pipeline. Nothing was deleted.

- `old_code/`: 36 modules the current pipeline does not import. This covers the depth-camera BEV odometry node, the point-cloud/GICP odometry, the learned BEV runtime and training, yaw filters and diagnostics, the old image PnP and height scaling. It also holds their launch files, three tests and the PCL GICP extension (`pcl_gicp.cpp`, `_pcl_gicp*.so`).
  To run one again, move it back into `src/orbbec_bev_odometry/orbbec_bev_odometry/`. Their imports are relative to that package.
- `old_docs/`: notes that belonged to that work.
- `checkpoints/`: weights of the learned BEV models.
- `offline_results/`, `odom_loop_result/`: results of the point-cloud and yaw experiments.
- `poster_assets/`: figures made for the poster.
- `wsl_test_outputs/`: logs and screenshots from setting up WSL (2026-11-30 to 12-01).
