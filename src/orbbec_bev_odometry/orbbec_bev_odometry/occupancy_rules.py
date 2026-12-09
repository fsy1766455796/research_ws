"""Shared occupancy-grid rules for the offline map (export_nav2_map) and the live ROS 2 map (mono_slam_live).

Per frame (robot frame, x forward / y left, metres):
* obstacle evidence: BEV cells with any point 0.25-1.8 m high (channels 6, 7, 8) within ``max_range``;
* free evidence: for every 1 deg bearing in the camera field of view, the cells from the camera to just
  before the nearest obstacle.  Bearings without an obstacle are cleared up to the farthest floor cell
  (channel 5, -0.2..0.25 m) seen on that bearing, so open floor no longer shows as radial stripes.

Accumulated over frames, a cell is occupied with at least ``min_occ_hits`` obstacle hits that are also at least
``min_occ_share`` of all its hits; free with at least ``min_free_hits`` free hits; otherwise unknown.  Occupied
blobs smaller than ``min_blob`` cells (8-connected) are dropped as depth noise.

Rules before 2026-12-01 (kept reproducible with legacy=True / the old CLI values): max_range 4 m,
min_occ_hits 3, min_occ_share 0.3, no floor clearing, no blob filter.
"""

import math

import numpy as np

CAM = np.array([0.23, 0.0])          # camera position in base_link (forward, left)
HALF_FOV_DEG = 34

DEFAULTS = dict(max_range=3.0, min_occ_hits=4, min_occ_share=0.5, min_free_hits=2, min_blob=4, floor_clear=True)
LEGACY = dict(max_range=4.0, min_occ_hits=3, min_occ_share=0.3, min_free_hits=2, min_blob=0, floor_clear=False)


def _cell_points(mask, res, forward_min, left_min):
    rows, cols = np.nonzero(mask)
    return np.column_stack((forward_min + (rows + 0.5) * res, left_min + (cols + 0.5) * res))


def frame_cells(bev, res, forward_min, left_min, max_range=3.0, floor_clear=True):
    """Obstacle points and free points [forward, left] of one 9-channel BEV."""
    obstacle = (bev[6] > 0.5) | (bev[7] > 0.5) | (bev[8] > 0.5)
    pts = _cell_points(obstacle, res, forward_min, left_min)
    pts = pts[np.hypot(pts[:, 0], pts[:, 1]) <= max_range]
    rel = pts - CAM
    ok = rel[:, 0] > 0.05
    bearing = np.degrees(np.arctan2(rel[ok, 1], rel[ok, 0]))
    dist = np.hypot(rel[ok, 0], rel[ok, 1])
    if floor_clear:
        fl = _cell_points((bev[5] > 0.5) & ~obstacle, res, forward_min, left_min) - CAM
        fl = fl[(fl[:, 0] > 0.05) & (np.hypot(fl[:, 0], fl[:, 1]) <= max_range)]
        fl_bearing = np.degrees(np.arctan2(fl[:, 1], fl[:, 0]))
        fl_dist = np.hypot(fl[:, 0], fl[:, 1])
    free = []
    for b in range(-HALF_FOV_DEG, HALF_FOV_DEG + 1):
        sel = np.abs(bearing - b) <= 0.5
        if sel.any():
            d = dist[sel].min() - 1.5 * res
        elif floor_clear:
            fsel = np.abs(fl_bearing - b) <= 0.5
            if not fsel.any():
                continue
            d = fl_dist[fsel].max()
        else:
            continue
        if d <= 0.2:
            continue
        r = np.arange(0.2, d, res / 2)
        a = math.radians(b)
        free.append(np.column_stack((CAM[0] + r * math.cos(a), CAM[1] + r * math.sin(a))))
    free = np.concatenate(free) if free else np.zeros((0, 2))
    return pts, free


def classify(occ, free, min_occ_hits=4, min_occ_share=0.5, min_free_hits=2, min_blob=4):
    """Boolean (occupied, free) grids from accumulated hit counts."""
    occupied = (occ >= min_occ_hits) & (occ >= min_occ_share * (occ + free))
    if min_blob > 1 and occupied.any():
        from scipy import ndimage
        lab, n = ndimage.label(occupied, structure=np.ones((3, 3)))
        if n:
            size = np.bincount(lab.ravel())
            small = size < min_blob
            small[0] = False
            occupied &= ~small[lab]
    is_free = (free >= min_free_hits) & ~occupied
    return occupied, is_free
