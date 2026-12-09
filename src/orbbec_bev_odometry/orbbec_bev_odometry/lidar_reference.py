"""Offline 2D LiDAR reference trajectories from ROS 2 bags (/scan + /odom), for evaluating the camera pipeline.

Per bag: scan-to-local-map ICP (point-to-line, wheel odometry as the motion prior) gives a base_link
trajectory that starts at the identity. Across bags: each session's scan map is registered to the first
session's map, so all sessions share one reference frame (the multi-session evaluation needs this).

This is a reference built from our own robot's LiDAR, not survey-grade ground truth. Its quality is
reported (ICP residuals, map sharpness image) so it can be judged before it is used.

Output (in --output-dir)
  <seq>/lidar.csv     t, x, y, yaw   (session frame, base_link, first scan = identity)
  <seq>/odom.csv      t, x, y, yaw   (wheel odometry, same convention)
  <seq>/map.npy       scan map points in the session frame
  global.json         per-session SE(2) from session frame to the first session's frame + scores
  maps.png            all sessions' scan maps in the common frame
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from scipy.spatial import cKDTree


def mat(x, y, th):
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s, x], [s, c, y], [0.0, 0.0, 1.0]])


def vec(T):
    return T[0, 2], T[1, 2], math.atan2(T[1, 0], T[0, 0])


def apply(T, p):
    return p @ T[:2, :2].T + T[:2, 2]


def voxel(p, size):
    if len(p) == 0:
        return p
    keys = np.floor(p / size).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return p[np.sort(idx)]


def read_bag(bag, scan_topic, odom_topic, min_range=0.15):
    scans, odom = [], []
    with AnyReader([Path(bag)]) as r:
        conns = [c for c in r.connections if c.topic in (scan_topic, odom_topic)]
        for c, _, raw in r.messages(connections=conns):
            m = r.deserialize(raw, c.msgtype)
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            if c.topic == scan_topic:
                rng = np.asarray(m.ranges, dtype=np.float64)
                ang = m.angle_min + m.angle_increment * np.arange(len(rng))
                ok = np.isfinite(rng) & (rng > max(m.range_min, min_range)) & (rng < min(m.range_max, 25.0))
                dt = m.time_increment if m.time_increment > 0 else m.scan_time / max(len(rng), 1)
                tau = dt * np.arange(len(rng))          # point time after the header stamp (scan start)
                scans.append((t, np.c_[rng[ok] * np.cos(ang[ok]), rng[ok] * np.sin(ang[ok])], tau[ok]))
            else:
                p, q = m.pose.pose.position, m.pose.pose.orientation
                yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
                odom.append((t, p.x, p.y, yaw))
    scans.sort(key=lambda s: s[0])
    odom = np.array(sorted(odom))
    return scans, odom


def odom_at(odom, t):
    t = min(max(t, odom[0, 0]), odom[-1, 0])
    i = int(np.searchsorted(odom[:, 0], t))
    i = min(max(i, 1), len(odom) - 1)
    a, b = odom[i - 1], odom[i]
    w = 0.0 if b[0] == a[0] else (t - a[0]) / (b[0] - a[0])
    dyaw = math.atan2(math.sin(b[3] - a[3]), math.cos(b[3] - a[3]))
    return mat(a[1] + w * (b[1] - a[1]), a[2] + w * (b[2] - a[2]), a[3] + w * dyaw)


def normals(pts, tree, k=8):
    _, idx = tree.query(pts, k=min(k, len(pts)))
    nb = pts[idx] - pts[idx].mean(axis=1, keepdims=True)
    cov = np.einsum('nki,nkj->nij', nb, nb)
    w, v = np.linalg.eigh(cov)
    n = v[:, :, 0]
    flat = w[:, 0] / np.maximum(w[:, 1], 1e-12)  # small = line-like neighbourhood
    return n, flat


def icp(src, tgt, tree, nrm, good, T0, iters=30, max_d=(0.5, 0.25, 0.12)):
    T = T0.copy()
    resid = float('nan')
    inl = 0.0
    for it in range(iters):
        md = max_d[min(it * len(max_d) // iters, len(max_d) - 1)]
        p = apply(T, src)
        d, j = tree.query(p, distance_upper_bound=md)
        ok = np.isfinite(d) & good[np.minimum(j, len(good) - 1)]
        if ok.sum() < 30:
            break
        p, q, n = p[ok], tgt[j[ok]], nrm[j[ok]]
        r = np.einsum('ij,ij->i', n, p - q)
        J = np.c_[n[:, 0], n[:, 1], n[:, 0] * -p[:, 1] + n[:, 1] * p[:, 0]]
        s = 0.03
        w = np.where(np.abs(r) < s, 1.0, s / np.maximum(np.abs(r), 1e-9))
        H = J.T @ (J * w[:, None]) + 1e-6 * np.eye(3)
        dx = -np.linalg.solve(H, J.T @ (w * r))
        T = mat(dx[0], dx[1], dx[2]) @ T
        resid = float(np.sqrt(np.mean(r ** 2)))
        inl = ok.mean()
        if np.abs(dx).max() < 1e-5:
            break
    return T, resid, inl


class LocalMap:
    def __init__(self, voxel_m, window):
        self.keys, self.voxel_m, self.window = [], voxel_m, window
        self.build()

    def add(self, pts_world):
        self.keys.append(pts_world)
        self.keys = self.keys[-self.window:]
        self.build()

    def build(self):
        pts = voxel(np.vstack(self.keys), self.voxel_m) if self.keys else np.zeros((0, 2))
        self.pts = pts
        if len(pts) >= 10:
            self.tree = cKDTree(pts)
            self.nrm, flat = normals(pts, self.tree)
            self.good = flat < 0.3
        else:
            self.tree = None


def run_session(scans, odom, t_base_laser, args):
    poses, stats, all_pts = [], [], []
    lm = LocalMap(args.voxel, args.window)
    T = np.eye(3)
    o_prev = odom_at(odom, scans[0][0])
    last_key = None
    for k, (t, pl, tau) in enumerate(scans):
        pb = apply(t_base_laser, pl)
        o = odom_at(odom, t)
        if args.deskew:
            # motion compensation: odometry motion between the stamp and each point's own time
            # (--deskew 1 = point i measured at stamp + tau_i; -1 = reversed index order).
            # Lab RPLIDAR S2 bags (2026-11-16): -1 is right (ICP residual 2.15 -> 1.60 cm on A1, +1 makes it worse).
            tp = t + (tau if args.deskew > 0 else tau.max() - tau)
            oinv = np.linalg.inv(o)
            uniq = np.round(tp, 3)
            out_pts = np.empty_like(pb)
            for tv in np.unique(uniq):
                sel = uniq == tv
                out_pts[sel] = apply(oinv @ odom_at(odom, float(tv)), pb[sel])
            pb = out_pts
        pb = voxel(pb, args.scan_voxel)
        T_pred = T @ np.linalg.inv(o_prev) @ o
        o_prev = o
        if lm.tree is None:
            T_new, resid, inl = T_pred, 0.0, 1.0
        else:
            T_new, resid, inl = icp(pb, lm.pts, lm.tree, lm.nrm, lm.good, T_pred)
            if not np.isfinite(resid) or inl < 0.3:
                T_new = T_pred
        T = T_new
        poses.append((t, *vec(T)))
        stats.append((resid, inl))
        if last_key is None:
            moved = True
        else:
            dx, dy, dth = vec(np.linalg.inv(last_key) @ T)
            moved = math.hypot(dx, dy) > args.key_dist or abs(dth) > math.radians(args.key_deg)
        if moved:
            w = apply(T, pb)
            lm.add(w)
            all_pts.append(w)
            last_key = T.copy()
    return np.array(poses), np.array(stats), voxel(np.vstack(all_pts), 0.03)


def odom_rel(odom):
    T0inv = np.linalg.inv(mat(*odom[0, 1:]))
    return np.array([(o[0], *vec(T0inv @ mat(*o[1:]))) for o in odom])


def align_maps(src, tgt, yaw_steps=72, span=4.0, step=0.25, top=8):
    """Global SE(2) registration of two scan maps: coarse grid search, then ICP from the best candidates.

    Sessions may start from different places and headings, so no initial guess is assumed."""
    tree = cKDTree(tgt)
    nrm, flat = normals(tgt, tree)
    good = flat < 0.3
    coarse = voxel(src, 0.15)
    coarse = coarse[:: max(1, len(coarse) // 800)]
    c0 = coarse.mean(axis=0)
    g = np.arange(-span, span + 1e-9, step)
    cands = []
    for k in range(yaw_steps):
        th = 2 * math.pi * k / yaw_steps
        R = mat(0.0, 0.0, th)[:2, :2]
        rot = (coarse - c0) @ R.T + tgt.mean(axis=0)
        for dx in g:
            for dy in g:
                d, _ = tree.query(rot + (dx, dy), distance_upper_bound=0.15)
                cands.append((float(np.mean(np.isfinite(d))), th, dx, dy))
    cands.sort(reverse=True)
    sub = src[:: max(1, len(src) // 4000)]
    best = None
    for sc, th, dx, dy in cands[:top]:
        R = mat(0.0, 0.0, th)
        t = tgt.mean(axis=0) + (dx, dy) - R[:2, :2] @ c0
        T0 = mat(t[0], t[1], th)
        T, resid, _ = icp(sub, tgt, tree, nrm, good, T0, iters=60, max_d=(0.6, 0.3, 0.12))
        d, _ = tree.query(apply(T, sub))
        score = float(np.mean(d < 0.08))
        if best is None or score > best[1]:
            best = (T, score, resid)
    return best


def save_csv(path, rows, header):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bag', action='append', nargs=2, metavar=('BAG', 'SEQ'), required=True)
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--scan-topic', default='/scan')
    ap.add_argument('--odom-topic', default='/odom')
    ap.add_argument('--laser-xy-yaw', type=float, nargs=3, default=[0.0, 0.0, math.pi],
                    help='base_link -> laser in 2D (default from rplidar_s2.launch.py: 0, 0, 180 deg)')
    ap.add_argument('--min-range', type=float, default=0.5,
                    help='drop returns closer than this (robot body, person walking alongside)')
    ap.add_argument('--voxel', type=float, default=0.04)
    ap.add_argument('--scan-voxel', type=float, default=0.04)
    ap.add_argument('--window', type=int, default=40)
    ap.add_argument('--key-dist', type=float, default=0.15)
    ap.add_argument('--key-deg', type=float, default=8.0)
    ap.add_argument('--deskew', type=int, default=0, choices=(-1, 0, 1),
                    help='odometry-based scan motion compensation: 1 points timed from the stamp in index order, '
                         '-1 reversed order (diagnostic), 0 off (default, as in the 2026-11-16 reference)')
    args = ap.parse_args(argv)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_bl = mat(*args.laser_xy_yaw)
    maps, report = {}, {}
    for bag, seq in args.bag:
        scans, odom = read_bag(bag, args.scan_topic, args.odom_topic, args.min_range)
        poses, stats, mp = run_session(scans, odom, t_bl, args)
        d = out / seq
        d.mkdir(exist_ok=True)
        save_csv(d / 'lidar.csv', poses.tolist(), ['t', 'x', 'y', 'yaw'])
        save_csv(d / 'odom.csv', odom_rel(odom).tolist(), ['t', 'x', 'y', 'yaw'])
        np.save(d / 'map.npy', mp)
        maps[seq] = mp
        path = float(np.sum(np.hypot(np.diff(poses[:, 1]), np.diff(poses[:, 2]))))
        ox = odom_rel(odom)
        opath = float(np.sum(np.hypot(np.diff(ox[:, 1]), np.diff(ox[:, 2]))))
        end_gap = float(math.hypot(poses[-1, 1] - poses[0, 1], poses[-1, 2] - poses[0, 2]))
        report[seq] = dict(bag=bag, scans=len(scans), duration_s=float(poses[-1, 0] - poses[0, 0]),
                           lidar_path_m=path, odom_path_m=opath, odom_over_lidar=opath / max(path, 1e-9),
                           icp_resid_median_m=float(np.nanmedian(stats[:, 0])),
                           icp_inlier_median=float(np.median(stats[:, 1])),
                           icp_low_inlier_frac=float(np.mean(stats[:, 1] < 0.5)),
                           start_end_gap_m=end_gap)
        print(seq, json.dumps(report[seq]), flush=True)
    seqs = [s for _, s in args.bag]
    ref = seqs[0]
    glob = {ref: dict(T=[0.0, 0.0, 0.0], score=1.0)}
    for s in seqs[1:]:
        T, score, resid = align_maps(maps[s], maps[ref])
        glob[s] = dict(T=list(vec(T)), score=score, resid_m=resid)
        print('align', s, '->', ref, glob[s], flush=True)
    json.dump(dict(sessions=report, global_frame=ref, to_global=glob), open(out / 'global.json', 'w'), indent=1)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(14, 7))
        for s in seqs:
            T = mat(*glob[s]['T'])
            p = apply(T, maps[s])
            ax[0].scatter(p[:, 0], p[:, 1], s=0.2, label=s)
            tr = np.loadtxt(out / s / 'lidar.csv', delimiter=',', skiprows=1)
            q = apply(T, tr[:, 1:3])
            ax[1].plot(q[:, 0], q[:, 1], lw=1, label=s)
        for a, title in zip(ax, ['LiDAR scan maps (common frame)', 'LiDAR reference trajectories']):
            a.set_aspect('equal')
            a.set_title(title)
            a.legend(markerscale=20, fontsize=8)
        fig.tight_layout()
        fig.savefig(out / 'maps.png', dpi=130)
    except Exception as e:  # plotting is optional
        print('plot failed:', e)


if __name__ == '__main__':
    main()
