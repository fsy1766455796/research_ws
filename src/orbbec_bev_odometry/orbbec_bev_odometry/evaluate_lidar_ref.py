"""Evaluate camera trajectories (appearance_slam trajectories.csv) against the LiDAR reference (lidar_reference.py).

Reported per session
  front-end ATE   raw (front-end) poses vs LiDAR, one SE(2) alignment per session (no scale)
  wheel-odom ATE  /odom vs LiDAR on the same timestamps, same alignment rule (a baseline)
  length ratio    path length / LiDAR path length, measured on 0.5 s resampled poses (less jitter)
  turn vs straight  forward-motion ratio (estimate / LiDAR) on 0.5 s steps with |yaw rate| above or
                  below --turn-dps
Whole map
  SLAM ATE        optimized poses of all sessions vs the LiDAR common frame, ONE SE(2) alignment
                  (sessions not placed by the SLAM are excluded and listed)

The camera base frame sits under the camera; the LiDAR base_link sits under the LiDAR, and the camera is
mounted directly above the LiDAR, so both describe the same vertical axis up to a few centimetres.
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def load_ref(path):
    a = np.loadtxt(path, delimiter=',', skiprows=1)
    return a[np.argsort(a[:, 0])]


def interp(ref, t):
    x = np.interp(t, ref[:, 0], ref[:, 1])
    y = np.interp(t, ref[:, 0], ref[:, 2])
    yaw = np.interp(t, ref[:, 0], np.unwrap(ref[:, 3]))
    return np.c_[x, y, yaw]


def se2_align(src, dst):
    """R, t minimising |R src + t - dst| (2D Umeyama, no scale)."""
    ms, md = src.mean(0), dst.mean(0)
    H = (src - ms).T @ (dst - md)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, md - R @ ms


def ate(src, dst):
    R, t = se2_align(src, dst)
    e = src @ R.T + t - dst
    return float(np.sqrt(np.mean(np.sum(e ** 2, 1)))), R, t


def resample(t, xyyaw, dt):
    tt = np.arange(t[0], t[-1], dt)
    out = np.c_[np.interp(tt, t, xyyaw[:, 0]), np.interp(tt, t, xyyaw[:, 1]),
                np.interp(tt, t, np.unwrap(xyyaw[:, 2]))]
    return tt, out


def steps(p):
    """Forward motion (in the previous pose's heading) and yaw change between consecutive poses."""
    d = np.diff(p[:, :2], axis=0)
    fwd = d[:, 0] * np.cos(p[:-1, 2]) + d[:, 1] * np.sin(p[:-1, 2])
    return fwd, np.diff(p[:, 2])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--trajectories', required=True, help='appearance_slam trajectories.csv')
    ap.add_argument('--lidar-ref', required=True, help='lidar_reference.py output dir')
    ap.add_argument('--output', required=True, help='json report path')
    ap.add_argument('--label', default='')
    ap.add_argument('--dt', type=float, default=0.5)
    ap.add_argument('--turn-dps', type=float, default=15.0)
    args = ap.parse_args(argv)

    ref_dir = Path(args.lidar_ref)
    glob = json.load(open(ref_dir / 'global.json'))['to_global']
    rows = defaultdict(list)
    placed = {}
    with open(args.trajectories, encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            rows[r['sequence']].append(r)
            placed[r['sequence']] = r.get('optimized_x_m', '') not in ('', 'nan')
    report = {'label': args.label, 'sessions': {}, 'turn_dps': args.turn_dps}
    all_opt, all_ref, excluded = [], [], []
    for seq in sorted(rows):
        if not (ref_dir / seq / 'lidar.csv').exists():
            continue
        rr = rows[seq]
        t = np.array([float(r['timestamp']) for r in rr])
        raw = np.array([[float(r['raw_x_m']), float(r['raw_y_m']), float(r['raw_yaw_rad'])] for r in rr])
        lid = load_ref(ref_dir / seq / 'lidar.csv')
        odo = load_ref(ref_dir / seq / 'odom.csv')
        keep = (t >= lid[0, 0]) & (t <= lid[-1, 0])
        t, raw = t[keep], raw[keep]
        L = interp(lid, t)
        O = interp(odo, t)
        fe, _, _ = ate(raw[:, :2], L[:, :2])
        oe, _, _ = ate(O[:, :2], L[:, :2])
        tt, Lr = resample(t, L, args.dt)
        _, Cr = resample(t, raw, args.dt)
        _, Or = resample(t, O, args.dt)
        lf, ly = steps(Lr)
        cf, _ = steps(Cr)
        of, _ = steps(Or)
        turn = np.abs(np.degrees(ly)) / args.dt > args.turn_dps
        mov = np.abs(lf) > 0.02

        def ratio(est, m):
            return float(np.sum(est[m]) / max(np.sum(lf[m]), 1e-9)) if m.any() else None

        def length(p):
            return float(np.sum(np.hypot(*np.diff(p[:, :2], axis=0).T)))

        yaw_err = np.degrees(wrap((raw[-1, 2] - raw[0, 2]) - (L[-1, 2] - L[0, 2])))
        report['sessions'][seq] = dict(
            frames=int(len(t)), lidar_len_m=length(Lr),
            frontend_ate_m=fe, odom_ate_m=oe,
            frontend_len_ratio=length(Cr) / max(length(Lr), 1e-9),
            odom_len_ratio=length(Or) / max(length(Lr), 1e-9),
            frontend_fwd_ratio_straight=ratio(cf, mov & ~turn), frontend_fwd_ratio_turn=ratio(cf, mov & turn),
            odom_fwd_ratio_straight=ratio(of, mov & ~turn), odom_fwd_ratio_turn=ratio(of, mov & turn),
            turn_step_frac=float(np.mean(turn[mov])) if mov.any() else None,
            frontend_total_yaw_err_deg=float(yaw_err))
        if placed[seq]:
            opt = np.array([[float(r['optimized_x_m']), float(r['optimized_y_m'])] for r in rr])[keep]
            g = glob[seq]['T']
            c, s = math.cos(g[2]), math.sin(g[2])
            Lg = L[:, :2] @ np.array([[c, -s], [s, c]]).T + g[:2]
            all_opt.append(opt)
            all_ref.append(Lg)
        else:
            excluded.append(seq)
    if all_opt:
        e, _, _ = ate(np.vstack(all_opt), np.vstack(all_ref))
        report['slam_whole_map_ate_m'] = e
    report['slam_excluded'] = excluded
    s = report['sessions'].values()
    report['mean'] = {k: float(np.mean([v[k] for v in s if v[k] is not None]))
                      for k in next(iter(s)).keys() if k != 'frames'}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(args.output, 'w'), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
