"""Rescale monocular DA3 depth so that the floor sits at the known camera mounting height.

Monocular only: the floor plane is fitted in each DA3 depth frame itself (RANSAC, same rule as
rosbag_to_sequence.floor_from_depth), giving the camera height h_t in DA3 units.  With the camera
height H measured once on the robot, the depth of a frame is multiplied by
  mode 'seq'    : H / median_t(h_t)                (one factor per sequence)
  mode 'window' : H / median(h over +-window frames) (temporally smoothed per-frame factor;
                  falls back to the sequence median where the floor is not seen)
No sensor depth, LiDAR or ground truth is read.
--bias multiplies every factor by a constant.  On the lab data (2026-11-16) DA3 puts the floor ~25 % too
far while scene points are only ~5-10 % too far, so H/h alone shrinks trajectories by ~10 %; a bias of 1.08
was fitted on ONE run (A1) against the LiDAR reference and then applied unchanged to the others.

Output mirrors the DA3 layout: <out-root>/<seq>/color/<stem>.npy (float16 m), plus
<out-root>/<seq>/floor_heights.csv and <out-root>/scale_meta.json.
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


def fit_floor(z, fx, fy, cx, cy, rng, iters=150, thr=0.02, stride=4):
    """Return (camera height, floor normal pointing up in the optical frame) or None."""
    h, w = z.shape
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    zz = z[::stride, ::stride].astype(np.float64)
    ok = np.isfinite(zz) & (zz > 0.4) & (zz < 5.0) & (v > h * 0.55)
    if ok.sum() < 800:
        return None
    p = np.column_stack(((u[ok] - cx) / fx * zz[ok], (v[ok] - cy) / fy * zz[ok], zz[ok]))
    best = None
    for _ in range(iters):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        if abs(n[1]) < 0.8:
            continue
        inl = np.abs((p - a) @ n) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 0.3 * len(p):
        return None
    q = p[best]
    c0 = q.mean(0)
    n = np.linalg.svd(q - c0, full_matrices=False)[2][2]
    if n[1] > 0:
        n = -n
    return float(abs(c0 @ n)), n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset-root', required=True, help='folder holding <seq>/color.txt and sensors.yaml')
    ap.add_argument('--da3-root', required=True)
    ap.add_argument('--out-root', required=True)
    ap.add_argument('--sequences', required=True)
    ap.add_argument('--height', type=float, required=True, help='camera height above the floor (m), measured once')
    ap.add_argument('--mode', choices=['seq', 'window'], default='seq')
    ap.add_argument('--window', type=int, default=15)
    ap.add_argument('--bias', type=float, default=1.0,
                    help='constant multiplied into every factor (DA3 floor-vs-scene bias; 1 = none)')
    ap.add_argument('--fit-only', action='store_true', help='only fit and report heights, write no depth')
    args = ap.parse_args(argv)
    out_root = Path(args.out_root)
    meta = dict(height_m=args.height, bias=args.bias, mode=args.mode, window=args.window, da3_root=args.da3_root, sequences={})
    for seq in args.sequences.split(','):
        sd = Path(args.dataset_root) / seq
        fs = cv2.FileStorage(str(sd / 'sensors.yaml'), cv2.FILE_STORAGE_READ)
        node = fs.getNode('d400_color_optical_frame')
        fx, cx, fy, cy = node.getNode('intrinsics').mat().ravel()
        W = int(node.getNode('width').real())
        fs.release()
        stems = [Path(ln.split()[1]).stem for ln in open(sd / 'color.txt') if ln.strip() and not ln.startswith('#')]
        src = Path(args.da3_root) / seq / 'color'
        rng = np.random.default_rng(0)
        hs = np.full(len(stems), np.nan)
        pitch = np.full(len(stems), np.nan)
        depths = {}
        for i, s in enumerate(stems):
            z = np.load(src / f'{s}.npy').astype(np.float32)
            k = z.shape[1] / W
            r = fit_floor(z, fx * k, fy * k, cx * k, cy * k, rng)
            if r is not None:
                hs[i] = r[0]
                pitch[i] = math.degrees(math.asin(np.clip(r[1][2], -1, 1)))   # >0: camera looks down
        seen = np.isfinite(hs)
        h_med = float(np.nanmedian(hs))
        if args.mode == 'seq':
            fac = np.full(len(stems), args.height / h_med)
        else:
            fac = np.empty(len(stems))
            for i in range(len(stems)):
                win = hs[max(0, i - args.window):i + args.window + 1]
                win = win[np.isfinite(win)]
                fac[i] = args.height / (np.median(win) if win.size >= 3 else h_med)
        (out_root / seq).mkdir(parents=True, exist_ok=True)
        with open(out_root / seq / 'floor_heights.csv', 'w', encoding='utf-8') as f:
            f.write('stem,da3_height_m,da3_pitch_down_deg,factor\n')
            for s, h, p, a in zip(stems, hs, pitch, fac):
                f.write(f'{s},{h:.4f},{p:.3f},{a:.4f}\n')
        fac = fac * args.bias
        if not args.fit_only:
            dst = out_root / seq / 'color'
            dst.mkdir(parents=True, exist_ok=True)
            for s, f in zip(stems, fac):
                z = np.load(src / f'{s}.npy').astype(np.float32)
                np.save(dst / f'{s}.npy', (z * f).astype(np.float16))
        info = dict(frames=len(stems), floor_seen_frac=float(seen.mean()), da3_height_median_m=h_med,
                    da3_height_iqr_m=[float(np.nanpercentile(hs, 25)), float(np.nanpercentile(hs, 75))],
                    da3_pitch_down_median_deg=float(np.nanmedian(pitch)),
                    factor_median=float(np.median(fac)), factor_p5_p95=[float(np.percentile(fac, 5)),
                                                                          float(np.percentile(fac, 95))])
        meta['sequences'][seq] = info
        print(seq, json.dumps(info), flush=True)
    if not args.fit_only:
        out_root.mkdir(parents=True, exist_ok=True)
        json.dump(meta, open(out_root / 'scale_meta.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
