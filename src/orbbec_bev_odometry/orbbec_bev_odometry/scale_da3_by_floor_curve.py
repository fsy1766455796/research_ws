"""Range-dependent rescaling of monocular DA3 depth from the floor, with the camera height and mounting pitch
measured once on the robot (no sensor depth, LiDAR or ground truth is read).

Finding behind it (lab data and OpenLORIS corridor, 2026-11-17): DA3's error depends mainly on range (near
points are placed too far, by ~20 % at < 1 m and a few % at 2-3 m), and floor and non-floor pixels at the same
range are off by about the same amount.  So the floor, whose true depth follows from geometry, can be used as an
in-image ruler for every range it covers:
  floor pixels : lower image, DA3 height below the camera (along the known floor normal) within +-8 % of the
                 dominant peak of the height histogram
  z_true       = H / (ray . n)              (ray with z = 1, n = floor normal pointing down)
  s(z)         = a + b z   fitted robustly to z_true / z_da3 over the floor pixels
  depth        = z * s(clip(z, floor 5th..95th percentile range))
(a, b) are smoothed with a median over +-window frames; frames without a usable floor use the sequence median.
Output mirrors the DA3 layout: <out-root>/<seq>/color/<stem>.npy (float16 m), <seq>/floor_curve.csv, scale_meta.json.
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


def fit_curve(za, K, H, n, zlo=0.5, zhi=4.0):
    """Return (a, b, z_lo, z_hi, n_floor_px) or None."""
    fx, fy, cx, cy = K
    h, w = za.shape
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    rd = ((u - cx) / fx) * n[0] + ((v - cy) / fy) * n[1] + n[2]
    hgt = za * rd
    cand = (v > cy + 5) & (rd > 0.02) & np.isfinite(za) & (za > zlo) & (za < zhi)
    if cand.sum() < 500:
        return None
    hist, edges = np.histogram(hgt[cand], bins=80, range=(0.5 * H, 2.0 * H))
    pk = 0.5 * (edges[hist.argmax()] + edges[hist.argmax() + 1])
    fl = cand & (np.abs(hgt - pk) < 0.08 * pk)
    if fl.sum() < 300:
        return None
    z = za[fl].astype(np.float64)
    s = (H / rd[fl]) / z
    wt = np.ones_like(z)
    for _ in range(3):
        A = np.column_stack((np.ones_like(z), z)) * wt[:, None]
        a, b = np.linalg.lstsq(A, s * wt, rcond=None)[0]
        r = s - (a + b * z)
        sig = 1.4826 * np.median(np.abs(r)) + 1e-6
        wt = 1.0 / np.maximum(1.0, np.abs(r) / (2 * sig))
    return float(a), float(b), float(np.percentile(z, 5)), float(np.percentile(z, 95)), int(fl.sum())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset-root', required=True, help='folder holding <seq>/color.txt and conversion.json or sensors.yaml')
    ap.add_argument('--da3-root', required=True)
    ap.add_argument('--out-root', required=True)
    ap.add_argument('--sequences', required=True)
    ap.add_argument('--height', type=float, required=True, help='camera height above the floor (m), measured once')
    ap.add_argument('--pitch-down-deg', type=float, default=0.0, help='camera mounting pitch, >0 looks down, measured once')
    ap.add_argument('--window', type=int, default=15)
    args = ap.parse_args(argv)
    pd = math.radians(args.pitch_down_deg)
    n = np.array([0.0, math.cos(pd), math.sin(pd)])
    out_root = Path(args.out_root)
    meta = dict(height_m=args.height, pitch_down_deg=args.pitch_down_deg, window=args.window,
                da3_root=args.da3_root, sequences={})
    for seq in args.sequences.split(','):
        sd = Path(args.dataset_root) / seq
        if (sd / 'conversion.json').exists():
            c = json.load(open(sd / 'conversion.json'))
            fx, fy, cx, cy = c['intrinsics_fx_fy_cx_cy']
            W = c['image_size'][0]
        else:
            fs = cv2.FileStorage(str(sd / 'sensors.yaml'), cv2.FILE_STORAGE_READ)
            node = fs.getNode('d400_color_optical_frame')
            fx, cx, fy, cy = node.getNode('intrinsics').mat().ravel()
            W = int(node.getNode('width').real())
            fs.release()
        stems = [Path(ln.split()[1]).stem for ln in open(sd / 'color.txt') if ln.strip() and not ln.startswith('#')]
        src = Path(args.da3_root) / seq / 'color'
        prm = np.full((len(stems), 4), np.nan)
        for i, s in enumerate(stems):
            z = np.load(src / f'{s}.npy').astype(np.float32)
            k = z.shape[1] / W
            r = fit_curve(z, (fx * k, fy * k, cx * k, cy * k), args.height, n)
            if r is not None:
                prm[i] = r[:4]
        seen = np.isfinite(prm[:, 0])
        med = np.nanmedian(prm, 0)
        sm = np.empty_like(prm)
        for i in range(len(stems)):
            win = prm[max(0, i - args.window):i + args.window + 1]
            win = win[np.isfinite(win[:, 0])]
            sm[i] = np.median(win, 0) if len(win) >= 3 else med
        dst = out_root / seq / 'color'
        dst.mkdir(parents=True, exist_ok=True)
        with open(out_root / seq / 'floor_curve.csv', 'w', encoding='utf-8') as f:
            f.write('stem,a,b,z_lo,z_hi,a_smooth,b_smooth\n')
            for s, p, q in zip(stems, prm, sm):
                f.write(f'{s},{p[0]:.4f},{p[1]:.4f},{p[2]:.3f},{p[3]:.3f},{q[0]:.4f},{q[1]:.4f}\n')
        sc_mid = []
        for s, q in zip(stems, sm):
            z = np.load(src / f'{s}.npy').astype(np.float32)
            fac = q[0] + q[1] * np.clip(z, q[2], q[3])
            np.save(dst / f'{s}.npy', (z * fac).astype(np.float16))
            sc_mid.append(q[0] + q[1] * 2.0)
        info = dict(frames=len(stems), floor_seen_frac=float(seen.mean()),
                    a_b_median=[float(med[0]), float(med[1])], floor_range_median_m=[float(med[2]), float(med[3])],
                    factor_at_2m_p5_p50_p95=[float(x) for x in np.percentile(sc_mid, [5, 50, 95])])
        meta['sequences'][seq] = info
        print(seq, json.dumps(info), flush=True)
    json.dump(meta, open(out_root / 'scale_meta.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
