"""Generate per-frame metric depth with Depth Anything 3 (DA3METRIC-LARGE), one image at a time.

Run with the separate DA3 environment (it does not import this package):
  C:/Users/17664/envs/da3/Scripts/python.exe gen_da3_depth.py --sequence-dir <seq> --out-dir <da3_root>/<seq> --fx .. --fy ..

Settings kept identical to the earlier OpenLORIS runs:
  * each frame independently (no multi-view), process_res=504, no calibration / filtering / smoothing
  * metric_depth = focal * net_output / 300 (official DA3METRIC-LARGE rule); see --focal-at below
  * output <out-dir>/color/<stamp>.npy, float16 metres, file stem = colour image stem
Resumable: existing outputs are skipped.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from depth_anything_3.api import DepthAnything3


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sequence-dir', required=True, help='folder with color.txt and color/')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--fx', type=float, required=True)
    ap.add_argument('--fy', type=float, required=True)
    ap.add_argument('--model', default='depth-anything/DA3METRIC-LARGE')
    ap.add_argument('--process-res', type=int, default=504)
    ap.add_argument('--focal-at', choices=['input', 'processed'], default='processed',
                    help='focal for the metric rule: of the input image, or rescaled to the processed size')
    ap.add_argument('--out-scale', type=float, default=1.0, help='output size relative to the input image')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--every', type=int, default=1)
    args = ap.parse_args(argv)

    seq = Path(args.sequence_dir)
    files = [ln.split()[1] for ln in open(seq / 'color.txt') if ln.strip() and not ln.startswith('#')]
    files = files[:: args.every]
    if args.limit:
        files = files[: args.limit]
    out = Path(args.out_dir) / 'color'
    out.mkdir(parents=True, exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = DepthAnything3.from_pretrained(args.model).to(dev).eval()
    focal_in = 0.5 * (args.fx + args.fy)
    t0, done = time.time(), 0
    for i, rel in enumerate(files):
        dst = out / (Path(rel).stem + '.npy')
        if dst.exists():
            continue
        img = cv2.cvtColor(cv2.imread(str(seq / rel)), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        with torch.inference_mode():
            pred = model.inference([img], process_res=args.process_res)
        d = np.asarray(pred.depth[0], dtype=np.float32)
        ph, pw = d.shape
        # 'processed': intrinsics rescaled to the network input size (each axis separately); this reproduces
        # the earlier OpenLORIS DA3 depth (checked 2026-11-16 on office1-1: ratio 1.000 vs 1.70 for 'input').
        focal = focal_in if args.focal_at == 'input' else 0.5 * (args.fx * pw / w + args.fy * ph / h)
        d = d * focal / 300.0
        oh, ow = int(round(h * args.out_scale)), int(round(w * args.out_scale))
        d = cv2.resize(d, (ow, oh), interpolation=cv2.INTER_LINEAR)
        np.save(dst, d.astype(np.float16))
        done += 1
        if done % 100 == 0 or i == len(files) - 1:
            print(f'{seq.name} {i + 1}/{len(files)} {time.time() - t0:.0f}s proc={pw}x{ph}', flush=True)
    meta = dict(model=args.model, process_res=args.process_res, focal_at=args.focal_at, fx=args.fx, fy=args.fy,
                out_scale=args.out_scale, frames=len(files), rule='metric = focal * net / 300')
    json.dump(meta, open(Path(args.out_dir) / 'da3_meta.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
