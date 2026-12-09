"""Score a live run against the LiDAR reference with the same simple metric for live and offline front ends:
interpolate LiDAR at the camera times, fit a 2D rotation+translation (no scale), report RMSE and path ratio.
usage: python compare_live.py LIVE_TRAJ.csv LIDAR.csv [OFFLINE_SLAM_TRAJECTORIES.csv SESSION]"""
import csv, sys
import numpy as np

def load(p, kt='t', kx='x', ky='y'):
    r = list(csv.DictReader(open(p, encoding='utf-8-sig')))
    return np.array([[float(x[kt]), float(x[kx]), float(x[ky])] for x in r])

def score(cam, lid):
    t = cam[:, 0]
    ok = (t >= lid[0, 0]) & (t <= lid[-1, 0])
    c = cam[ok, 1:]
    l = np.column_stack([np.interp(t[ok], lid[:, 0], lid[:, i]) for i in (1, 2)])
    mc, ml = c.mean(0), l.mean(0)
    u, _, vt = np.linalg.svd((c - mc).T @ (l - ml))
    r = (u @ vt).T
    if np.linalg.det(r) < 0:
        vt[-1] *= -1
        r = (u @ vt).T
    e = (c - mc) @ r.T + ml - l
    plen = lambda p: np.sum(np.hypot(*np.diff(p, axis=0).T))
    return np.sqrt((e ** 2).sum(1).mean()), plen(c) / plen(l), ok.sum()

lid = load(sys.argv[2])
ate, ratio, n = score(load(sys.argv[1]), lid)
print(f'live    : ATE {100 * ate:.1f} cm, path ratio {ratio:.3f}, {n} frames')
if len(sys.argv) > 4:
    rows = [r for r in csv.DictReader(open(sys.argv[3], encoding='utf-8-sig')) if r['session'] == sys.argv[4]]
    off = np.array([[float(r['timestamp']), float(r['raw_x_m']), float(r['raw_y_m'])] for r in rows])
    ate, ratio, n = score(off, lid)
    print(f'offline : ATE {100 * ate:.1f} cm, path ratio {ratio:.3f}, {n} frames (front end, same metric)')
