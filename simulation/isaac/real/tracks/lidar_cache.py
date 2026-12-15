"""Cache above-ground LiDAR points (world frame) for every scan of the recording."""
from common import *
import pickle, time
from concurrent.futures import ThreadPoolExecutor

def load(args):
    p, r = args
    a = read_pcd(os.path.join(p, r['file'].replace('/', os.sep)))
    P = np.stack([a['x'], a['y'], a['z']], 1).astype(np.float64)
    valid = np.linalg.norm(P, axis=1) > 0.3
    w = lidar_to_world(P[valid])
    t = a['offset_time'][valid].astype(np.int64) + int(r['scan_start_ns'])
    rxy = np.hypot(w[:, 0], w[:, 1])
    m = (w[:, 2] > 0.12) & (w[:, 2] < 2.6) & (rxy < 45)
    # also keep a light ground sample count per azimuth for coverage map
    return dict(t0=int(r['scan_start_ns']), t1=int(r['last_point_ns']), xyz=w[m].astype(np.float32), t=t[m], inten=a['intensity'][valid][m].astype(np.uint8), nvalid=int(valid.sum()))

def main():
    out = []
    t0 = time.time()
    for si, (d, b, p) in enumerate(scenarios()):
        ls = read_csv(os.path.join(p, 'timestamps_lidar.csv'))
        with ThreadPoolExecutor(8) as ex:
            res = list(ex.map(load, [(p, r) for r in ls]))
        for r in res: r['si'] = si
        out += res
        print(si, len(ls), f'{time.time()-t0:.0f}s', flush=True)
    pickle.dump(out, open(os.path.join(OUT, 'cache', 'lidar.pkl'), 'wb'))

if __name__ == '__main__':
    main()
