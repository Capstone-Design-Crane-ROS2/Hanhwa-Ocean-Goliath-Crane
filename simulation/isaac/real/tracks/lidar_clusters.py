"""Static-background removal + clustering of above-ground LiDAR points -> person candidates per scan."""
from common import *
import pickle
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.ndimage import binary_dilation

RES = 0.2; S = 46; N = int(2 * S / RES)

def static_mask(L):
    occ = np.zeros((9, N, N), np.int32); cnt = np.zeros(9, int)
    for s in L:
        w = s['xyz']; m = (w[:, 2] > 0.2) & (w[:, 2] < 2.2)
        q = rig_to_world_xy(w[m, :2].astype(float), (s['t0'] + s['t1']) // 2)
        q = q[(np.abs(q[:, 0]) < S - 0.1) & (np.abs(q[:, 1]) < S - 0.1)]
        g = np.zeros((N, N), bool); g[((q[:, 0] + S) / RES).astype(int), ((q[:, 1] + S) / RES).astype(int)] = True
        occ[s['si']] += g; cnt[s['si']] += 1
    f_all = occ.sum(0) / cnt.sum(); f08 = occ[7] / cnt[7]
    st = (f08 > 0.3) | (f_all > 0.5)
    # per-scenario static too (an object present for a whole scenario that never matches a person)
    st = binary_dilation(st, iterations=1)
    return st, occ / cnt[:, None, None]

def cluster_scan(s, st):
    w = s['xyz'].astype(np.float64); t = s['t']
    m = (w[:, 2] > 0.15) & (w[:, 2] < 2.15)
    ix = ((w[:, 0] + S) / RES).astype(int); iy = ((w[:, 1] + S) / RES).astype(int)
    m &= ~st[np.clip(ix, 0, N - 1), np.clip(iy, 0, N - 1)]
    m &= np.hypot(w[:, 0], w[:, 1]) > 0.8  # rig itself
    w = w[m]; t = t[m]
    out = []
    if len(w) < 3: return out
    tree = cKDTree(w[:, :2])
    pr = tree.query_pairs(0.32, output_type='ndarray')
    n = len(w)
    A = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(n, n))
    nc, lab = connected_components(A, directed=False)
    for c in range(nc):
        idx = np.where(lab == c)[0]
        if len(idx) < 3: continue
        P = w[idx]
        zmax = np.percentile(P[:, 2], 95) if len(idx) > 10 else P[:, 2].max()
        ext = np.ptp(P[:, :2], 0)
        if zmax < 0.55: continue
        c2 = np.median(P[:, :2], 0)
        r = np.linalg.norm(c2)
        cb = c2 + 0.08 * c2 / max(r, 1e-6)  # visible-surface bias -> body centre
        out.append(dict(xy=cb, n=len(idx), zmax=float(zmax), zmin=float(P[:, 2].min()), ext=ext, diam=float(np.hypot(*ext)),
                        t=int(t[idx].mean()), pts=P.astype(np.float32), ptt=t[idx]))
    return out

def main():
    L = pickle.load(open(os.path.join(OUT, 'cache', 'lidar.pkl'), 'rb'))
    st, occ = static_mask(L)
    np.save(os.path.join(OUT, 'cache', 'static.npy'), st)
    C = []
    for s in L:
        C.append(dict(si=s['si'], t0=s['t0'], t1=s['t1'], cl=cluster_scan(s, st)))
    pickle.dump(C, open(os.path.join(OUT, 'cache', 'clusters.pkl'), 'wb'))
    ncl = [len(c['cl']) for c in C]
    for si in range(9):
        print(si, np.mean([len(c['cl']) for c in C if c['si'] == si]))

if __name__ == '__main__':
    main()
