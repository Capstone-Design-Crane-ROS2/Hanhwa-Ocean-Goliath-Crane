from lidar_clusters import *

def comps(xy, r):
    n = len(xy)
    if n == 0: return 0, np.zeros(0, int)
    pr = cKDTree(xy).query_pairs(r, output_type='ndarray')
    A = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(n, n))
    return connected_components(A, directed=False)

def make(P, t):
    zmax = np.percentile(P[:, 2], 95) if len(P) > 10 else P[:, 2].max()
    ext = np.ptp(P[:, :2], 0)
    # centre: median of upper-body points (less affected by arms/legs)
    up = P[P[:, 2] > 0.5 * zmax]
    c2 = np.median((up if len(up) >= 3 else P)[:, :2], 0)
    r = np.linalg.norm(c2)
    cb = c2 + 0.08 * c2 / max(r, 1e-6)
    return dict(xy=cb, n=len(P), zmax=float(zmax), zmin=float(P[:, 2].min()), ext=ext, diam=float(np.hypot(*ext)), t=int(t.mean()), pts=P.astype(np.float32), ptt=t)

def cluster_scan2(s, st):
    w = s['xyz'].astype(np.float64); t = s['t']
    m = (w[:, 2] > 0.15) & (w[:, 2] < 2.15)
    tm = (s['t0'] + s['t1']) // 2
    q = rig_to_world_xy(w[:, :2], tm)
    ix = ((q[:, 0] + S) / RES).astype(int); iy = ((q[:, 1] + S) / RES).astype(int)
    m &= ~st[np.clip(ix, 0, N - 1), np.clip(iy, 0, N - 1)]
    m &= np.hypot(w[:, 0], w[:, 1]) > 0.8
    w = w[m]; t = t[m]
    out = []
    if len(w) < 3: return out
    nc, lab = comps(w[:, :2], 0.25)
    for c in range(nc):
        idx = np.where(lab == c)[0]
        if len(idx) < 3: continue
        P = w[idx]; T = t[idx]
        zmax = np.percentile(P[:, 2], 95) if len(idx) > 10 else P[:, 2].max()
        if zmax < 0.55: continue
        diam = np.hypot(*np.ptp(P[:, :2], 0))
        parts = [np.arange(len(P))]
        if diam > 0.75 and len(P) >= 20:
            top = np.where(P[:, 2] > zmax - 0.45)[0]
            k, l2 = comps(P[top, :2], 0.16)
            cents = [P[top[l2 == q], :2].mean(0) for q in range(k) if np.sum(l2 == q) >= 5]
            if len(cents) >= 2:
                cents = np.array(cents)
                # merge centres closer than 0.35 m
                keep = []
                for cc in cents:
                    if all(np.linalg.norm(cc - kk) > 0.35 for kk in keep): keep.append(cc)
                if len(keep) >= 2:
                    keep = np.array(keep)
                    a = np.argmin(((P[:, None, :2] - keep[None]) ** 2).sum(-1), 1)
                    parts = [np.where(a == q)[0] for q in range(len(keep))]
        for pi in parts:
            if len(pi) < 3: continue
            cl = make(P[pi], T[pi])
            if cl['zmax'] < 0.55: continue
            cl['xy_rig'] = cl['xy']; cl['xy'] = rig_to_world_xy(cl['xy_rig'], cl['t'])
            out.append(cl)
    return out

def main():
    L = pickle.load(open(os.path.join(OUT, 'cache', 'lidar.pkl'), 'rb'))
    st, _ = static_mask(L)
    np.save(os.path.join(OUT, 'cache', 'static.npy'), st)
    # scans disturbed by rig vibration (ground rises above 0.15 m): drop them
    low = []
    for s in L:
        w = s['xyz']; r = np.hypot(w[:, 0], w[:, 1])
        low.append(int(np.sum((r > 4) & (r < 12) & (w[:, 2] < 0.6))))
    low = np.array(low); from scipy.ndimage import median_filter
    med = median_filter(low, size=31, mode='nearest')
    bad = low > np.maximum(3 * med, med + 150)
    print('disturbed scans dropped:', int(bad.sum()))
    Cc = [dict(si=s['si'], t0=s['t0'], t1=s['t1'], cl=[] if b else cluster_scan2(s, st), disturbed=bool(b)) for s, b in zip(L, bad)]
    pickle.dump(Cc, open(os.path.join(OUT, 'cache', 'clusters.pkl'), 'wb'))
    cl = [k for c in Cc if c['si'] == 4 for k in c['cl'] if 4 < np.linalg.norm(k['xy']) < 7 and abs(k['xy'][1]) < 3]
    print(len(cl), 'diam', np.percentile([k['diam'] for k in cl], [5, 50, 95]), 'zmax', np.percentile([k['zmax'] for k in cl], [5, 50, 95]))

if __name__ == '__main__':
    main()
