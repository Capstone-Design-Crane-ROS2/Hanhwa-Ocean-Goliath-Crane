"""Pass 4: per-identity camera measurements + LiDAR cluster association (+ LiDAR-only extension), RTS smoothing."""
from common import *
import pickle
from scipy.optimize import linear_sum_assignment
from meas import det_measure
from smooth import rts

DT = 50_000_000

def cam_meas(dets, idx, H=1.70):
    M = []
    for i in idx:
        r = dets[i]
        if r['conf'] < 0.3: continue
        m = det_measure(r, H)
        if m is None: continue
        xy = rig_to_world_xy(m['xy'], r['t']); R = rig_to_world_cov(m['cov'], r['t'])
        if np.isfinite(m['face']): m['face'] = float(m['face'] + rig_pose(r['t'])[0])
        r['mw'] = m
        M.append((r['t'], 'cam', xy, R, i))
    return M

def interp_traj(grid, X, t):
    k = np.searchsorted(grid, t)
    if k <= 0: return X[0, :2], abs(t - grid[0])
    if k >= len(grid): return X[-1, :2], abs(t - grid[-1])
    a = (t - grid[k - 1]) / (grid[k] - grid[k - 1])
    return (1 - a) * X[k - 1, :2] + a * X[k, :2], 0

def smooth_meas(M, sa=0.9):
    ts = np.array([m[0] for m in M])
    g0 = (ts.min() // DT) * DT; g1 = -(-ts.max() // DT) * DT
    grid = np.arange(g0, g1 + 1, DT, dtype=np.int64)
    X, P, inl, Ms = rts([(m[0], m[2], m[3]) for m in M], grid, sa=sa)
    return grid, X, P

def person_like(cl):
    return 0.6 <= cl['zmax'] <= 2.15 and cl['n'] >= 3 and cl['diam'] <= 1.3

def main():
    dets = pickle.load(open(os.path.join(OUT, 'cache', 'dets.pkl'), 'rb'))
    C = pickle.load(open(os.path.join(OUT, 'cache', 'clusters.pkl'), 'rb'))
    TL = pickle.load(open(os.path.join(OUT, 'cache', 'tracklets.pkl'), 'rb'))
    lab = {int(k): v for k, v in json.load(open(os.path.join(OUT, 'cache', 'labels.json'))).items()}
    byk = {t['k']: t for t in TL}
    names = sorted(set(v for v in lab.values() if v != 'other'))
    P = {}
    for nm in names:
        idx = sorted(set(i for k, v in lab.items() if v == nm for i in byk[k]['dets']), key=lambda i: dets[i]['t'])
        # one detection per frame (duplicates from overlapping tracklets): keep highest conf
        best = {}
        for i in idx:
            f = (dets[i]['si'], dets[i]['fi'])
            if f not in best or dets[i]['conf'] > dets[best[f]]['conf']: best[f] = i
        idx = sorted(best.values(), key=lambda i: dets[i]['t'])
        M = cam_meas(dets, idx)
        ht = [dets[m[4]]['mw']['htop'] for m in M if np.isfinite(dets[m[4]]['mw']['htop'])]
        H = float(np.clip(np.percentile(ht, 70), 1.45, 1.95)) if len(ht) > 10 else 1.70
        M = cam_meas(dets, idx, H)  # truncated (near) people: shoulder/head plane from own height
        P[nm] = dict(H=H, cam=M, idx=idx)
        print(nm, 'cam meas', len(M), 'H', round(H, 2), flush=True)
    # preliminary camera-only trajectories, presence windows (camera seen within 1 s)
    for nm in names:
        M = P[nm]['cam']
        g, X, _ = smooth_meas(M, sa=1.2)
        P[nm]['g'] = g; P[nm]['X'] = X; P[nm]['tc'] = np.array([m[0] for m in M])
    # LiDAR association scan by scan
    claimed = set()
    for nm in names: P[nm]['lid'] = []
    for k, c in enumerate(C):
        tm = (c['t0'] + c['t1']) // 2
        cls = [(j, cl) for j, cl in enumerate(c['cl']) if person_like(cl)]
        act = []
        for nm in names:
            tc = P[nm]['tc']
            q = np.searchsorted(tc, tm)
            near = min([abs(tc[x] - tm) for x in (q - 1, q) if 0 <= x < len(tc)] + [10 ** 18])
            if near > 0.6e9: continue
            act.append(nm)
        if not act or not cls: continue
        cost = np.full((len(cls), len(act)), 1e6)
        for a, (j, cl) in enumerate(cls):
            for b, nm in enumerate(act):
                p, _ = interp_traj(P[nm]['g'], P[nm]['X'], cl['t'])
                d = np.linalg.norm(p - cl['xy'])
                rng = np.hypot(*p)
                gate = 0.6 + 0.04 * rng
                if d < gate: cost[a, b] = d
        ri, ci = linear_sum_assignment(cost)
        for a, b in zip(ri, ci):
            if cost[a, b] >= 1e5: continue
            j, cl = cls[a]
            # ambiguous: two identities near the same cluster -> skip
            if np.sum(cost[a] < 0.5) >= 2 and cl['diam'] > 0.7: continue
            s = 0.10 + 0.12 * max(cl['diam'] - 0.5, 0)
            P[act[b]]['lid'].append((cl['t'], 'lid', cl['xy'], np.eye(2) * s * s, (k, j)))
            claimed.add((k, j))
    # LiDAR-only extension beyond camera coverage (walk out of the frame / behind others)
    scans = [((c['t0'] + c['t1']) // 2, k) for k, c in enumerate(C)]
    st = np.array([s[0] for s in scans])
    def extend(nm, t_start, p, v, direction):
        out = []; lost = 0.0
        k0 = np.searchsorted(st, t_start)
        rng_k = range(k0, len(C)) if direction > 0 else range(k0 - 1, -1, -1)
        tl = t_start
        for k in rng_k:
            c = C[k]; tm = st[k]; dt = (tm - tl) * 1e-9
            pred = p + v * dt
            best = None; bd = 0.45 + 0.6 * abs(dt) * 0  # tight gate
            for j, cl in enumerate(c['cl']):
                if (k, j) in claimed or not person_like(cl) or cl['zmax'] < 0.9: continue
                d = np.linalg.norm(cl['xy'] - pred)
                if d < 0.5 + 0.3 * lost and (best is None or d < best[0]): best = (d, j, cl)
            if best is None:
                lost += 0.1
                if lost > 1.0: break
                continue
            d, j, cl = best
            # stop if a camera detection of the same identity exists again (handled elsewhere)
            vn = (cl['xy'] - p) / max(abs((cl['t'] - tl) * 1e-9), 0.05)
            v = 0.7 * v + 0.3 * vn * direction * np.sign(direction)
            if np.linalg.norm(v) > 2.5: v = v / np.linalg.norm(v) * 2.5
            p = cl['xy']; tl = cl['t']; lost = 0.0
            claimed.add((k, j)); out.append((cl['t'], 'lid', cl['xy'], np.eye(2) * 0.12 ** 2, (k, j)))
        return out
    for nm in names:
        M = sorted(P[nm]['cam'] + P[nm]['lid'], key=lambda m: m[0])
        g, X, _ = smooth_meas(M)
        tc = np.array([m[0] for m in M])
        # coverage gaps > 1.5 s and ends
        ends = [(tc[0], -1)] + [(tc[q], +1) for q in range(len(tc) - 1) if tc[q + 1] - tc[q] > 1.5e9] + \
               [(tc[q + 1], -1) for q in range(len(tc) - 1) if tc[q + 1] - tc[q] > 1.5e9] + [(tc[-1], +1)]
        ext = []
        for t, dr in ends:
            i = np.clip(np.searchsorted(g, t), 0, len(g) - 1)
            p = X[i, :2]; v = X[i, 2:] * dr
            e = extend(nm, t, p, v * dr, dr)
            # do not run into existing measurements of this identity
            if dr > 0:
                nxt = tc[tc > t + 1e8]; lim = nxt[0] if len(nxt) else 2 ** 62
                e = [m for m in e if m[0] < lim]
            else:
                prv = tc[tc < t - 1e8]; lim = prv[-1] if len(prv) else -1
                e = [m for m in e if m[0] > lim]
            ext += e
        P[nm]['ext'] = ext
        print(nm, 'lid', len(P[nm]['lid']), 'ext', len(ext), flush=True)
    pickle.dump(P, open(os.path.join(OUT, 'cache', 'fused.pkl'), 'wb'))

if __name__ == '__main__':
    main()
