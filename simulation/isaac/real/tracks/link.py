"""Pass 3: split raw tracks at appearance changes, filter clutter, auto-link fragments into chains."""
from common import *
import pickle
from meas import det_measure

def bc(p, q): return float(np.sum(np.sqrt(p * q)))

def load():
    dets = pickle.load(open(os.path.join(OUT, 'cache', 'dets.pkl'), 'rb'))
    C = pickle.load(open(os.path.join(OUT, 'cache', 'clusters.pkl'), 'rb'))
    raw = pickle.load(open(os.path.join(OUT, 'cache', 'raw_tracks.pkl'), 'rb'))
    return dets, C, raw

def clean_seq(tr, dets):
    out = []
    for m in tr['meas']:
        if m[1] != 'cam': continue
        r = dets[m[4]]
        if r['hist_u'] is None or r['hist_l'] is None: continue
        if r['box'][3] - r['box'][1] < 60 or r['conf'] < 0.4: continue
        out.append((m[0], r['hist_u'], r['hist_l']))
    return out

def split_points(seq, W=12, thr=0.80):
    if len(seq) < 2 * W + 2: return []
    U = np.array([s[1] for s in seq]); L = np.array([s[2] for s in seq])
    cu = np.cumsum(np.vstack([np.zeros((1, U.shape[1])), U]), 0); cl = np.cumsum(np.vstack([np.zeros((1, L.shape[1])), L]), 0)
    sc = np.ones(len(seq))
    for k in range(W, len(seq) - W):
        a_u = (cu[k] - cu[k - W]) / W; b_u = (cu[k + W] - cu[k]) / W
        a_l = (cl[k] - cl[k - W]) / W; b_l = (cl[k + W] - cl[k]) / W
        sc[k] = 0.5 * (bc(a_u, b_u) + bc(a_l, b_l))
    pts = []
    k = W
    while k < len(seq) - W:
        if sc[k] < thr:
            j = k
            while j < len(seq) - W and sc[j] < thr: j += 1
            m = k + int(np.argmin(sc[k:j]))
            pts.append(seq[m][0]); k = j + W
        else: k += 1
    return pts

def split_tracks(raw, dets):
    out = []
    for tr in raw:
        pts = split_points(clean_seq(tr, dets))
        bounds = [-1] + pts + [2 ** 62]
        for a, b in zip(bounds[:-1], bounds[1:]):
            M = [m for m in tr['meas'] if a <= m[0] < b]
            if len(M) >= 4: out.append(dict(meas=M))
    for i, t in enumerate(out): t['id'] = i + 1
    return out

def stats(tr, dets, C):
    M = tr['meas']
    ts = np.array([m[0] for m in M]); xy = np.array([m[2] for m in M]); k = np.array([m[1] for m in M])
    tr['ts'] = ts; tr['xy'] = xy; tr['kind'] = k
    tr['t0'], tr['t1'] = ts.min(), ts.max()
    tr['ncam'] = int((k == 'cam').sum()); tr['nlid'] = int((k == 'lid').sum())
    zl = [C[m[4][0]]['cl'][m[4][1]]['zmax'] for m in M if m[1] == 'lid']
    tr['zmed'] = float(np.median(zl)) if zl else np.nan
    seq = clean_seq(tr, dets)
    tr['seq_n'] = len(seq)
    tr['app_u'] = np.mean([s[1] for s in seq], 0) if seq else None
    tr['app_l'] = np.mean([s[2] for s in seq], 0) if seq else None
    tr['app_u0'] = np.mean([s[1] for s in seq[:15]], 0) if seq else None
    tr['app_l0'] = np.mean([s[2] for s in seq[:15]], 0) if seq else None
    tr['app_u1'] = np.mean([s[1] for s in seq[-15:]], 0) if seq else None
    tr['app_l1'] = np.mean([s[2] for s in seq[-15:]], 0) if seq else None
    tr['rng'] = float(np.median(np.hypot(*xy.T)))
    tr['path'] = float(np.sum(np.linalg.norm(np.diff(xy[np.argsort(ts)][::5], axis=0), axis=1))) if len(xy) > 5 else 0.0
    # fraction of lidar-only measurements that fall well inside the camera view
    inview = []
    for m in M:
        if m[1] != 'lid': continue
        pr = world_to_rig_xy(m[2], m[0])
        uv, z = project_world(np.array([[pr[0], pr[1], 0.1], [pr[0], pr[1], 1.6]]))
        inview.append(bool((z > 0).all() and (uv[:, 0] > 30).all() and (uv[:, 0] < 1250).all() and (uv[:, 1] > 0).all() and (uv[:, 1] < 700).all()))
    tr['inview'] = float(np.mean(inview)) if inview else 0.0
    return tr

def keep(tr):
    dur = (tr['t1'] - tr['t0']) * 1e-9
    if tr['ncam'] >= 8: return True
    if tr['ncam'] >= 3 and tr['nlid'] >= 10: return True
    # lidar-only
    if tr['nlid'] >= 20 and dur >= 2.0 and 1.0 <= tr['zmed'] <= 2.0 and tr['rng'] <= 25 and tr['inview'] < 0.3: return True
    return False

def app_sim(a, b):
    if a['app_u1'] is None or b['app_u0'] is None: return np.nan
    return 0.5 * (bc(a['app_u1'], b['app_u0']) + bc(a['app_l1'], b['app_l0']))

def end_state(tr, end=True):
    o = np.argsort(tr['ts'])
    idx = o[-8:] if end else o[:8]
    return np.median(tr['xy'][idx], 0)

def link(T):
    T = sorted(T, key=lambda t: t['t0'])
    cands = []
    for a in T:
        ea = end_state(a, True)
        for b in T:
            if b is a: continue
            gap = (b['t0'] - a['t1']) * 1e-9
            if gap < -0.3 or gap > 3.0: continue
            d = np.linalg.norm(end_state(b, False) - ea)
            if d > 0.7 + 1.5 * max(gap, 0): continue
            s = app_sim(a, b)
            if np.isfinite(s) and s < 0.82: continue
            cost = d + 0.3 * max(gap, 0) + (2 * (1 - s) if np.isfinite(s) else 0.5)
            cands.append((cost, a['id'], b['id']))
    cands.sort()
    nxt = {}; prv = {}
    for c, a, b in cands:
        if a in nxt or b in prv: continue
        # ambiguity check: another candidate for same a or b with similar cost
        alts = [x for x in cands if (x[1] == a or x[2] == b) and x != (c, a, b) and x[1] not in nxt and x[2] not in prv]
        if alts and min(x[0] for x in alts) < c + 0.25: continue
        nxt[a] = b; prv[b] = a
    byid = {t['id']: t for t in T}
    chains = []
    for t in T:
        if t['id'] in prv: continue
        ch = [t['id']]
        while ch[-1] in nxt: ch.append(nxt[ch[-1]])
        chains.append(ch)
    return chains, byid

def main():
    dets, C, raw = load()
    T = split_tracks(raw, dets)
    T = [stats(t, dets, C) for t in T]
    print('split tracks', len(T))
    T = [t for t in T if keep(t)]
    print('kept', len(T))
    chains, byid = link(T)
    print('chains', len(chains))
    pickle.dump(dict(tracks=byid, chains=chains), open(os.path.join(OUT, 'cache', 'chains.pkl'), 'wb'))

if __name__ == '__main__':
    main()
