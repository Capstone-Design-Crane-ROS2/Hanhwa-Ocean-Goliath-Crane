"""Constrained identity assignment of tracklets (no two time-overlapping tracklets share an identity)."""
from chain_sheet import *
import sys
TL = pickle.load(open(os.path.join(OUT, 'cache', 'tracklets.pkl'), 'rb'))
ID = pickle.load(open(os.path.join(OUT, 'cache', 'ident.pkl'), 'rb'))
names = ID['names']; res = ID['res']
PROTO = json.load(open(os.path.join(OUT, 'proto.json')))
OVR = json.load(open(os.path.join(OUT, 'overrides.json'))) if os.path.exists(os.path.join(OUT, 'overrides.json')) else {}
byk = {t['k']: t for t in TL}
frames_of = {t['k']: set((dets[i]['si'], dets[i]['fi']) for i in t['dets']) for t in TL}
fpos = {}
def overlap(a, b):
    if byk[a]['t1'] < byk[b]['t0'] or byk[b]['t1'] < byk[a]['t0']: return False
    sh = frames_of[a] & frames_of[b]
    if len(sh) < 2: return False
    # simultaneous: allow duplicates of the same person (same place)
    da = {(dets[i]['si'], dets[i]['fi']): i for i in byk[a]['dets']}; db = {(dets[i]['si'], dets[i]['fi']): i for i in byk[b]['dets']}
    dd = []
    for f in list(sh)[:20]:
        pa, pb = _pos(da[f]), _pos(db[f])
        if pa is not None and pb is not None: dd.append(np.linalg.norm(pa[0] - pb[0]))
    if dd and np.median(dd) < 0.6 and len(sh) < 0.5 * min(len(da), len(db)) + 10: return False
    return True
from meas import det_measure
def _pos(i):
    m = det_measure(dets[i])
    if m is None: return None
    return rig_to_world_xy(m['xy'], dets[i]['t']), m['rng']
for t in TL:
    P = [(dets[i]['t'], _pos(i)) for i in t['dets']]
    P = [(tt, p) for tt, p in P if p is not None]
    if P:
        t['p0'] = np.median([p[0] for _, p in P[:6]], 0); t['p1'] = np.median([p[0] for _, p in P[-6:]], 0)
        t['r0'] = P[0][1][1]; t['r1'] = P[-1][1][1]
    else:
        t['p0'] = t['p1'] = None
def feasible(k, nm, lab):
    a = byk[k]
    if a['p0'] is None: return True
    prev = [j for j in lab if lab[j] == nm and byk[j]['t1'] <= a['t0'] and byk[j]['p1'] is not None]
    nxt = [j for j in lab if lab[j] == nm and byk[j]['t0'] >= a['t1'] and byk[j]['p0'] is not None]
    if prev:
        j = max(prev, key=lambda j: byk[j]['t1']); gap = (a['t0'] - byk[j]['t1']) * 1e-9
        if gap < 15 and np.linalg.norm(a['p0'] - byk[j]['p1']) > 1.0 + 2.5 * gap + 0.08 * (a['r0'] + byk[j]['r1']): return False
    if nxt:
        j = min(nxt, key=lambda j: byk[j]['t0']); gap = (byk[j]['t0'] - a['t1']) * 1e-9
        if gap < 15 and np.linalg.norm(a['p1'] - byk[j]['p0']) > 1.0 + 2.5 * gap + 0.08 * (a['r1'] + byk[j]['r0']): return False
    return True
def run(minn=5):
    lab = {}
    fixed = {}
    for nm, ks in PROTO.items():
        for k in ks: fixed[k] = nm
    for k, nm in OVR.items(): fixed[int(k)] = nm
    order = sorted([t['k'] for t in TL if len(t['dets']) >= minn or t['k'] in fixed], key=lambda k: (k not in fixed, -res[k]['n']))
    for k in order:
        if k in fixed:
            lab[k] = fixed[k]; continue
        s = res[k]['score']
        for c in np.argsort(-s):
            nm = names[c]
            if s[c] < -60: lab[k] = 'other'; break
            if any(lab.get(j) == nm and overlap(k, j) for j in lab): continue
            if not feasible(k, nm, lab): continue
            if not nm.startswith('X') and byk[k]['p0'] is not None and min(np.hypot(*byk[k]['p0']), np.hypot(*byk[k]['p1'])) > 14.5: continue
            if nm.startswith('X') and byk[k]['p0'] is not None and min(np.hypot(*byk[k]['p0']), np.hypot(*byk[k]['p1'])) < 11: continue
            lab[k] = nm; break
        else: lab[k] = 'other'
    return lab
if __name__ == '__main__':
    lab = run()
    json.dump({str(k): v for k, v in lab.items()}, open(os.path.join(OUT, 'cache', 'labels.json'), 'w'))
    from collections import Counter
    print(Counter(lab.values()))
    # per-identity sheets
    for nm in names + ['other']:
        ks = sorted([k for k, v in lab.items() if v == nm], key=lambda k: byk[k]['t0'])
        tiles = []
        for k in ks:
            t = byk[k]; pool = t['clean'] if len(t['clean']) >= 1 else t['dets']
            i = pool[len(pool) // 2]
            c = crop(i, 60, 120); c = np.vstack([c, np.zeros((22, 60, 3), np.uint8)])
            cv2.putText(c, f"{k}", (1, 131), 0, 0.38, (0, 255, 255), 1)
            cv2.putText(c, f"{(t['t0']-T0)*1e-9:.0f}", (1, 141), 0, 0.33, (0, 255, 0), 1)
            tiles.append(c)
        if not tiles: continue
        per_row = 24
        while len(tiles) % per_row: tiles.append(np.zeros_like(tiles[0]))
        sh = np.vstack([np.hstack(tiles[r * per_row:(r + 1) * per_row]) for r in range(len(tiles) // per_row)])
        imwrite(os.path.join(OUT, 'cache', f'id_{nm}.jpg'), sh)
