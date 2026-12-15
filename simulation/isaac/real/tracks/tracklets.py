"""Camera tracklets = BoT-SORT ids split at appearance changes / position jumps."""
from common import *
import pickle
from collections import defaultdict
from meas import det_measure
from link import split_points, bc

def iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1]); x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)

def main():
    dets = pickle.load(open(os.path.join(OUT, 'cache', 'dets.pkl'), 'rb'))
    byf = defaultdict(list)
    for i, r in enumerate(dets):
        byf[(r['si'], r['fi'])].append(i)
    for k, v in byf.items():
        for i in v:
            r = dets[i]
            r['maxiou'] = max([iou(r['box'], dets[j]['box']) for j in v if j != i] + [0.0])
    g = defaultdict(list)
    for i, r in enumerate(dets):
        if r['tid'] >= 0: g[r['tid']].append(i)
    TL = []
    for tid, v in g.items():
        v.sort(key=lambda i: dets[i]['t'])
        seq = [(dets[i]['t'], dets[i]['hist_u'], dets[i]['hist_l']) for i in v
               if dets[i]['hist_u'] is not None and dets[i]['hist_l'] is not None and dets[i]['box'][3] - dets[i]['box'][1] > 50 and dets[i]['maxiou'] < 0.2]
        pts = split_points(seq, W=10, thr=0.78)
        # position jumps (image space): bbox centre jump > 0.6 box heights within one frame step
        for a, b in zip(v[:-1], v[1:]):
            ra, rb = dets[a], dets[b]
            ha = ra['box'][3] - ra['box'][1]
            ca = np.array([(ra['box'][0] + ra['box'][2]) / 2, ra['box'][3]]); cb = np.array([(rb['box'][0] + rb['box'][2]) / 2, rb['box'][3]])
            dt = (rb['t'] - ra['t']) * 1e-9
            if np.linalg.norm(ca - cb) > 0.6 * ha + 200 * dt and dt < 0.5: pts.append(rb['t'])
        pts = sorted(set(pts))
        bounds = [-1] + pts + [2 ** 62]
        for a, b in zip(bounds[:-1], bounds[1:]):
            idx = [i for i in v if a <= dets[i]['t'] < b]
            if idx: TL.append(dict(tid=tid, dets=idx))
    TL.sort(key=lambda t: dets[t['dets'][0]]['t'])
    for k, t in enumerate(TL):
        t['k'] = k
        t['t0'] = dets[t['dets'][0]]['t']; t['t1'] = dets[t['dets'][-1]]['t']
        cl = [i for i in t['dets'] if dets[i]['hist_u'] is not None and dets[i]['hist_l'] is not None and dets[i]['maxiou'] < 0.2 and dets[i]['box'][3] - dets[i]['box'][1] > 50]
        t['clean'] = cl
        t['app_u'] = np.mean([dets[i]['hist_u'] for i in cl], 0) if cl else None
        t['app_l'] = np.mean([dets[i]['hist_l'] for i in cl], 0) if cl else None
        t['si'] = dets[t['dets'][0]]['si']
    pickle.dump(TL, open(os.path.join(OUT, 'cache', 'tracklets.pkl'), 'wb'))
    n = np.array([len(t['dets']) for t in TL])
    print('tracklets', len(TL), 'len hist', np.histogram(n, [0, 5, 10, 22, 50, 100, 500, 5000])[0], 'dets', n.sum())

if __name__ == '__main__':
    main()
