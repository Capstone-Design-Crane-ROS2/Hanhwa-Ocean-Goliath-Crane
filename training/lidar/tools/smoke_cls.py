import glob, sys, numpy as np, torch
sys.path.insert(0, '.')
import train_cls as T
d = {k: [] for k in ('x', 'n', 'y', 'r', 'src')}
for f in sorted(glob.glob('data/prep/real/train/*.npz'))[:10]:
    for w, y, r in T.clusters_of(f):
        pad = np.zeros((T.KEEP, 3), np.float16); pad[:len(w)] = w - np.r_[w[:, :2].mean(0), 0.0]
        d['x'].append(pad); d['n'].append(len(w)); d['y'].append(y); d['r'].append(r); d['src'].append('x')
d = {k: np.array(v) if k != 'x' else np.stack(v) for k, v in d.items()}
print('clusters', len(d['y']), np.bincount(d['y']))
x, g = T.sample(d, range(len(d['y'])), True); print(x.shape, g[:3])
m = T.PointNet(); m.train(); out = m(x, g); print(out.shape)
p = T.predict(m, d, 'cpu'); print(p.shape, T.macro_f1(d['y'], p.argmax(1)))
