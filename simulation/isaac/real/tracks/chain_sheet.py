"""Contact sheets of chains (3 crops each) for manual identity review."""
from viz import *
import sys
dets = pickle.load(open(os.path.join(OUT, 'cache', 'dets.pkl'), 'rb'))
T0 = int(read_csv(os.path.join(SC[0][2], 'timestamps_color.csv'))[0]['header_stamp_ns'])
def crop(i, w=60, h=120):
    r = dets[i]; img = imread(frame_path(r['si'], r['fi']))
    x1, y1, x2, y2 = [int(v) for v in r['box']]
    c = img[max(y1, 0):y2, max(x1, 0):x2]
    out = np.zeros((h, w, 3), np.uint8)
    if c.size == 0: return out
    s = min(w / c.shape[1], h / c.shape[0]); c = cv2.resize(c, (max(int(c.shape[1] * s), 1), max(int(c.shape[0] * s), 1)))
    out[:c.shape[0], :c.shape[1]] = c
    return out
def chain_tile(label, meas, sub='', n=3):
    cams = [m for m in meas if m[1] == 'cam']
    good = [m for m in cams if dets[m[4]]['conf'] > 0.5 and dets[m[4]]['box'][3] < 712 and dets[m[4]]['box'][3] - dets[m[4]]['box'][1] > 50] or cams
    ts = [m[0] for m in meas]
    if good:
        pick = [good[int(k)] for k in np.linspace(0, len(good) - 1, n)]
        tiles = [crop(m[4]) for m in pick]
    else:
        tiles = [np.zeros((120, 60, 3), np.uint8) for _ in range(n)]
    t = np.hstack(tiles); t = np.vstack([t, np.zeros((26, t.shape[1], 3), np.uint8)])
    cv2.putText(t, str(label), (2, 133), 0, 0.42, (0, 255, 255), 1)
    cv2.putText(t, f"{(min(ts)-T0)*1e-9:.0f}-{(max(ts)-T0)*1e-9:.0f}{sub}", (2, 144), 0, 0.36, (0, 255, 0), 1)
    return t
def sheets(tiles, name, per_row=10, rows=8):
    per = per_row * rows
    for k in range(0, len(tiles), per):
        ch = tiles[k:k + per]
        while len(ch) % per_row: ch.append(np.zeros_like(tiles[0]))
        sh = np.vstack([np.hstack(ch[r * per_row:(r + 1) * per_row]) for r in range(len(ch) // per_row)])
        imwrite(os.path.join(OUT, 'cache', f'{name}_{k // per}.jpg'), sh)
if __name__ == '__main__':
    d = pickle.load(open(os.path.join(OUT, 'cache', 'chains.pkl'), 'rb')); T = d['tracks']
    chs = []
    for ci, ch in enumerate(d['chains']):
        M = [m for i in ch for m in T[i]['meas']]
        nc = sum(1 for m in M if m[1] == 'cam')
        chs.append((nc, ci, M))
    chs.sort(key=lambda x: -x[0])
    tiles = [chain_tile(ci, M, f' n{nc}') for nc, ci, M in chs[:80]]
    sheets(tiles, 'chains_top')
