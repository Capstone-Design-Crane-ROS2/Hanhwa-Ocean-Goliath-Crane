"""Summaries + BEV plots + crop sheets for raw tracks (debug)."""
from viz import *
import sys
dets = pickle.load(open(os.path.join(OUT, 'cache', 'dets.pkl'), 'rb'))
raw = pickle.load(open(os.path.join(OUT, 'cache', os.environ.get('RAW', 'raw_tracks.pkl')), 'rb'))
T0 = min(int(read_csv(os.path.join(p, 'timestamps_color.csv'))[0]['header_stamp_ns']) for d, b, p in SC[:1])
def best_det(tr):
    cams = [m[4] for m in tr['meas'] if m[1] == 'cam']
    best = None; bs = -1
    for i in cams:
        r = dets[i]; x1, y1, x2, y2 = r['box']
        if y2 > 712 or x1 < 3 or x2 > 1277: s = 0.3
        else: s = 1.0
        s *= r['conf'] * min((y2 - y1) / 300, 1.0)
        if s > bs: bs, best = s, i
    return best
def crop(i, w=90, h=180):
    r = dets[i]; img = imread(frame_path(r['si'], r['fi']))
    x1, y1, x2, y2 = [int(v) for v in r['box']]
    c = img[max(y1, 0):y2, max(x1, 0):x2]
    if c.size == 0: return np.zeros((h, w, 3), np.uint8)
    s = min(w / c.shape[1], h / c.shape[0]); c = cv2.resize(c, (max(int(c.shape[1] * s), 1), max(int(c.shape[0] * s), 1)))
    out = np.zeros((h, w, 3), np.uint8); out[:c.shape[0], :c.shape[1]] = c
    return out
rows = []
for tr in raw:
    ts = np.array([m[0] for m in tr['meas']])
    xy = np.array([m[2] for m in tr['meas']])
    tr['ts'] = ts; tr['xy'] = xy
    tr['t0'] = (ts.min() - T0) * 1e-9; tr['t1'] = (ts.max() - T0) * 1e-9
if __name__ == '__main__':
    sel = [tr for tr in raw if tr['ncam'] >= 5 or tr['nlid'] >= 15]
    print(len(raw), 'tracks,', len(sel), 'selected')
    for tr in sorted(sel, key=lambda t: t['t0']):
        print(f"{tr['id']:4d} {tr['t0']:7.1f}-{tr['t1']:7.1f} cam {tr['ncam']:4d} lid {tr['nlid']:4d} xy0 {tr['xy'][0].round(1)} xy1 {tr['xy'][-1].round(1)}")
    # crop sheets
    cs = [tr for tr in sorted(sel, key=lambda t: t['t0']) if tr['ncam'] >= 5]
    tiles = []
    for tr in cs:
        b = best_det(tr); c = crop(b)
        cv2.putText(c, str(tr['id']), (2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.putText(c, f"{tr['t0']:.0f}-{tr['t1']:.0f}", (2, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        tiles.append(c)
    per = 16 * 4
    for k in range(0, len(tiles), per):
        chunk = tiles[k:k + per]
        while len(chunk) % 16: chunk.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(chunk[r * 16:(r + 1) * 16]) for r in range(len(chunk) // 16)])
        imwrite(os.path.join(OUT, 'cache', f'sheet_{k // per}.jpg'), sheet)
