from viz import *
import glob
st = np.load(os.path.join(OUT, 'cache', 'static.npy'))
tiles = []
for f in sorted(glob.glob(os.path.join(OUT, 'S0*.json'))):
    J = json.load(open(f, encoding='utf-8'))
    B, fm = bev_canvas(xr=(-4, 26), yr=(-16, 16), s=16)
    ii, jj = np.where(st)
    for i, j in zip(ii, jj):
        x = i * 0.2 - 46; y = j * 0.2 - 46; c = fm(x, y)
        if 0 <= c[0] < B.shape[1] and 0 <= c[1] < B.shape[0]: B[c[1], c[0]] = (70, 70, 70)
    for p in J['people']:
        k = int(p['id'][1:]); col = colour(k)
        S = p['samples']
        for a, b in zip(S[:-1], S[1:]):
            if b[0] - a[0] > 6e7: continue
            th = 1 if b[6] == 'interp' else 2
            cv2.line(B, fm(a[1], a[2]), fm(b[1], b[2]), col, th)
        cv2.putText(B, p['id'], fm(S[0][1], S[0][2]), 0, 0.4, col, 1)
        cv2.circle(B, fm(S[-1][1], S[-1][2]), 3, col, -1)
    cv2.putText(B, os.path.basename(f)[:3], (5, 20), 0, 0.7, (255, 255, 255), 2)
    tiles.append(B)
row = lambda L: np.hstack(L)
imwrite(os.path.join(OUT, 'cache', 'bev_all.jpg'), np.vstack([row(tiles[0:3]), row(tiles[3:6]), row(tiles[6:9])]))
