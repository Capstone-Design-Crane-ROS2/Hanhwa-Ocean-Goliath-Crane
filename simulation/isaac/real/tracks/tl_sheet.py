from chain_sheet import *
import sys
TL = pickle.load(open(os.path.join(OUT, 'cache', 'tracklets.pkl'), 'rb'))
minn = int(sys.argv[1]) if len(sys.argv) > 1 else 10
sel = [t for t in TL if len(t['dets']) >= minn]
tiles = []
for t in sel:
    pool = t['clean'] if len(t['clean']) >= 3 else t['dets']
    pick = [pool[int(k)] for k in np.linspace(0, len(pool) - 1, 3)]
    im = np.hstack([crop(i) for i in pick]); im = np.vstack([im, np.zeros((26, im.shape[1], 3), np.uint8)])
    cv2.putText(im, f"{t['k']}", (2, 133), 0, 0.45, (0, 255, 255), 1)
    cv2.putText(im, f"{(t['t0']-T0)*1e-9:.0f}-{(t['t1']-T0)*1e-9:.0f} n{len(t['dets'])}", (2, 144), 0, 0.36, (0, 255, 0), 1)
    tiles.append(im)
sheets(tiles, 'tl')
print(len(sel))
