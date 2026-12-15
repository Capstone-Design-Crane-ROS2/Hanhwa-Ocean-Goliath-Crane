from chain_sheet import *
import sys
TL = pickle.load(open(os.path.join(OUT, 'cache', 'tracklets.pkl'), 'rb'))
byk = {t['k']: t for t in TL}
def strips(ks, name, n=10):
    rows = []
    for k in ks:
        t = byk[k]; pool = t['clean'] if len(t['clean']) >= n else t['dets']
        pick = [pool[int(j)] for j in np.linspace(0, len(pool) - 1, n)]
        tiles = []
        for i in pick:
            c = crop(i, 64, 128); cv2.putText(c, f"{(dets[i]['t']-T0)*1e-9:.0f}", (2, 124), 0, 0.35, (0, 255, 0), 1); tiles.append(c)
        r = np.hstack(tiles); cv2.putText(r, str(k), (2, 12), 0, 0.45, (0, 255, 255), 1); rows.append(r)
    # two columns
    half = (len(rows) + 1) // 2
    L = rows[:half]; R = rows[half:] + [np.zeros_like(rows[0])] * (half - len(rows[half:]))
    imwrite(os.path.join(OUT, 'cache', name), np.hstack([np.vstack(L), np.full((half * 128, 6, 3), 255, np.uint8), np.vstack(R)]))
if __name__ == '__main__':
    if sys.argv[1] == 'top':
        s = sorted(TL, key=lambda t: -len(t['dets']))
        a, b = int(sys.argv[2]), int(sys.argv[3])
        strips(sorted([t['k'] for t in s[a:b]]), sys.argv[4])
    else:
        strips([int(x) for x in sys.argv[2:]], sys.argv[1])
