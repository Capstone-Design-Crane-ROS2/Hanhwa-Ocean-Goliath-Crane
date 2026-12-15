from chain_sheet import *
import sys
from collections import defaultdict
g = defaultdict(list)
for i, r in enumerate(dets): g[r['tid']].append(i)
rows = []
for tid in [int(a) for a in sys.argv[2:]]:
    v = g[tid]; pick = [v[int(k)] for k in np.linspace(0, len(v) - 1, 20)]
    tiles = []
    for i in pick:
        c = crop(i, 54, 108); cv2.putText(c, f"{(dets[i]['t']-T0)*1e-9:.0f}", (2, 104), 0, 0.35, (0, 255, 0), 1); tiles.append(c)
    r = np.hstack(tiles); cv2.putText(r, str(tid), (2, 12), 0, 0.45, (0, 255, 255), 1); rows.append(r)
imwrite(os.path.join(OUT, 'cache', sys.argv[1]), np.vstack(rows))
