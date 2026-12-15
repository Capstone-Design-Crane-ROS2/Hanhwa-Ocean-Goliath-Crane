from inspect_tracks import *
import sys
ids = [int(a) for a in sys.argv[2:]]
rowsimg = []
for tid in ids:
    tr = [t for t in raw if t['id'] == tid][0]
    cams = [m for m in tr['meas'] if m[1] == 'cam']
    pick = [cams[int(k)] for k in np.linspace(0, len(cams) - 1, 16)]
    tiles = []
    for m in pick:
        c = crop(m[4], 70, 140); cv2.putText(c, f"{(m[0]-T0)*1e-9:.0f}", (2, 135), 0, 0.4, (0, 255, 0), 1); tiles.append(c)
    r = np.hstack(tiles); cv2.putText(r, str(tid), (2, 14), 0, 0.5, (0, 255, 255), 1); rowsimg.append(r)
imwrite(os.path.join(OUT, 'cache', sys.argv[1]), np.vstack(rowsimg))
