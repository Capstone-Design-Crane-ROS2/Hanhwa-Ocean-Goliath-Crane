import numpy as np, sys, os
__file__=os.path.abspath('view_warp.py'); exec(open('view_warp.py',encoding='utf-8').read().split('if __name__')[0])
from PIL import Image, ImageFilter
def white(img):
    a = np.asarray(img).astype(float); g = a.mean(-1)
    bg = np.asarray(Image.fromarray(g.astype(np.uint8)).filter(ImageFilter.MedianFilter(15))).astype(float)
    return ((g - bg) > 28) & (a.max(-1) - a.min(-1) < 40)
ws = white(Image.open('../site/plate_s08.png')).astype(np.uint8) * 255
e = Image.open(sys.argv[1] if len(sys.argv) > 1 else '../site/s01_early_median.png')
we = white(e); we_d = np.asarray(Image.fromarray(we.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(7))) > 0
src = np.repeat(ws[..., None], 3, -1)
def sc(y, dx, dy):
    w, ok = warp(src, y, dx, dy); m = w[..., 0] > 0
    return (m & we_d).sum() / max(m.sum(), 1) * min(1, m.sum() / max(we.sum(), 1)), m.sum()
best = []
for y in np.arange(-50, 51, 2.0):
    for dx in np.arange(-4, 4.1, 0.5):
        for dy in np.arange(-4, 4.1, 0.5):
            s, n = sc(y, dx, dy); best.append((s, y, dx, dy, n))
best.sort(reverse=True); print("coarse", [tuple(round(float(v), 3) for v in b) for b in best[:5]])
_, y0, x0, z0, _ = best[0]; fine = []
for y in np.arange(y0 - 2, y0 + 2.01, 0.25):
    for dx in np.arange(x0 - 0.5, x0 + 0.51, 0.1):
        for dy in np.arange(z0 - 0.5, z0 + 0.51, 0.1):
            s, n = sc(y, dx, dy); fine.append((s, y, dx, dy, n))
fine.sort(reverse=True); print("fine", [tuple(round(float(v), 3) for v in b) for b in fine[:3]])
