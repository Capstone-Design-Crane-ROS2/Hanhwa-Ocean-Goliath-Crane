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

import sys
y0,x0,z0=-0.39,0.79,-2.04
fine=[]
for y in np.arange(y0-2,y0+2.01,0.5):
    for dx in np.arange(x0-0.4,x0+0.41,0.1):
        for dy in np.arange(z0-0.4,z0+0.41,0.1):
            s_,n=sc(y,dx,dy); fine.append((s_,y,dx,dy,n))
fine.sort(reverse=True); print("fine", [tuple(round(float(v),3) for v in b) for b in fine[:4]])
_,y0,x0,z0,_=fine[0]; f2=[]
for y in np.arange(y0-0.5,y0+0.51,0.1):
    for dx in np.arange(x0-0.1,x0+0.11,0.025):
        for dy in np.arange(z0-0.1,z0+0.11,0.025):
            s_,n=sc(y,dx,dy); f2.append((s_,y,dx,dy,n))
f2.sort(reverse=True); print("fine2", [tuple(round(float(v),3) for v in b) for b in f2[:3]])
print("icp init score", sc(-0.39,0.79,-2.04))
