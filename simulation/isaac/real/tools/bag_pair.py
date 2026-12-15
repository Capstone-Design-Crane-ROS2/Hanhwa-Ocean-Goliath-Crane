"""bag_pair.py Sxx sec out.jpg [x0 y0 x1 y1] -> original frame (top) and the Isaac bag frame (bottom), optional crop"""
import sys, os, glob
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bagio_real as bio
scen, sec, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
crop = list(map(int, sys.argv[4:8])) if len(sys.argv) >= 8 else None
bag = [b for b in bio.bag_dirs() if "_" + scen.lower() + "_" in b][0]
isb = glob.glob(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "out", "real_bags", scen + "_*", bag, "bag"))[0]
def grab(d):
    t0 = None; best = None
    for mid, t, ty, ts, b in bio.iter_messages(d, ["/camera/camera/color/image_raw"]):
        if t0 is None:
            t0 = ts
        if best is None or abs(ts - t0 - sec * 1e9) < best[0]:
            best = (abs(ts - t0 - sec * 1e9), b)
    A = bio.decode_image(best[1]); a = A["image"]
    return a[..., ::-1] if A["encoding"] == "bgr8" else a
a, b = grab(bio.bag_dirs()[bag]), grab(isb)
if crop:
    a = a[crop[1]:crop[3], crop[0]:crop[2]]; b = b[crop[1]:crop[3], crop[0]:crop[2]]
im = Image.fromarray(np.concatenate([a, b], 0))
if im.width > 1000:
    im = im.resize((1000, int(im.height * 1000 / im.width)))
im.save(out, quality=90)
print(a.shape)
