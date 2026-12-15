"""crop_strip.py Sxx x0 y0 x1 y1 out.jpg [every_n] -> orig|isaac crops of every n-th frame, stacked (with frame second)"""
import sys, os, glob
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bagio_real as bio
scen = sys.argv[1]; x0, y0, x1, y1 = map(int, sys.argv[2:6]); out = sys.argv[6]
n = int(sys.argv[7]) if len(sys.argv) > 7 else 10
s0 = float(sys.argv[8]) if len(sys.argv) > 8 else 0
bag = [b for b in bio.bag_dirs() if "_" + scen.lower() + "_" in b][0]
isb = glob.glob(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "out", "real_bags", scen + "_*", bag, "bag"))[0]
def frames(d):
    r = {}
    for mid, t, ty, ts, b in bio.iter_messages(d, ["/camera/camera/color/image_raw"]):
        r[ts] = b
    return r
A, B = frames(bio.bag_dirs()[bag]), frames(isb)
ks = sorted(A); t0 = ks[0]
ks = [k for k in ks if (k - t0) / 1e9 >= s0][::n]
rows = []
for k in ks[:24]:
    ims = []
    for D in (A, B):
        X = bio.decode_image(D[k]); a = X["image"]
        a = a[..., ::-1] if X["encoding"] == "bgr8" else a
        ims.append(a[y0:y1, x0:x1])
    im = Image.fromarray(np.concatenate(ims, 1)); ImageDraw.Draw(im).text((3, 3), f"{(k - t0) / 1e9:.1f}s", fill=(255, 255, 0))
    rows.append(np.asarray(im))
print(len(ks), "frames, span", (sorted(A)[-1] - t0) / 1e9)
Image.fromarray(np.concatenate(rows, 0)).save(out, quality=90)
