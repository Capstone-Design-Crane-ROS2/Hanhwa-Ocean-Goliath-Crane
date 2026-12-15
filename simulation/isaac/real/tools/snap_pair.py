"""snap_pair.py Sxx sec snapshot.png out.jpg -> original frame (top) and the Isaac snapshot (bottom)"""
import sys, os
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bagio_real as bio
scen, sec, snap, out = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
bag = [b for b in bio.bag_dirs() if "_" + scen.lower() + "_" in b][0]
t0 = None; best = None
for mid, t, ty, ts, b in bio.iter_messages(bio.bag_dirs()[bag], ["/camera/camera/color/image_raw"]):
    if t0 is None:
        t0 = ts
    if best is None or abs(ts - t0 - sec * 1e9) < best[0]:
        best = (abs(ts - t0 - sec * 1e9), b)
A = bio.decode_image(best[1]); a = A["image"]
if A["encoding"] == "bgr8":
    a = a[..., ::-1]
b = np.asarray(Image.open(snap).convert("RGB"))
Image.fromarray(np.concatenate([a, b], 0)).resize((800, 900)).save(out, quality=88)
