"""pair_frames.py <Sxx> <sec> [<sec> ...] -> verify/main/<Sxx>_<sec>.jpg (top original, bottom Isaac)"""
import sys, os, glob
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import bagio_real as bio
# paths: folders of this repository unless set in the environment (see README)
_ISAAC_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
scen = sys.argv[1]; secs = [float(s) for s in sys.argv[2:]]
bags = bio.bag_dirs()
bag = [b for b in bags if "_" + scen.lower() + "_" in b][0]
odir = bags[bag]
idir = glob.glob(os.path.join(_ISAAC_DIR, "out", "real_bags", "%s_*", "%s", "bag") % (scen, bag))[0]
def imgs(d):
    out = []
    for mid, t, ty, ts, b in bio.iter_messages(d, ["/camera/camera/color/image_raw"]):
        out.append((ts, b))
    return out
o = imgs(odir); i = imgs(idir)
t0 = o[0][0]
here = os.path.dirname(os.path.abspath(__file__))
for s in secs:
    k = int(np.argmin([abs(ts - t0 - s * 1e9) for ts, _ in o]))
    A = bio.decode_image(o[k][1]); B = bio.decode_image(i[k][1])
    a, b = A["image"], B["image"]
    if A["encoding"] == "bgr8": a = a[..., ::-1]; b = b[..., ::-1]
    im = Image.fromarray(np.concatenate([a, b], 0)).resize((640, 720))
    im.save(os.path.join(here, "%s_%05.1f.jpg" % (scen, s)), quality=85)
    print(scen, s, k)
