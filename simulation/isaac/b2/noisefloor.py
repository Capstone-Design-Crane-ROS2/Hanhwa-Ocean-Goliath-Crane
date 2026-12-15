"""How alike are two original frames of a static scene? (the ceiling for any re-creation: frame-to-frame noise)"""
import glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crosscheck as cc
for key in sys.argv[1:] or ["01", "02", "03", "06", "07", "08"]:
    bag = os.path.basename(glob.glob(os.path.join(cc.ROOT, "scenes", f"capstone_b2_{key}_*.json"))[0])[:-5]
    A = cc.Bag(glob.glob(os.path.join(cc.SRC, "*", bag, "bag"))[0])
    ca = cc.stamps(A, "/rgb", 30)
    ks = sorted(ca)
    ps, ss = [], []
    for i in (10, 40, 80):
        a, b = cc.image(A, ca[ks[i]]), cc.image(A, ca[ks[i + 1]])
        g = lambda x: (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2])
        ps.append(cc.psnr(a, b)); ss.append(float(cc.ssim_map(g(a), g(b)).mean()))
    print(key, "orig frame vs next orig frame: PSNR %.1f SSIM %.3f" % (np.mean(ps), np.mean(ss)), flush=True)
