"""Compare mean colours of fixed image regions between an original frame and a render."""
import sys
import numpy as np
from PIL import Image

REGIONS = {"concrete": (200, 760, 700, 1000), "road": (1450, 700, 1800, 900), "stripe": (930, 820, 990, 1000),
           "shadow": (1650, 150, 1900, 230), "far_concrete": (300, 300, 700, 420), "sky": (1100, 0, 1250, 10)}


def stats(path):
    a = np.asarray(Image.open(path).convert("RGB")).astype(float)
    return {k: a[y0:y1, x0:x1].reshape(-1, 3).mean(0) for k, (x0, y0, x1, y1) in REGIONS.items()}


if __name__ == "__main__":
    ref = stats(sys.argv[1])
    for p in sys.argv[2:]:
        s = stats(p)
        print(p.split("/")[-1], "  ".join(f"{k}: {np.round(s[k]).astype(int)} (ref {np.round(ref[k]).astype(int)})" for k in REGIONS))
