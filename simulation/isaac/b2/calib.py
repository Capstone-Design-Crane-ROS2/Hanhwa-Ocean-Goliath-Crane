import sys, numpy as np
from PIL import Image
A = np.asarray(Image.open(sys.argv[1]).convert("RGB"), float)
B = np.asarray(Image.open(sys.argv[2]).convert("RGB"), float)
lin = lambda c: np.where(c / 255 <= 0.04045, c / 255 / 12.92, ((c / 255 + 0.055) / 1.055) ** 2.4)
sm = np.load("a/env_b2/struct_mask.npy")[:-1, :-1].repeat(2, 0).repeat(2, 1)[:1080, :1920]
gm = np.zeros_like(sm); gm[700:, :] = True
for nm, m in (("structure", sm), ("ground", gm & ~sm)):
    a, b = lin(A[m]).mean(0), lin(B[m]).mean(0)
    print(nm, "isaac", A[m].mean(0).round(1), "orig", B[m].mean(0).round(1), "lin ratio orig/isaac", (b / a).round(3))
print("mean abs diff (8-bit) structure", np.abs(A[sm] - B[sm]).mean().round(2), "ground", np.abs(A[gm & ~sm] - B[gm & ~sm]).mean().round(2))
