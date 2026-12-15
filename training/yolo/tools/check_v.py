"""Contact sheet of drawn labels, and how many LiDAR points fall in each labelled 3D box."""
import glob
import json
import os
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

D = sys.argv[1]
fs = sorted(glob.glob(D + "/images/*.jpg"))[:int(sys.argv[2]) if len(sys.argv) > 2 else 24]
ims, inside = [], []
for f in fs:
    n = os.path.basename(f)[:-4]
    im = cv2.imread(f)
    H, W = im.shape[:2]
    for line in open(f"{D}/labels/{n}.txt").read().splitlines():
        c, x, y, w, h = map(float, line.split())
        cv2.rectangle(im, (int((x - w / 2) * W), int((y - h / 2) * H)), (int((x + w / 2) * W), int((y + h / 2) * H)), (0, 255, 0), 2)
    m = json.load(open(f"{D}/meta/{n}.json", encoding="utf-8"))
    r = m["rig"]
    P = np.load(f"{D}/lidar/{n}.npz")["p"].astype(float) / 100
    Wd = Rot.from_quat(r["lidar_q"]).apply(P) + np.array(r["lidar_t"])
    for o in m["objects"]:
        c = np.array(o["corners"])
        lo, hi = c.min(0) - 0.3, c.max(0) + 0.3
        k = ((Wd >= lo) & (Wd <= hi)).all(1).sum()
        d = np.hypot(*(c.mean(0)[:2] - np.array(r["lidar_t"])[:2]))
        inside.append((o["cls"], round(float(d), 1), int(k)))
    txt = f"h{m['hour']:.0f} y{r['yaw']:.0f} p{r['pitch']:.0f} f{r['focal']:.2f} lt{r['l_pitch']:.0f} n{len(m['objects'])}"
    cv2.putText(im, txt, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    ims.append(cv2.resize(im, (480, 270)))
c = 4
rows = (len(ims) + c - 1) // c
ims += [np.zeros_like(ims[0])] * (rows * c - len(ims))
cv2.imwrite(D + "/_contact.jpg", np.vstack([np.hstack(ims[i * c:(i + 1) * c]) for i in range(rows)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
a = np.array([x[2] for x in inside])
ds = np.array([x[1] for x in inside])
print("objects", len(a), "with>=3 pts", round(float((a >= 3).mean()), 3), "near(<30m)>=3", round(float((a[ds < 30] >= 3).mean()), 3), "median pts", float(np.median(a)))
print("zero near:", [x for x in inside if x[2] == 0 and x[1] < 30][:10])
print("pts/scan", len(P), "lidar MB", round(os.path.getsize(f"{D}/lidar/{n}.npz") / 1e6, 2))
