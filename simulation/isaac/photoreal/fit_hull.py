"""Fit the ship-block geometry to the hull silhouette in an original frame (LiDAR fixes the near side).

  python photoreal/fit_hull.py <original frame.png>
"""
import itertools
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import scene_lib as sl  # noqa: E402

rig = json.load(open(os.path.join(os.path.dirname(HERE), "scenes", "rig.json")))
C = rig["camera"]
K = np.array(C["K"]).reshape(3, 3)
R, T = sl.quat_to_mat(C["q_xyzw"]), np.array(C["t"])
OX, OY = 398.88435030873717, 0.052
W, H = 960, 540  # work at half resolution
S = 0.5


def proj(p):
    pw = np.array([p[0] + OX, p[1] + OY, p[2]])
    pc = (pw - T) @ R
    X, Y, Z = pc[0], -pc[1], -pc[2]
    return (K[0, 0] * X / Z + K[0, 2]) * S, (K[1, 1] * Y / Z + K[1, 2]) * S


def block_mask(bot, top, zb, zt, ztop):
    im = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(im)
    def ring(r, z):
        x0, x1, y0, y1 = r
        return [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]
    P = ring(bot, zb) + ring(top, zt) + ring(top, ztop)
    uv = [proj(p) for p in P]
    faces = [(0, 1, 2, 3), (8, 9, 10, 11)] + [(a + i, a + (i + 1) % 4, b + (i + 1) % 4, b + i) for a, b in ((0, 4), (4, 8)) for i in range(4)]
    for f in faces:
        d.polygon([uv[i] for i in f], fill=255)
    return np.asarray(im) > 0


def keel_mask(xs, yc, ylen, h, w=2.4):
    im = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(im)
    for x in xs:
        P = [(x + a * w / 2, yc + b * ylen / 2, z) for z in (0, h) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        uv = [proj(p) for p in P]
        for f in [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]:
            d.polygon([uv[i] for i in f], fill=255)
    return np.asarray(im) > 0


def main():
    a = np.asarray(Image.open(sys.argv[1]).convert("RGB").resize((W, H))).astype(int)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    hull = (r > 140) & (r - b > 45) & (g > 85) & (g < 185) & (b < 160)
    hull[int(0.45 * H):] = False
    roi = np.zeros_like(hull)
    roi[:int(0.45 * H), :int(0.62 * W)] = True
    print("hull pixels in reference:", hull.sum())
    best = None
    for x0, x1, y1b, y1t, zb, inset, y0b, dz in itertools.product(np.arange(38.0, 44.1, 2.0), np.arange(60.0, 68.1, 2.0),
                                                   np.arange(28.0, 36.1, 2.0), np.arange(32.0, 40.1, 2.0), (1.4, 1.8, 2.2, 2.6),
                                                   (0.5, 1.5, 3.0), (20.0, 21.2, 22.2), (4.0, 5.5, 7.0)):
        if y1t < y1b:
            continue
        m = block_mask((x0 + inset, x1 - inset, y0b, y1b), (x0, x1, 18.0, y1t), zb, zb + dz, 30.0)
        inter = (m & hull & roi).sum()
        union = ((m | hull) & roi).sum()
        iou = inter / max(union, 1)
        if best is None or iou > best[0]:
            best = (iou, x0, x1, y1b, y1t, zb, inset, y0b, dz)
    print("best hull1 IoU %.3f  x0=%.1f x1=%.1f y1_bottom=%.1f y1_top=%.1f zb=%.1f inset=%.1f y0_bottom=%.1f dz=%.1f" % best)
    iou, x0, x1, y1b, y1t, zb, inset, y0b, dz = best
    m = block_mask((x0 + inset, x1 - inset, y0b, y1b), (x0, x1, 18.0, y1t), zb, zb + dz, 30.0)
    vis = a.copy().astype(np.uint8)
    vis[m & ~hull] = (vis[m & ~hull] * 0.4 + np.array([0, 0, 255]) * 0.6).astype(np.uint8)
    vis[hull & ~m] = (vis[hull & ~m] * 0.4 + np.array([255, 0, 0]) * 0.6).astype(np.uint8)
    Image.fromarray(vis[:int(0.5 * H)]).save(os.path.join(os.path.dirname(HERE), "out", "snap", "hull_fit.jpg"), quality=88)
    json.dump(dict(hull1=dict(bot=(x0 + inset, x1 - inset, y0b, y1b), top=(x0, x1, 18.0, y1t), zb=zb, zt=zb + dz)),
              open(os.path.join(os.path.dirname(HERE), "a", "env", "hull_fit.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
