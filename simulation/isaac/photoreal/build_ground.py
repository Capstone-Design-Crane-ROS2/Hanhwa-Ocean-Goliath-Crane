"""Ground texture from the recordings by inverse perspective mapping.

Every original camera frame is projected onto the ground plane (world z = 0). Per texel, frames in which
the texel falls inside a projected GT box are skipped and the median of the rest is kept, which removes
the objects and most of their shadows. Output: assets/env/ground_albedo.png (+ count map, extent json).

  python photoreal\build_ground.py <frames dir with <bag>.png + <bag>.json> [--res 0.025]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import scene_lib as sl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("frames")
ap.add_argument("--res", type=float, default=0.025)
ap.add_argument("--x", type=float, nargs=2, default=[-1.0, 110.0])
ap.add_argument("--y", type=float, nargs=2, default=[-27.0, 45.0])
ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "assets", "env"))
a = ap.parse_args()

rig = json.load(open(os.path.join(os.path.dirname(HERE), "scenes", "rig.json")))
scene0 = sl.load_scene(sorted(glob.glob(os.path.join(os.path.dirname(HERE), "scenes", "cap*.json")))[0])
ef = scene0["eval_frame"]
C = rig["camera"]
K = np.array(C["K"]).reshape(3, 3)
Rc, Tc = sl.quat_to_mat(C["q_xyzw"]), np.array(C["t"])
W, H = C["width"], C["height"]

def project(Pw):
    pc = (Pw - Tc) @ Rc
    X, Y, Z = pc[..., 0], -pc[..., 1], -pc[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0, 0] * X / Z + K[0, 2]
        v = K[1, 1] * Y / Z + K[1, 2]
    return u, v, Z

nx = int(round((a.x[1] - a.x[0]) / a.res)); ny = int(round((a.y[1] - a.y[0]) / a.res))
# texture rows run along +x (row 0 = far x), columns along -y (col 0 = +y), like a map seen from above
xs = a.x[1] - (np.arange(nx) + 0.5) * a.res
ys = a.y[1] - (np.arange(ny) + 0.5) * a.res
frames = sorted(glob.glob(os.path.join(a.frames, "*.png")))
print("texture", ny, "x", nx, "frames", len(frames), flush=True)

out = np.zeros((nx, ny, 3), np.uint8)
cnt = np.zeros((nx, ny), np.uint8)
imgs, masks = [], []
for f in frames:
    im = np.asarray(Image.open(f).convert("RGB"))
    meta = json.load(open(f[:-4] + ".json"))
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    for c in meta["boxes"]:
        c = np.array(c, float)
        ctr = c[:4, :2].mean(0)
        big = c.copy(); big[:, :2] = ctr + (c[:, :2] - ctr) * 1.15; big[4:, 2] += 0.3
        u, v, Z = project(big)
        if (Z < 0.2).all():
            continue
        pts = np.stack([u, v], 1)[Z > 0.2]
        # convex hull of the projected corners (8 points: a simple angular sort is enough)
        cen = pts.mean(0); ang = np.arctan2(pts[:, 1] - cen[1], pts[:, 0] - cen[0])
        d.polygon([tuple(p) for p in pts[np.argsort(ang)]], fill=255)
    m = np.asarray(m.filter(__import__("PIL.ImageFilter", fromlist=["MaxFilter"]).MaxFilter(25)))
    imgs.append(im); masks.append(m)

CH = 256
for r0 in range(0, nx, CH):
    r1 = min(nx, r0 + CH)
    X, Y = np.meshgrid(xs[r0:r1], ys, indexing="ij")
    Pw = np.stack([X / ef["dx"] + ef["ox"], Y / ef["sy"] + ef["oy"], np.zeros_like(X)], -1)
    u, v, Z = project(Pw)
    ok = (Z > 0.5) & (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
    samples = np.full((len(imgs),) + X.shape + (3,), np.nan, np.float32)
    ui, vi = np.clip(u, 0, W - 1.001), np.clip(v, 0, H - 1.001)
    u0, v0 = ui.astype(int), vi.astype(int); fu, fv = (ui - u0)[..., None], (vi - v0)[..., None]
    for k, (im, m) in enumerate(zip(imgs, masks)):
        val = ((1 - fu) * (1 - fv) * im[v0, u0] + fu * (1 - fv) * im[v0, u0 + 1]
               + (1 - fu) * fv * im[v0 + 1, u0] + fu * fv * im[v0 + 1, u0 + 1])
        good = ok & (m[v0, u0] == 0)
        samples[k][good] = val[good]
    med = np.nanmedian(samples, axis=0)
    n = np.isfinite(samples[..., 0]).sum(0)
    out[r0:r1] = np.nan_to_num(med, nan=0).clip(0, 255).astype(np.uint8)
    cnt[r0:r1] = np.minimum(n, 255)
    print(f"  rows {r1}/{nx}", flush=True)

os.makedirs(a.out, exist_ok=True)
Image.fromarray(out).save(os.path.join(a.out, "ground_albedo_raw.png"))
Image.fromarray(cnt * 7).save(os.path.join(a.out, "ground_count.png"))
json.dump(dict(x=a.x, y=a.y, res=a.res, rows="+x down (row 0 = x max)", cols="-y right (col 0 = y max)"),
          open(os.path.join(a.out, "ground_extent.json"), "w"), indent=1)
print("done")
