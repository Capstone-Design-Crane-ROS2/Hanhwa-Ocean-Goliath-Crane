"""Warp the S08 plate (final pose) into a camera at rig pose (yaw, dx, dy) through the ground plane."""
import json, os, sys, numpy as np
from PIL import Image
D = os.path.dirname(os.path.abspath(__file__))
rig = json.load(open(os.path.join(D, "..", "rig_real.json")))
K = np.array(rig["camera"]["K"]); Rwc = np.array(rig["camera"]["R_wc"]); c = np.array(rig["camera"]["centre_world"])
def Rz(a):
    a = np.radians(a); return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
def warp(src, yaw, dx, dy):
    us, vs = np.meshgrid(np.arange(1280.0), np.arange(720.0))
    Re = Rz(yaw) @ Rwc; ce = Rz(yaw) @ c + [dx, dy, 0]
    d = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones_like(us)], -1) @ Re.T
    s = -ce[2] / np.minimum(d[..., 2], -1e-6); G = ce + d * s[..., None]
    pc = (G - c) @ Rwc  # into final camera
    u = K[0, 0] * pc[..., 0] / pc[..., 2] + K[0, 2]; v = K[1, 1] * pc[..., 1] / pc[..., 2] + K[1, 2]
    ok = (pc[..., 2] > 0.1) & (u >= 0) & (u < 1279) & (v >= 0) & (v < 719) & (d[..., 2] < -0.01)
    out = np.zeros((720, 1280, 3), np.uint8); out[ok] = src[v[ok].astype(int), u[ok].astype(int)]
    return out, ok
if __name__ == "__main__":
    yaw, dx, dy = map(float, sys.argv[1:4])
    src = np.asarray(Image.open(os.path.join(D, "..", "site", "plate_s08.png")))
    w, ok = warp(src, yaw, dx, dy)
    e = np.asarray(Image.open(os.path.join(D, "..", "site", "s01_early_median.png")))
    bl = np.where(ok[..., None], (w.astype(int) + e) // 2, e).astype(np.uint8)
    Image.fromarray(np.concatenate([e, w, bl], 1)).resize((1920, 360)).save(sys.argv[4])
    print("overlap", ok.mean().round(3), "mean abs diff on overlap", np.abs(w.astype(int) - e)[ok].mean().round(1))
