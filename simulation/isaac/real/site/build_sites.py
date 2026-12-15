"""Site meshes for the three rig situations:
  site_final.npz : image-space mesh of the final camera pose, S08 plate (texel-exact from that camera)
  site_early.npz : image-space mesh of the early pose (S01 0-26 s), plate_early.png
  site_ortho.npz + ortho.png : world ground grid with an orthophoto composed from both plates, for the
                   rig move (26-48 s) when the camera pose is in between."""
import json, os, sys
import cv2
import numpy as np
from PIL import Image
D = os.path.dirname(os.path.abspath(__file__))
rig = json.load(open(os.path.join(D, "..", "rig_real.json")))
K = np.array(rig["camera"]["K"]); Rwc0 = np.array(rig["camera"]["R_wc"]); c0 = np.array(rig["camera"]["centre_world"])
def Rz(a):
    a = np.radians(a); return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
def cam(pose):
    return Rz(pose["yaw"]) @ Rwc0, Rz(pose["yaw"]) @ c0 + [pose["dx"], pose["dy"], 0]
STEP, M, FAR = 8, 24, 300.0
def image_mesh(pose, name):
    Rwc, c = cam(pose)
    us, vs = np.meshgrid(np.arange(-M, 1280 + M + 1, STEP, dtype=float), np.arange(-M, 720 + M + 1, STEP, dtype=float))
    d = np.stack([(us - K[0][2]) / K[0][0], (vs - K[1][2]) / K[1][1], np.ones_like(us)], -1) @ Rwc.T
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    with np.errstate(divide="ignore"):
        s = np.where(d[..., 2] < -1e-6, -c[2] / d[..., 2], np.inf)
    s = np.minimum(s, FAR)
    V = (c + d * s[..., None]).reshape(-1, 3)
    idx = np.arange(us.size).reshape(us.shape)
    F = np.stack([idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()], 1)
    UV = np.stack([us.ravel() / 1280.0, 1 - vs.ravel() / 720.0], 1)
    np.savez(os.path.join(D, name), V=V.astype(np.float32), F=F.astype(np.int32), UV=UV.astype(np.float32))
    print(name, len(F), "quads")
final = dict(yaw=0.0, dx=0.0, dy=0.0)
rp = json.load(open(os.path.join(D, "..", "rig_pose.json")))
def pose_at(t):
    P = rp["poses"]; T = np.array([p["t_ns"] for p in P], float)
    return dict(yaw=float(np.interp(t, T, [p["yaw_deg"] for p in P])), dx=float(np.interp(t, T, [p["dx"] for p in P])),
                dy=float(np.interp(t, T, [p["dy"] for p in P])))
segp = {}
for sg in rp["sites"]:
    t_mid = (max(sg["t0_ns"], rp["recording_start_ns"]) + sg["t1_ns"]) / 2
    segp[sg["name"]] = pose_at(t_mid)
    image_mesh(segp[sg["name"]], f"site_{sg['name'].lower()}.npz")
    print(sg["name"], segp[sg["name"]])
image_mesh(final, "site_final.npz")
# orthophoto
X0, X1, Y0, Y1, RES = -8.0, 48.0, -34.0, 30.0, 0.02
nx, ny = int((X1 - X0) / RES), int((Y1 - Y0) / RES)
xs = X0 + (np.arange(nx) + 0.5) * RES; ys = Y1 - (np.arange(ny) + 0.5) * RES   # image rows go -y
GX, GY = np.meshgrid(xs, ys)
G = np.stack([GX, GY, np.zeros_like(GX)], -1)
out = np.zeros((ny, nx, 3), np.float32); have = np.zeros((ny, nx), bool)
for pose, plate in [(final, "plate_s08.png")] + [(segp[n], f"plate_{n.lower()}.png") for n in ("Early", "R2", "R1") if n in segp]:
    Rwc, c = cam(pose)
    P = np.asarray(Image.open(os.path.join(D, plate))).astype(np.float32)
    pc = (G - c) @ Rwc
    z = pc[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0, 0] * pc[..., 0] / z + K[0, 2]; v = K[1, 1] * pc[..., 1] / z + K[1, 2]
    ok = (z > 0.5) & (u >= 0) & (u < 1279) & (v >= 0) & (v < 719) & ~have
    if plate != "plate_s08.png":
        Pw = P.mean(-1); sat = P.max(-1) - P.min(-1)
        objm = (Pw > 165) & (sat < 45)
        objm[:360] = False  # only near the rig (lower half of the image)
        objm = cv2.dilate(objm.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
        ui, vi = np.clip(u, 0, 1279).astype(int), np.clip(v, 0, 719).astype(int)
        ok &= ~objm[vi, ui]
    # bilinear
    u0 = np.floor(u[ok]).astype(int); v0 = np.floor(v[ok]).astype(int); fu = (u[ok] - u0)[:, None]; fv = (v[ok] - v0)[:, None]
    smp = P[v0, u0] * (1 - fu) * (1 - fv) + P[v0, u0 + 1] * fu * (1 - fv) + P[v0 + 1, u0] * (1 - fu) * fv + P[v0 + 1, u0 + 1] * fu * fv
    out[ok] = smp; have |= ok
    print(plate, "covers", ok.mean().round(3))
import cv2  # texels no camera saw: inpaint from the surroundings (low resolution, then upsampled)
small = cv2.resize(out, (nx // 8, ny // 8), interpolation=cv2.INTER_AREA)
hs = cv2.resize((~have).astype(np.uint8), (nx // 8, ny // 8), interpolation=cv2.INTER_NEAREST)
small = cv2.inpaint(small.clip(0, 255).astype(np.uint8), hs, 15, cv2.INPAINT_TELEA)
big = cv2.resize(small, (nx, ny), interpolation=cv2.INTER_LINEAR).astype(np.float32)
out[~have] = big[~have]
Image.fromarray(out.clip(0, 255).astype(np.uint8)).save(os.path.join(D, "ortho.png"))
# mesh: 1 m grid over the orthophoto extent (+ far ring at 300 m for the sky band of a moving camera)
gx = np.arange(X0, X1 + 0.01, 1.0); gy = np.arange(Y0, Y1 + 0.01, 1.0)
MX, MY = np.meshgrid(gx, gy)
V = np.stack([MX.ravel(), MY.ravel(), np.zeros(MX.size)], 1)
UV = np.stack([(MX.ravel() - X0) / (X1 - X0), (MY.ravel() - Y0) / (Y1 - Y0)], 1)
idx = np.arange(MX.size).reshape(MX.shape)
F = np.stack([idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()], 1)
np.savez(os.path.join(D, "site_ortho.npz"), V=V.astype(np.float32), F=F.astype(np.int32), UV=UV.astype(np.float32))
print("ortho", nx, "x", ny, "px, mesh", len(F), "quads")
