"""2nd-release site geometry from the original LiDAR + camera.
Writes a/env_b2/:
  env_vox.npy      static environment voxel centres (world, 0.25 m), GT objects and crane removed
  crane_vox.npy    voxels that travel with the crane (world, at placement)
  ground_mesh.npz  image-space ground mesh (world xyz, plate uv) for every ground pixel of the camera
  vox_cam.npz      camera-frustum voxel faces with projective uv (plate)
"""
import glob, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import scene_lib as sl, rosbag_io as rb
# paths: folders of this repository unless set in the environment (see README)
_BAGS_2ND = os.environ.get("CAPSTONE_BAGS_2ND", os.path.join(os.path.expanduser("~"), "Downloads", "rosbag_20261122", "캡스톤디자인2_ROSbag_2차_20261122"))
SRC = _BAGS_2ND
OUT = os.path.join(ROOT, "a", "env_b2")
VOX = 0.25
rig = json.load(open(os.path.join(ROOT, "b2", "rig_b2.json")))
C = rig["camera"]; K = np.array(C["K"]).reshape(3, 3); Rc = sl.quat_to_mat(C["q_xyzw"]); Tc = np.array(C["t"])
W, H = C["width"], C["height"]
RL = sl.quat_to_mat(rig["lidar"]["q_xyzw"]); TL = np.array(rig["lidar"]["t"])

def cam(P):
    pc = (np.asarray(P, float) - Tc) @ Rc
    return pc[..., 0], -pc[..., 1], -pc[..., 2]  # x right, y down, z forward

def proj(P):
    X, Y, Z = cam(P)
    Zs = np.where(Z > 1e-3, Z, np.nan)
    return np.stack([K[0, 0] * X / Zs + K[0, 2], K[1, 1] * Y / Zs + K[1, 2]], -1), Z

# ---- crane voxels: consistent in the sensor frame over the S10 drive, near the sensor, above ground
cs = np.load(os.path.join(ROOT, "b2", "crane_sensor_vox.npy")).astype(float)
cw = cs @ RL.T + TL
keep = (cw[:, 2] > 0.3) & (np.linalg.norm(cs, axis=1) < 45) & (cw[:, 0] - 156.0 < 1.0)
crane = cw[keep]
ck = np.floor(crane / VOX).astype(np.int64)
crane_keys = set()
for dx in (-1, 0, 1):
    for dy in (-1, 0, 1):
        for dz in (-1, 0, 1):
            crane_keys |= set(map(tuple, (ck + [dx, dy, dz]).tolist()))
print("crane voxels", len(crane))

# ---- static environment from the static-camera bags, GT objects removed
pts = []
for g in sorted(glob.glob(SRC + r"\*\*\gt.json")):
    gt = json.load(open(g, encoding="utf-8"))
    if any(o.get("moving") for o in gt["ground_truth"]):
        continue
    P = np.load(os.path.join(ROOT, "b2", "frames", gt["bag_name"] + "_lidar_world.npy")).astype(float)
    P = P[P[:, 2] > 0.12]
    keepm = np.ones(len(P), bool)
    for o in gt["ground_truth"]:
        b = sl.box_from_corners(o["box_corners_world"])
        c, (L, Wd, Hh), yaw = np.array(b["center"]), b["size"], np.radians(b["yaw_deg"])
        d = P - c
        u = d[:, 0] * np.cos(yaw) + d[:, 1] * np.sin(yaw); v = -d[:, 0] * np.sin(yaw) + d[:, 1] * np.cos(yaw)
        inside = (np.abs(u) < L / 2 + 0.4) & (np.abs(v) < Wd / 2 + 0.4) & (np.abs(d[:, 2]) < Hh / 2 + 0.4)
        keepm &= ~inside
    pts.append(P[keepm]); print(gt["bag_name"], keepm.sum())
P = np.concatenate(pts)
keys, cnt = np.unique(np.floor(P / VOX).astype(np.int64), axis=0, return_counts=True)
keys = keys[cnt >= 2]
keys = np.array([k for k in keys.tolist() if tuple(k) not in crane_keys], np.int64)
env = (keys + 0.5) * VOX
print("env voxels", len(env))
os.makedirs(OUT, exist_ok=True)
np.save(os.path.join(OUT, "env_vox.npy"), env.astype(np.float32))
np.save(os.path.join(OUT, "crane_vox.npy"), crane.astype(np.float32))

# ---- camera-visible voxels -> faces with projective uv
uv, Z = proj(env)
vis = (Z > 0.5) & (uv[:, 0] > -40) & (uv[:, 0] < W + 40) & (uv[:, 1] > -40) & (uv[:, 1] < H + 40)
cv = env[vis]
print("camera voxels", len(cv))
o = np.array([[x, y, z] for z in (-.5, .5) for y in (-.5, .5) for x in (-.5, .5)]) * VOX
F6 = np.array([(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)])
V = (cv[:, None, :] + o[None]).reshape(-1, 3)
Fc = (np.arange(len(cv))[:, None, None] * 8 + F6[None]).reshape(-1, 4)
# drop faces shared by two occupied voxels (interior)
occ = set(map(tuple, np.floor(cv / VOX).astype(np.int64).tolist()))
nb = np.array([(0, 0, -1), (0, 0, 1), (0, -1, 0), (0, 1, 0), (-1, 0, 0), (1, 0, 0)])
kk = np.floor(cv / VOX).astype(np.int64)
keepf = np.array([[tuple(k + n) not in occ for n in nb] for k in kk.tolist()]).reshape(-1)
Fc = Fc[keepf]
uvv, Zv = proj(V)
np.savez_compressed(os.path.join(OUT, "vox_cam.npz"), V=V.astype(np.float32), F=Fc.astype(np.int32),
                    UV=np.stack([uvv[:, 0] / W, 1 - uvv[:, 1] / H], 1).astype(np.float32))
print("camera voxel faces", len(Fc))

# ---- ground mesh in image space (stride 2 px), only where the ground is what the camera sees
S = 2
us, vs = np.meshgrid(np.arange(0, W + 1, S, dtype=float), np.arange(0, H + 1, S, dtype=float))
d = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones_like(us)], -1)  # cam (x right, y down, z fwd)
dw = np.stack([d[..., 0], -d[..., 1], -d[..., 2]], -1) @ Rc.T  # to world
t = -Tc[2] / np.where(dw[..., 2] < -1e-6, dw[..., 2], np.nan)
G = Tc + dw * t[..., None]
dg = t * np.linalg.norm(dw, axis=-1)
# lidar depth per grid cell from the environment voxels (z-buffer, then a small dilation)
zb = np.full(us.shape, np.inf)
uvE, ZE = proj(env)
ok = (ZE > 0.5) & np.isfinite(uvE).all(1)
gi = np.round(uvE[ok, 1] / S).astype(int); gj = np.round(uvE[ok, 0] / S).astype(int)
inb = (gi >= 0) & (gi < us.shape[0]) & (gj >= 0) & (gj < us.shape[1])
rng = np.linalg.norm(env[ok] - Tc, axis=1)
np.minimum.at(zb, (gi[inb], gj[inb]), rng[inb])
for _ in range(3):
    z2 = zb.copy()
    z2[1:] = np.minimum(z2[1:], zb[:-1]); z2[:-1] = np.minimum(z2[:-1], zb[1:])
    z2[:, 1:] = np.minimum(z2[:, 1:], zb[:, :-1]); z2[:, :-1] = np.minimum(z2[:, :-1], zb[:, 1:])
    zb = z2
ground_true = np.isfinite(dg) & (dg < 400) & ~(zb < dg - 1.0)
ground = np.isfinite(dg) & (dg < 400)  # every downward ray: structures in front hide it, gaps between them show the plate
# faces: a quad is kept when all 4 corners are ground
q = ground[:-1, :-1] & ground[1:, :-1] & ground[:-1, 1:] & ground[1:, 1:]
idx = np.arange(us.size).reshape(us.shape)
Fq = np.stack([idx[:-1, :-1][q], idx[1:, :-1][q], idx[1:, 1:][q], idx[:-1, 1:][q]], 1)
used = np.unique(Fq)
remap = -np.ones(us.size, np.int64); remap[used] = np.arange(len(used))
Vg = np.nan_to_num(G.reshape(-1, 3)[used]); Vg[:, 2] = 0.0
UVg = np.stack([us.reshape(-1)[used] / W, 1 - vs.reshape(-1)[used] / H], 1)
np.savez_compressed(os.path.join(OUT, "ground_mesh.npz"), V=Vg.astype(np.float64), F=remap[Fq].astype(np.int32),
                    UV=UVg.astype(np.float32))
print("ground mesh", len(Vg), "verts", len(Fq), "quads; ground pixel share", round(float(ground.mean()), 3),
      "far x", round(float(np.nanmax(Vg[:, 0]) - 156), 1))

# ---- structures: screen-aligned tiles (2x2 px), each a plane facing the camera at its LiDAR range, so the plate
#      maps onto it exactly (projective uv = linear uv on a fronto-parallel tile); pulled 0.1 m towards the camera
struct = np.isfinite(zb) & ~ground_true & (zb < 400)
qs = struct[:-1, :-1] & struct[1:, :-1] & struct[:-1, 1:] & struct[1:, 1:]
ii, jj = np.nonzero(qs)
dq = np.median(np.stack([zb[ii, jj], zb[ii + 1, jj], zb[ii, jj + 1], zb[ii + 1, jj + 1]]), 0) - 0.1
dwn = dw / np.linalg.norm(dw, axis=-1, keepdims=True)
# camera-axis depth for a fronto-parallel tile: scale each corner ray to the same forward distance
fwd = -Rc[:, 2]  # USD camera looks down -Z
corners = [(ii, jj), (ii + 1, jj), (ii + 1, jj + 1), (ii, jj + 1)]
cen = dwn[ii, jj] + dwn[ii + 1, jj + 1]
cen /= np.linalg.norm(cen, axis=1, keepdims=True)
zf = dq * (cen @ fwd)  # forward distance of the tile plane
Vs, UVs = [], []
for (a_, b_) in corners:
    r = dwn[a_, b_]
    Vs.append(Tc + r * (zf / (r @ fwd))[:, None])
    UVs.append(np.stack([us[a_, b_] / W, 1 - vs[a_, b_] / H], 1))
Vs = np.stack(Vs, 1).reshape(-1, 3); UVs = np.stack(UVs, 1).reshape(-1, 2)
Fs = np.arange(len(Vs)).reshape(-1, 4)
np.savez_compressed(os.path.join(OUT, "struct_mesh.npz"), V=Vs.astype(np.float64), F=Fs.astype(np.int32), UV=UVs.astype(np.float32))
np.save(os.path.join(OUT, "struct_mask.npy"), struct)
print("structure tiles", len(Fs))
