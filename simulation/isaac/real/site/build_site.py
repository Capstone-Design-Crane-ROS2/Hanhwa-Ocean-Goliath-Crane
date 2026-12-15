"""Photographed site for the real recordings: one image-space mesh whose vertices sit on the recording camera's
pixel rays (8 px grid) at the ground hit (z = 0), or 300 m out where the ray misses the ground / goes far.
From the recording camera the mesh shows the clean plate texel-exactly; people standing on it occlude it and
receive / cast soft contact shading. -> site/site_mesh.npz (V world, F quads, UV)."""
import json, os
import numpy as np
D = os.path.dirname(os.path.abspath(__file__))
rig = json.load(open(os.path.join(D, "..", "rig_real.json")))
C = rig["camera"]; K = np.array(C["K"]); Rwc = np.array(C["R_wc"]); c = np.array(C["centre_world"])
STEP, M, FAR = 8, 24, 300.0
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
np.savez(os.path.join(D, "site_mesh.npz"), V=V.astype(np.float32), F=F.astype(np.int32), UV=UV.astype(np.float32))
g = s < FAR
print("vertices", len(V), "quads", len(F), "on ground", int(g.sum()), "nearest ground", round(float(s[g].min()), 2), "m",
      "ground visible rows from v =", int(vs[g].min()) if g.any() else None)
# ground distance at a few image rows (centre column)
for v in (0, 100, 200, 360, 500, 720):
    j = np.argmin(abs(vs[:, 0] - v)); i = np.argmin(abs(us[0] - 640))
    print(" v", v, "-> ground distance", round(float(s[j, i]), 2), "m, x,y =", V.reshape(us.shape + (3,))[j, i, :2].round(2))
