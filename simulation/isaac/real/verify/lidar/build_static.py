"""Static-background voxel map from ALL original scans (true world frame incl. rig motion).
A 0.3 m voxel is static if occupied (above-ground point) in >= static_frac of 1-s windows; dilated by 1 voxel."""
import collections, time
import numpy as np
from vcommon import *

v = P["static_vox"]
win_occ = collections.Counter()
nwin = 0
t0 = time.time()
for sc in sorted(SCEN):
    _, o, _ = scen_paths(sc)
    cur, curw = set(), None
    for ts, b in iter_custom(o):
        d = bio.decode_custom(b); p = d["points"]
        xyz = np.stack([p["x"], p["y"], p["z"]], 1).astype(float)
        ret = np.linalg.norm(xyz, axis=1) > 0
        t = scan_time(d)
        pw = to_world(xyz[ret], t)
        pw = pw[(pw[:, 2] > P["z_lo"]) & (pw[:, 2] < P["z_hi"])]
        w = (t - REC0) // 1_000_000_000
        if w != curw:
            if curw is not None:
                win_occ.update(cur); nwin += 1
            cur, curw = set(), w
        cur.update(np.unique(vox_keys(pw, v)).tolist())
    win_occ.update(cur); nwin += 1
    print(sc, nwin, len(win_occ), round(time.time() - t0), flush=True)
keys = np.array([k for k, c in win_occ.items() if c >= P["static_frac"] * nwin], np.int64)
# dilate
def unpack(k):
    return np.stack([(k >> 26) & 8191, (k >> 13) & 8191, k & 8191], 1)
ijk = unpack(keys)
offs = np.array([[a, b, c] for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)])
D = (ijk[:, None, :] + offs[None]).reshape(-1, 3)
dk = np.unique((D[:, 0] << 26) | (D[:, 1] << 13) | D[:, 2])
np.savez(os.path.join(HERE, "static_map.npz"), keys=dk, core=keys, vox=v, nwin=nwin)
allk=np.array(list(win_occ.keys()),np.int64); allc=np.array(list(win_occ.values()),np.int64)
np.savez(os.path.join(HERE, "static_counts.npz"), keys=allk, counts=allc, nwin=nwin, vox=v)
print("static core", len(keys), "dilated", len(dk), "windows", nwin)
