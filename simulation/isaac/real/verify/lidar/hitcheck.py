"""Isaac person_hits (dense RTX, world) vs tracks/<S>.json positions: per-person offset of hit cluster from track."""
import json, sys, numpy as np
from vcommon import *
sc = sys.argv[1]; s_ = SCEN[sc]
H = np.load(os.path.join(ROOT, "out", "real", s_["bag_name"], "person_hits.npz"))
tr = json.load(open(os.path.join(REAL, "tracks", sc + ".json"), encoding="utf-8"))
offs = np.concatenate([[0], np.cumsum(H["n"])])
peo = [(p["id"], np.array([q[0] for q in p["samples"]], float), np.array([q[1:3] for q in p["samples"]], float)) for p in tr["people"]]
res = {}
for k in range(0, len(H["t"]), 15):
    T = int(H["t"][k]); P = H["p"][offs[k]:offs[k + 1]].astype(float)
    if not len(P): continue
    for pid, ts, xy in peo:
        if not (ts[0] <= T <= ts[-1]): continue
        c = np.array([np.interp(T, ts, xy[:, 0]), np.interp(T, ts, xy[:, 1])])
        d = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1])
        near = P[d < 0.6]
        res.setdefault(pid, []).append((len(near), (T - REC0) / 1e9))
    # hits far from every track
for pid, v in res.items():
    v = np.array(v); print(sc, pid, "samples", len(v), "frac with >=5 hits within 0.6 m of track:", round(float((v[:, 0] >= 5).mean()), 2))
