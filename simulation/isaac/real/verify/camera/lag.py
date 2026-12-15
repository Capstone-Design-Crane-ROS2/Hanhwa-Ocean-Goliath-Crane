import sys, os, json, math
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np, vc, analyze as an
tc = vc.tc
def uv_of(s, st):
    j = np.searchsorted(s[:, 0], st)
    if j <= 0 or j >= len(s): return None
    a, b = s[j-1], s[j]; w = (st - a[0]) / (b[0] - a[0])
    p = a[1:3] * (1-w) + b[1:3] * w
    xy = tc.world_to_rig_xy(p, st); uv, z = tc.project_world(np.array([xy[0], xy[1], 0.0]))
    return uv[0] if z[0] > 0.3 else None
for tag, root in (("v2", "v2/dets"), ("v3", "v3/dets"), ("v4", "v4/dets"), ("v5", "v5/dets"), ("v6", "v6/dets"), ("v7", "v7/dets"), ("v7b", "v7b/dets"), ("v8", "dets")):
    X, Y, FX, FY = [], [], [], []
    for S in an.SCN:
        P = dict(an.load_tracks(S)); F = json.load(open(os.path.join(HERE, root, S + ".json")))["frames"]
        for f in F:
            if S in ("S01",) and f["t"] > 26: continue
            if S == "S02" and f["t"] < 50.5: continue
            O = [d for d in f["o"] if d[4] >= .4]; I = [d for d in f["i"] if d[4] >= .4]
            ids = an.ids_for(O, list(P.items()), f["stamp"]); idm = {tuple(d[:4]): p for d, p in zip(O, ids)}
            for p, q, v in vc.match(O, I, 0.3):
                pid = idm.get(tuple(p[:4]))
                if pid is None or an.trunc(p) or an.trunc(q): continue
                if max([vc.iou(p, x) for x in O if x is not p] + [0]) > 0.05: continue
                a = uv_of(P[pid], f["stamp"] - 50_000_000); b = uv_of(P[pid], f["stamp"] + 50_000_000)
                if a is None or b is None: continue
                vel = (b - a) / 0.1
                if np.hypot(*vel) < 30: continue
                X.append(vel[0]); Y.append((q[0] + q[2] - p[0] - p[2]) / 2)
                FX.append(vel[1]); FY.append(q[3] - p[3])
    X, Y, FX, FY = map(np.array, (X, Y, FX, FY))
    # robust slope: dx = lag_isaac_behind * (-vel) => slope negative means Isaac lags
    A = np.vstack([X, np.ones_like(X)]).T; sl = np.linalg.lstsq(A, Y, rcond=None)[0]
    A2 = np.vstack([FX, np.ones_like(FX)]).T; sl2 = np.linalg.lstsq(A2, FY, rcond=None)[0]
    # Huber-ish: median of ratio for fast movers
    fast = np.abs(X) > 80
    print(tag, "n", len(X), "slope dx/vx (s)", round(sl[0], 4), "intercept", round(sl[1], 2),
          "| slope dy/vy (s)", round(sl2[0], 4), "| median dx/vx fast", round(float(np.median(Y[fast] / X[fast])), 4), int(fast.sum()))
