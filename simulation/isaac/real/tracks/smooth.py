"""Constant-velocity Kalman filter + RTS smoother on a merged measurement list, sampled on a uniform grid."""
from common import *

def _FQ(dt, sa):
    F = np.eye(4); F[0, 2] = F[1, 3] = dt
    Q = np.zeros((4, 4)); q = sa ** 2
    B = q * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
    Q[np.ix_([0, 2], [0, 2])] = B; Q[np.ix_([1, 3], [1, 3])] = B
    return F, Q

def rts(meas, grid, sa=1.3, gate=25.0):
    """meas: list of (t_ns, xy(2), R(2x2)); grid: array of t_ns. returns states (len(grid),4), covs, and inlier flags per meas."""
    meas = sorted(meas, key=lambda m: m[0])
    ev = [(m[0], 0, k) for k, m in enumerate(meas)] + [(int(t), 1, k) for k, t in enumerate(grid)]
    ev.sort(key=lambda e: (e[0], e[1]))
    xy0 = np.median(np.array([m[1] for m in meas[:10]]), 0)
    x = np.array([xy0[0], xy0[1], 0, 0.]); P = np.diag([0.5, 0.5, 1.0, 1.0])
    t = ev[0][0]
    xs_f, Ps_f, xs_p, Ps_p, Fs = [], [], [], [], []
    inl = np.zeros(len(meas), bool); gidx = {}
    nupd = 0; nup_rej = 0
    for (te, typ, k) in ev:
        dt = (te - t) * 1e-9
        F, Q = _FQ(dt, sa)
        x = F @ x; P = F @ P @ F.T + Q
        xs_p.append(x.copy()); Ps_p.append(P.copy()); Fs.append(F)
        if typ == 0:
            z, R = meas[k][1], meas[k][2]
            S = P[:2, :2] + R; d = z - x[:2]
            d2 = d @ np.linalg.solve(S, d)
            if d2 >= gate and nup_rej >= 3:
                P = P + np.diag([0.3, 0.3, 0.5, 0.5]); S = P[:2, :2] + R; d2 = 0.0
            if d2 < gate or nupd < 5:
                nup_rej = 0
                Kg = P[:, :2] @ np.linalg.inv(S)
                x = x + Kg @ d; P = P - Kg @ P[:2, :]; P = 0.5 * (P + P.T)
                inl[k] = True; nupd += 1
            else:
                nup_rej += 1
        else:
            gidx[len(xs_f)] = k
        xs_f.append(x.copy()); Ps_f.append(P.copy()); t = te
    n = len(xs_f)
    xs = [None] * n; Ps = [None] * n
    xs[-1] = xs_f[-1]; Ps[-1] = Ps_f[-1]
    for i in range(n - 2, -1, -1):
        G = Ps_f[i] @ Fs[i + 1].T @ np.linalg.inv(Ps_p[i + 1])
        xs[i] = xs_f[i] + G @ (xs[i + 1] - xs_p[i + 1])
        Ps[i] = Ps_f[i] + G @ (Ps[i + 1] - Ps_p[i + 1]) @ G.T
    out = np.zeros((len(grid), 4)); outP = np.zeros((len(grid), 4, 4))
    for i, k in gidx.items():
        out[k] = xs[i]; outP[k] = Ps[i]
    return out, outP, inl, meas
