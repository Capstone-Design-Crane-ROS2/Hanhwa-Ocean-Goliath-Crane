"""Build 20 Hz per-person samples (position, heading, speed, pose, src) from a merged measurement list."""
from common import *
from smooth import rts

DT = 50_000_000  # 20 Hz

def circ_mean(a_deg, w):
    a = np.radians(a_deg); s = np.sum(w * np.sin(a)); c = np.sum(w * np.cos(a))
    return np.degrees(np.arctan2(s, c)), np.hypot(s, c) / max(np.sum(w), 1e-9)

def presence_intervals(ts, xy, max_gap=3.0, max_gap_static=40.0, static_disp=1.5):
    """split measurement times into presence intervals."""
    order = np.argsort(ts); ts = ts[order]; xy = xy[order]
    iv = []; s = 0
    for k in range(1, len(ts)):
        g = (ts[k] - ts[k - 1]) * 1e-9
        if g > 0.4:
            dd = np.linalg.norm(np.median(xy[max(k - 3, s):k], 0) - np.median(xy[k:k + 3], 0))
            if dd > 1.0 and dd / g > 2.8:  # implausible run -> inconsistent identity evidence, do not bridge
                iv.append((ts[s], ts[k - 1])); s = k; continue
        if g > max_gap:
            disp = np.linalg.norm(np.median(xy[max(k - 5, s):k], 0) - np.median(xy[k:k + 5], 0))
            if g <= max_gap_static and disp < static_disp: continue
            iv.append((ts[s], ts[k - 1])); s = k
    iv.append((ts[s], ts[-1]))
    return iv

def build_person(M, dets, clusters, H_hint=None):
    """M: list of (t, kind, xy, R, ref). returns dict(samples, height, ...)"""
    ts = np.array([m[0] for m in M], np.int64); xy = np.array([m[2] for m in M])
    ivs = presence_intervals(ts, xy)
    # camera-derived per-measurement cues
    cam = [(m[0], dets[m[4]]) for m in M if m[1] == 'cam']
    lid = [(m[0], clusters[m[4][0]]['cl'][m[4][1]]) for m in M if m[1] == 'lid']
    htop = np.array([(t, r['mw']['htop']) for t, r in cam if r['mw'] is not None and np.isfinite(r['mw']['htop'])]).reshape(-1, 2)
    hs = np.array([(t, r['mw']['hs']) for t, r in cam if r['mw'] is not None and np.isfinite(r['mw']['hs'])]).reshape(-1, 2)
    zl = np.array([(t, c['zmax']) for t, c in lid]).reshape(-1, 2)
    face = np.array([(t, r['mw']['face'], r['mw']['face_q']) for t, r in cam if r['mw'] is not None and np.isfinite(r['mw']['face'])]).reshape(-1, 3)
    samples = []
    for (a, b) in ivs:
        g0 = (a // DT) * DT; g1 = -(-b // DT) * DT
        grid = np.arange(g0, g1 + 1, DT, dtype=np.int64)
        Mi = [(m[0], m[2], m[3]) for m in M if a <= m[0] <= b]
        Xs, Ps, inl, _ = rts(Mi, grid)
        samples.append((grid, Xs, Ps))
    return ivs, samples, dict(htop=htop, hs=hs, zl=zl, face=face, ts=ts, kinds=np.array([m[1] for m in M]))

def finalize(ivs, samples, cues, H=None):
    grid = np.concatenate([s[0] for s in samples]); X = np.concatenate([s[1] for s in samples])
    seg = np.concatenate([np.full(len(s[0]), k) for k, s in enumerate(samples)])
    sp = np.hypot(X[:, 2], X[:, 3])
    # smooth speed a bit
    k = np.ones(5) / 5
    sp_s = np.convolve(np.pad(sp, 2, mode='edge'), k, 'valid')
    # heights
    htop, hs, zl = cues['htop'], cues['hs'], cues['zl']
    if H is None:
        if len(htop) >= 5: H = float(np.percentile(htop[:, 1], 70))
        elif len(zl) >= 5: H = float(np.percentile(zl[:, 1], 80) + 0.12)
        else: H = 1.70
    Hl = float(np.percentile(zl[:, 1], 80)) if len(zl) >= 5 else H - 0.12
    Hs = float(np.percentile(hs[:, 1], 70)) if len(hs) >= 5 else 0.82 * H
    def window_rel(t):
        vals = []
        for arr, ref in ((htop, H), (zl, Hl), (hs, Hs)):
            if len(arr) == 0: continue
            m = np.abs(arr[:, 0] - t) < 0.3e9
            if m.any(): vals.append(np.median(arr[m, 1]) / ref)
        return np.median(vals) if vals else np.nan
    rel = np.array([window_rel(t) for t in grid])
    # src
    ts = cues['ts']; kinds = cues['kinds']
    tc = np.sort(ts[kinds == 'cam']); tl = np.sort(ts[kinds == 'lid'])
    def near(arr, t, tol):
        if len(arr) == 0: return False
        k = np.searchsorted(arr, t)
        return any(0 <= kk < len(arr) and abs(arr[kk] - t) <= tol for kk in (k - 1, k))
    src = []
    for t in grid:
        c = near(tc, t, 50_000_000); l = near(tl, t, 75_000_000)
        src.append('both' if c and l else 'cam' if c else 'lidar' if l else 'interp')
    # pose with hysteresis
    pose = []; cur = 'stand'
    relf = rel.copy()
    # fill nan rel by nearest
    if np.isnan(relf).all(): relf[:] = 1.0
    else:
        idx = np.where(~np.isnan(relf))[0]
        relf = np.interp(np.arange(len(relf)), idx, relf[idx])
    for i in range(len(grid)):
        if relf[i] < 0.68: p = 'squat'
        elif relf[i] < 0.80 and sp_s[i] < 0.3: p = 'bend' if cur in ('bend', 'squat') or relf[i] < 0.76 else cur
        elif sp_s[i] > (0.30 if cur == 'walk' else 0.45): p = 'walk'
        else: p = 'stand'
        pose.append(p); cur = p
    # remove pose blips shorter than 0.4 s
    pose = np.array(pose)
    for it in range(2):
        i = 0
        while i < len(pose):
            j = i
            while j < len(pose) and pose[j] == pose[i]: j += 1
            if j - i < 8 and i > 0 and j < len(pose):
                pose[i:j] = pose[i - 1]
            i = j
    # heading
    face = cues['face']
    hd = np.full(len(grid), np.nan)
    for i, t in enumerate(grid):
        if sp_s[i] > 0.35:
            hd[i] = np.degrees(np.arctan2(X[i, 3], X[i, 2]))
        elif len(face):
            m = np.abs(face[:, 0] - t) < 0.6e9
            if m.sum() >= 3:
                a, R = circ_mean(face[m, 1], face[m, 2])
                if R > 0.6 and face[m, 2].sum() > 1.0: hd[i] = a
    # fill: forward then backward
    last = np.nan
    for i in range(len(hd)):
        if np.isnan(hd[i]): hd[i] = last
        else: last = hd[i]
    nxt = np.nan
    for i in range(len(hd) - 1, -1, -1):
        if np.isnan(hd[i]): hd[i] = nxt
        else: nxt = hd[i]
    if np.isnan(hd).all(): hd[:] = 180.0  # facing the rig by default
    # facing default for never-observed: towards camera
    # circular smoothing (0.5 s)
    hs_ = np.zeros_like(hd)
    for i in range(len(hd)):
        lo, hi = max(i - 5, 0), min(i + 6, len(hd))
        hs_[i] = circ_mean(hd[lo:hi], np.ones(hi - lo))[0]
    return dict(grid=grid, X=X, speed=sp_s, heading=hs_, pose=pose, src=np.array(src), rel=rel, H=H, Hl=Hl, seg=seg)
