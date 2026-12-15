"""Camera detections -> world ground measurements (+ covariance, height, pose cues)."""
from common import *

H_DEF = 1.70

def ray_plane(u, v, z):
    return pixel_to_ground(u, v, z)

def cov_from(f, u, v, z, su, sv, sz):
    p0 = f(u, v, z)
    if p0 is None: return None, None
    J = []
    for du, dv, dz in ((su, 0, 0), (0, sv, 0), (0, 0, sz)):
        p1 = f(u + du, v + dv, z + dz)
        if p1 is None: return p0, None
        J.append(p1[:2] - p0[:2])
    J = np.array(J)
    return p0, J.T @ J

def head_top_z(G, u, v):
    """height of point on ray (u,v) closest to vertical line through ground point G."""
    d = pixel_ray_world(u, v); d = d / np.linalg.norm(d)
    # minimise horizontal distance between C + s d and G
    dh = d[:2]; s = np.dot(G[:2] - C_w[:2], dh) / max(np.dot(dh, dh), 1e-9)
    return C_w[2] + s * d[2]

def det_measure(r, H=H_DEF):
    """returns dict with xy, cov, method, height estimate, pose cues."""
    x1, y1, x2, y2 = [float(v) for v in r['box']]
    kp = r['kp']
    ok = lambda i, c=0.5: kp[i, 2] > c
    tb = y2 > 712; tt = y1 < 3; ts = x1 < 3 or x2 > 1277
    meth = None; G = cov = None
    if ok(15) and ok(16) and not tb and abs(kp[15, 1] - kp[16, 1]) < 0.15 * (y2 - y1) + 5:
        u, v = kp[[15, 16], 0].mean(), kp[[15, 16], 1].mean()
        G, cov = cov_from(ray_plane, u, v, 0.07, 3.0, 4.0, 0.03); meth = 'ankle'
    elif not tb and (y2 - y1) > 25:
        u = 0.5 * (x1 + x2) if not ts else (kp[[i for i in range(17) if ok(i, 0.3)], 0].mean() if (kp[:, 2] > 0.3).any() else 0.5 * (x1 + x2))
        G, cov = cov_from(ray_plane, u, y2, 0.02, 4.0, 7.0, 0.04); meth = 'bbox'
    elif ok(5, 0.4) and ok(6, 0.4):
        u, v = kp[[5, 6], 0].mean(), kp[[5, 6], 1].mean()
        G, cov = cov_from(ray_plane, u, v, 0.815 * H, 4.0, 6.0, 0.07); meth = 'shoulder'
    elif any(ok(i, 0.4) for i in range(5)):
        hi = [i for i in range(5) if ok(i, 0.4)]
        u, v = kp[hi, 0].mean(), kp[hi, 1].mean()
        G, cov = cov_from(ray_plane, u, v, 0.93 * H, 5.0, 8.0, 0.08); meth = 'head'
    if G is None or cov is None: return None
    cov = cov + np.eye(2) * 0.10 ** 2
    # bbox-bottom & keypoint foot bias: feet are in front of body centre by ~5 cm along the viewing ray
    rng = np.hypot(*(G[:2] - C_w[:2]))
    if meth in ('ankle', 'bbox'):
        G = G.copy(); G[:2] += 0.06 * (G[:2] - C_w[:2]) / max(rng, 1e-6)
    # apparent height (top of box) if top not truncated and feet based
    htop = head_top_z(G, 0.5 * (x1 + x2), y1) if (not tt and meth in ('ankle', 'bbox')) else np.nan
    # shoulder / hip heights for pose
    hs = np.nan; hh = np.nan; hk = np.nan
    if meth in ('ankle', 'bbox'):
        if ok(5) and ok(6): hs = head_top_z(G, kp[[5, 6], 0].mean(), kp[[5, 6], 1].mean())
        if ok(11) and ok(12): hh = head_top_z(G, kp[[11, 12], 0].mean(), kp[[11, 12], 1].mean())
        if ok(13) and ok(14): hk = head_top_z(G, kp[[13, 14], 0].mean(), kp[[13, 14], 1].mean())
    # facing from shoulders (world, at shoulder height plane)
    face = np.nan; face_q = 0.0
    if ok(5) and ok(6):
        zs = hs if np.isfinite(hs) else 0.815 * H
        zs = float(np.clip(zs, 0.6, 1.6))
        Ls = ray_plane(kp[5, 0], kp[5, 1], zs); Rs = ray_plane(kp[6, 0], kp[6, 1], zs)
        if Ls is not None and Rs is not None:
            l = Ls[:2] - Rs[:2]
            wdt = np.linalg.norm(l)
            if 0.12 < wdt < 0.7:
                f = np.array([l[1], -l[0]])
                face = float(np.degrees(np.arctan2(f[1], f[0])))
                face_q = float(min(kp[5, 2], kp[6, 2]) * min(wdt / 0.35, 1.0))
                # nose visibility consistency: visible face -> facing camera
                tocam = C_w[:2] - G[:2]
                fv = np.array([np.cos(np.radians(face)), np.sin(np.radians(face))])
                nose = kp[0, 2] > 0.6 and kp[1, 2] > 0.5 and kp[2, 2] > 0.5
                if nose and np.dot(fv, tocam) < 0:
                    face_q *= 0.3
    return dict(xy=G[:2].copy(), cov=cov, meth=meth, rng=rng, htop=htop, hs=hs, hh=hh, hk=hk, face=face, face_q=face_q,
                tb=tb, tt=tt, ts=ts)
