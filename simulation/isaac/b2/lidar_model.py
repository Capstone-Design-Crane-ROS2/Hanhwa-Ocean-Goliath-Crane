"""LiDAR sensor model for the 2nd-release site: the site's background is the measured one, objects are Isaac's.

The site itself is photographed for the camera (plate) and, here, measured for the LiDAR: b2/lidar_bg.npz holds,
per beam of the OS1 grid (3600 columns x 128 channels), how often the original sensor got a return off the empty
site, the median range and its spread (built by b2/lidar_bg.py from the other static bags, leave-one-out).

Per revolution (Isaac points in the sensor frame, same beam order as the recordings):
  * a beam whose Isaac return lies in a GT box (the box moved to the revolution's stamp) keeps Isaac's point, with
    the original's range noise, unless the measured background is clearly in front of it (occlusion);
  * every other beam draws from the measured background: a return with the beam's return probability, at the
    median range plus the beam's noise. This brings the original's range-dependent ground drop-out, its far
    structures and the absence of crane self-returns into the Isaac bags.
S10 (the crane drives, the sensor rides with it): ground and crane beams keep their sensor-frame model (flat ground
looks the same from a sensor that slides along it, the crane moves with the sensor); structure points are moved by
the crane travel and re-binned into the beam grid (nearest wins); beams left without a background point fall back
to Isaac's own return with the beam's return probability.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import scene_lib as sl  # noqa: E402

BG = os.path.join(HERE, "lidar_bg.npz")
N_COL, N_CH = 3600, 128
OBJ_SIGMA = 0.018  # original range spread on hard surfaces (median per-beam spread of the background)


def boxes_mask(P_world, scene, t_s, margin=0.15):
    m = np.zeros(len(P_world), bool)
    for o in scene["objects"]:
        c = np.asarray(o["box_corners_world"], float).copy()
        if o.get("motion"):
            dx, dy = sl.motion_offset(o, t_s, scene)
            c[:, 0] += dx
            c[:, 1] += dy
        ctr = c[:4, :2].mean(0)
        e0, e1 = c[1, :2] - c[0, :2], c[3, :2] - c[0, :2]
        L0, L1 = np.linalg.norm(e0), np.linalg.norm(e1)
        d = P_world[:, :2] - ctr
        a0, a1 = np.abs(d @ (e0 / L0)), np.abs(d @ (e1 / L1))
        m |= (a0 <= L0 / 2 + margin) & (a1 <= L1 / 2 + margin) & (P_world[:, 2] >= c[:, 2].min() - 0.05) & (P_world[:, 2] <= c[:, 2].max() + margin)
    return m


class LidarModel:
    def __init__(self, scene, rig, log=print):
        z = np.load(BG)
        bags = list(z["bags"])
        use = [i for i, b in enumerate(bags) if b != scene["bag_name"]]  # leave-one-out
        valid, ret = z["valid"][use].astype(np.int64).sum(0), z["ret"][use].astype(np.int64).sum(0)
        med = np.where(z["ret"][use] > 0, z["med"][use], np.nan)
        spr = np.where(z["ret"][use] > 1, z["spr"][use], np.nan)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.med = np.nan_to_num(np.nanmedian(med, 0)).astype(np.float64)
            self.sig = np.clip(np.nan_to_num(np.nanmedian(spr, 0), nan=OBJ_SIGMA), 0.004, 0.10)
        self.known = valid > 0
        self.p = np.where(self.known, ret / np.maximum(valid, 1), 0.0)
        self.dirs = z["dirs"].astype(np.float64)
        self.scene, self.rig, self.log = scene, rig, log
        L = rig["lidar"]
        self.R, self.T0 = sl.quat_to_mat(L["q_xyzw"]), np.asarray(L["t"], float)
        self.moves = bool(scene.get("crane_motion"))
        if self.moves:
            self._prepare_moving()
        log(f"lidar model: measured background from {len(use)} bags (leave-one-out), {int(self.known.sum())} beams observed, "
            f"mean return probability {self.p[self.known].mean():.3f}{', crane travel re-binning' if self.moves else ''}")

    # ------------------------------------------------------------------ S10
    def _prepare_moving(self):
        d = self.dirs
        n = len(d)
        el = np.arcsin(np.clip(d[:, 2], -1, 1))
        az = np.arctan2(d[:, 1], d[:, 0])
        ok = np.linalg.norm(d, axis=1) > 0.5
        ch = np.arange(n) % N_CH
        col = np.arange(n) // N_CH
        self.el_ch = np.array([np.median(el[ok & (ch == c)]) for c in range(N_CH)])
        # azimuth per column (+ a per-channel offset): fit az = a0 + s * col + off[ch] on the observed beams
        u = np.unwrap(np.array([np.angle(np.mean(np.exp(1j * az[ok & (col == c)]))) if (ok & (col == c)).any() else np.nan
                                for c in range(N_COL)]))
        cc_ = np.arange(N_COL)
        g = np.isfinite(u)
        self.az_s, self.az_0 = np.polyfit(cc_[g], u[g], 1)
        res = np.angle(np.exp(1j * (az - (self.az_0 + self.az_s * col))))
        self.az_off = np.array([np.median(res[ok & (ch == c)]) for c in range(N_CH)])
        P = d * self.med[:, None]
        W = P @ self.R.T + self.T0
        cs = np.load(os.path.join(HERE, "crane_sensor_vox.npy")).astype(float)
        cw = cs @ self.R.T + self.T0
        keep = (cw[:, 2] > 0.3) & (np.linalg.norm(cs, axis=1) < 45) & (cw[:, 0] - 156.0 < 1.0)
        keys = set()
        for k in np.floor(cs[keep] / 0.3).astype(np.int64).tolist():
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        keys.add((k[0] + dx, k[1] + dy, k[2] + dz))
        kk = np.floor(P / 0.3).astype(np.int64)
        crane = np.array([tuple(k) in keys for k in kk.tolist()]) & (self.med > 0.1)
        ground = (W[:, 2] < 0.25) & (self.med > 0.1)
        self.fixed = crane | ground | ~self.known
        self.mov_src = np.nonzero(self.known & ~self.fixed & (self.med > 0.1))[0]
        self.log(f"lidar model S10: {int(crane.sum())} crane beams, {int(ground.sum())} ground beams fixed in the sensor frame, "
                 f"{len(self.mov_src)} structure beams re-binned; azimuth step {np.degrees(self.az_s):.4f} deg/column")

    def _bin(self, P):
        r = np.linalg.norm(P, axis=1)
        el = np.arcsin(np.clip(P[:, 2] / np.maximum(r, 1e-9), -1, 1))
        az = np.arctan2(P[:, 1], P[:, 0])
        ch = np.abs(el[:, None] - self.el_ch[None]).argmin(1)
        col = np.round(np.angle(np.exp(1j * (az - self.az_off[ch] - self.az_0))) / self.az_s).astype(np.int64) % N_COL
        return col * N_CH + ch, r

    def _background(self, tr):
        """Background (range, p, sigma, direction) per beam at crane travel tr (static sensor: the beam model itself)."""
        if not self.moves or abs(tr) < 1e-6:
            return self.med, self.p, self.sig, self.dirs, self.known
        med, p, sig, dirs, known = self.med.copy(), self.p.copy(), self.sig.copy(), self.dirs.copy(), self.known.copy()
        src = self.mov_src
        shift = self.R.T @ np.array([tr, 0.0, 0.0])
        Q = self.dirs[src] * self.med[src, None] - shift
        tgt, r = self._bin(Q)
        # cleared: moving beams lose their old background; fixed beams keep theirs unless a structure lands in front
        med[src], p[src], known[src] = 0.0, 0.0, False
        order = np.argsort(-r)  # nearest written last wins
        tgt, r, s_ = tgt[order], r[order], src[order]
        front = ~self.fixed[tgt] | (r < self.med[tgt] - 0.3) | (self.med[tgt] < 0.1)
        tgt, r, s_ = tgt[front], r[front], s_[front]
        med[tgt], p[tgt], sig[tgt], known[tgt] = r, self.p[s_], self.sig[s_], True
        dirs[tgt] = (self.dirs[s_] * self.med[s_, None] - shift) / r[:, None]
        return med, p, sig, dirs, known

    # ------------------------------------------------------------------ per revolution
    def apply(self, pts, t_ns):
        pts = np.asarray(pts, np.float64)
        n = len(pts)
        if n != len(self.dirs):
            return pts.astype(np.float32)
        t_s = t_ns * 1e-9
        tr = sl.crane_travel(self.scene, t_s)
        T = self.T0 + np.array([tr, 0.0, 0.0])
        rng = np.random.default_rng(int(t_ns) % (2 ** 32))
        r_i = np.linalg.norm(pts, axis=1)
        hit = r_i > 0.1
        obj = hit & boxes_mask(pts @ self.R.T + T, self.scene, t_s)
        med, p, sig, dirs, known = self._background(tr)
        draw = rng.random(n)
        bg = known & (draw < p) & (med > 0.1)
        use_obj = obj & ~(bg & (med < r_i - 0.3))  # the measured background in front hides the object
        out = np.zeros((n, 3))
        noise = rng.standard_normal(n)
        b = bg & ~use_obj
        out[b] = dirs[b] * (med[b] + sig[b] * noise[b])[:, None]
        o = use_obj
        out[o] = pts[o] * ((r_i[o] + OBJ_SIGMA * noise[o]) / r_i[o])[:, None]
        # beams the original never observed off the empty site (rare) and S10 holes: Isaac's return, thinned
        f = hit & ~known & ~use_obj
        if self.moves:
            f &= draw < np.where(self.p > 0, self.p, 0.5)
        out[f] = pts[f]
        return out.astype(np.float32)
