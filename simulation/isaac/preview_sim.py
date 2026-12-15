"""Isaac-free preview: ray-casts the scene proxies with numpy and records a bag with the same
protocol as run_isaac.py. Use it to check sensor poses, box placement and the bag pipeline
before spending GPU time, and as a reference when comparing Isaac output.

  python preview_sim.py scenes/cap02_row_sweep_3p_1_50_s04_x005.0m_run01.json --out out/preview
  python preview_sim.py scenes/<bag>.json --frames 2 --stabilize 0   # quick run

The world is a flat ground plane plus one cuboid per GT object; the real recordings also contain
buildings, the crane and other set dressing that are not part of the GT.
"""
import argparse
import os

import numpy as np

import scene_lib as sl

CLASS_RGB = {"vehicle": (60, 120, 214), "person": (235, 104, 52), "two_wheeler": (27, 175, 122),
             "static_obstacle": (237, 161, 0), "ignore": (140, 148, 156)}


class Raycaster:
    def __init__(self, scene):
        self.boxes = []
        for o in scene["objects"]:
            p = o["proxy"]
            yaw = np.radians(p["yaw_deg"])
            Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
            self.boxes.append((np.array(p["center"]), Rz, np.array(p["size"]) / 2, o["super_label"]))

    def cast(self, origin, dirs, max_range):
        """origin (3,), dirs (N,3) unit, world frame -> distance (N,), hit id (-2 none, -1 ground, i box), normal (N,3)."""
        n = len(dirs)
        t = np.full(n, np.inf)
        hit = np.full(n, -2)
        normal = np.zeros((n, 3))
        dz = dirs[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            tg = np.where(dz < -1e-9, -origin[2] / dz, np.inf)
        m = tg < t
        t[m], hit[m], normal[m] = tg[m], -1, (0, 0, 1)
        for i, (c, R, h, _) in enumerate(self.boxes):
            o = R.T @ (origin - c)
            d = dirs @ R
            with np.errstate(divide="ignore", invalid="ignore"):
                inv = 1.0 / d
                t1, t2 = (-h - o) * inv, (h - o) * inv
            tmin = np.minimum(t1, t2)
            tmax = np.maximum(t1, t2)
            tn = np.nanmax(tmin, axis=1)
            tf = np.nanmin(tmax, axis=1)
            ok = (tn <= tf) & (tf > 0) & (tn > 0) & (tn < t)
            if ok.any():
                t[ok], hit[ok] = tn[ok], i
                ax = np.nanargmax(tmin[ok], axis=1)
                nl = np.zeros((ok.sum(), 3))
                nl[np.arange(len(ax)), ax] = -np.sign(d[ok][np.arange(len(ax)), ax])
                normal[ok] = nl @ R.T
        far = t > max_range
        t[far], hit[far] = np.inf, -2
        return t, hit, normal


class PreviewSensors:
    def __init__(self, scene, cam_scale=0.5):
        self.rc = Raycaster(scene)
        L, C = scene["rig"]["lidar"], scene["rig"]["camera"]
        self.L, self.C = L, C
        self.RL, self.TL = sl.quat_to_mat(L["q_xyzw"]), np.array(L["t"])
        el = np.radians(L.get("beam_elevations_deg") or np.linspace(*L["elevation_deg"], L["channels"]))
        cols = L["points_per_msg"] // L["channels"]
        self.sector_dirs = []
        for start in (0.0, -120.0, 120.0):  # sector order observed in the recordings
            az = np.radians(start + np.arange(cols) * 120.0 / cols)
            E, A = np.meshgrid(el, az)  # columns x channels, like the recorded buffer
            d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)
            self.sector_dirs.append(d)
        # camera rays (USD camera: -Z forward, +Y up)
        W, H = int(C["width"] * cam_scale), int(C["height"] * cam_scale)
        fx, cx, fy, cy = C["K"][0] * cam_scale, C["K"][2] * cam_scale, C["K"][4] * cam_scale, C["K"][5] * cam_scale
        u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
        d = np.stack([(u - cx) / fx, -(v - cy) / fy, -np.ones_like(u)], -1).reshape(-1, 3)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        self.cam_dirs = d @ sl.quat_to_mat(C["q_xyzw"]).T
        self.cam_o, self.cam_wh, self.cam_scale = np.array(C["t"]), (W, H), cam_scale
        self._img = None
        self.scene = scene
        self.base = [b[0].copy() for b in self.rc.boxes]

    def set_time(self, t_ns):
        """Move dynamic objects to their pose at sim time t_ns."""
        moved = False
        for i, o in enumerate(self.scene["objects"]):
            if o.get("moving"):
                dx, dy = sl.motion_offset(o, t_ns * 1e-9, self.scene)
                c, R, h, sup = self.rc.boxes[i]
                self.rc.boxes[i] = (self.base[i] + [dx, dy, 0.0], R, h, sup)
                moved = True
        if moved:
            self._img = None

    def lidar(self, sector):
        ds = self.sector_dirs[sector]
        t, hit, _ = self.rc.cast(self.TL, ds @ self.RL.T, self.L["max_range_m"])
        ok = np.isfinite(t)
        return (ds[ok] * t[ok, None]).astype(np.float32)

    def rgb(self):
        if self._img is not None:  # render again only after objects moved
            return self._img
        t, hit, nrm = self.rc.cast(self.cam_o, self.cam_dirs, 400.0)
        W, H = self.cam_wh
        img = np.zeros((len(t), 3))
        sky = hit == -2
        img[sky] = (205, 222, 238)
        g = hit == -1
        p = self.cam_o + self.cam_dirs[g] * t[g, None]
        grid = (np.abs((p[:, 0] - 398.884) % 5 - 2.5) > 2.45) | (np.abs(p[:, 1] % 5 - 2.5) > 2.45)
        shade = np.clip(1.0 - t[g] / 600, 0.6, 1)[:, None]
        img[g] = np.where(grid[:, None], (150, 150, 150), (214, 214, 210)) * shade
        light = np.array([0.4, 0.3, 0.86])
        for i, (_, _, _, sup) in enumerate(self.rc.boxes):
            m = hit == i
            lam = np.clip(nrm[m] @ light, 0, 1)[:, None] * 0.6 + 0.4
            img[m] = np.array(CLASS_RGB.get(sup, CLASS_RGB["ignore"])) * lam
        img = img.reshape(H, W, 3).clip(0, 255).astype(np.uint8)
        k = int(round(1 / self.cam_scale))
        self._img = np.repeat(np.repeat(img, k, 0), k, 1)
        return self._img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene")
    ap.add_argument("--out", default=None, help="bag directory (default out/<bag>_preview)")
    ap.add_argument("--frames", type=int, default=None, help="measurement frames (default from scene)")
    ap.add_argument("--stabilize", type=int, default=None, help="stabilising frames (default from rig)")
    a = ap.parse_args()

    scene = sl.load_scene(a.scene)
    if a.frames is not None:
        scene["rig"]["protocol"]["measurement_frames"] = a.frames
    if a.stabilize is not None:
        scene["rig"]["protocol"]["stabilize_frames"] = a.stabilize
    out = a.out or os.path.join("out", scene["bag_name"] + "_preview")
    sens = PreviewSensors(scene)
    print(f"preview {scene['bag_name']} -> {out}")
    rec = sl.Recorder(scene, out)
    rec.run(sens.lidar, sens.rgb, pose_fn=sens.set_time)
    print("done:", {k: v for k, v in rec.w.counts.items()})


if __name__ == "__main__":
    main()
