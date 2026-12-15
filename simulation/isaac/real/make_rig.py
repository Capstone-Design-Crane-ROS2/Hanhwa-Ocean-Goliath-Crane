"""World frame for the 2026-11-19 real-sensor recordings (real/rig_real.json).

world: origin on the ground directly below the LiDAR origin, +z = ground normal (up),
+x = camera viewing direction projected on the ground, +y = left (right-handed).
  p_world = R_wl @ p_lidar + t_wl
Camera pose is given as camera centre in world and R_wc (columns = optical x right, y down, z forward in world).
"""
import json, os
import numpy as np
# paths: folders of this repository unless set in the environment (see README)
_BAGS_REAL = os.environ.get("CAPSTONE_BAGS_REAL", os.path.join(os.path.expanduser("~"), "Downloads", "rosbag_20261119", "캡스톤디자인2_ROSbag_실측_20261119"))
D = os.path.dirname(os.path.abspath(__file__))
SRC = _BAGS_REAL
cal = json.load(open(os.path.join(SRC, "S01_제자리_서있기", "real_20261119_150530_s01_standing", "calibration", "calibration.json"), encoding="utf-8"))
R = np.array(cal["extrinsic_lidar_to_camera"]["R"]); t = np.array(cal["extrinsic_lidar_to_camera"]["t"])
U, _, Vt = np.linalg.svd(R); R = U @ Vt  # re-orthonormalise
g = cal["ground_plane_in_lidar_frame"]; n = np.array(g["normal"]); n /= np.linalg.norm(n); d = g["d"]
f = R[2]                      # camera +z (forward) in lidar coords
x = f - f.dot(n) * n; x /= np.linalg.norm(x)
y = np.cross(n, x)
R_wl = np.stack([x, y, n]); t_wl = np.array([0, 0, d])
c_l = -R.T @ t
C = R_wl @ c_l + t_wl
R_wc = R_wl @ R.T
pitch = np.degrees(np.arcsin(-R_wc[2, 2]))
K = cal["camera"]["K"]
rig = dict(world="ground frame: origin below LiDAR, z up, x = camera forward on ground, y left",
           R_wl=R_wl.tolist(), t_wl=t_wl.tolist(),
           camera=dict(width=1280, height=720, K=K, centre_world=C.tolist(), R_wc=R_wc.tolist(), pitch_down_deg=float(pitch),
                       frame_id="camera_color_optical_frame"),
           lidar=dict(frame_id="livox_frame", origin_world=t_wl.tolist(), model="Livox MID-360"),
           extrinsic_lidar_to_camera=dict(R=cal["extrinsic_lidar_to_camera"]["R"], t=t.tolist()))
json.dump(rig, open(os.path.join(D, "rig_real.json"), "w"), indent=1)
print("camera centre world", C.round(3), "pitch down", round(pitch, 2), "deg")
print("lidar origin world", t_wl)
