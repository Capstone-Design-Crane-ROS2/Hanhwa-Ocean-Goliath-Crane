import sys, os, json, glob
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pylib'))
import numpy as np
# paths: folders of this repository unless set in the environment (see README)
_ISAAC_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
_BAGS_REAL = os.environ.get("CAPSTONE_BAGS_REAL", os.path.join(os.path.expanduser("~"), "Downloads", "rosbag_20261119", "캡스톤디자인2_ROSbag_실측_20261119"))
ROOT = _BAGS_REAL
OUT = os.path.dirname(os.path.abspath(__file__))
RIG = json.load(open(os.path.join(_ISAAC_DIR, "real", "rig_real.json")))
R_wl = np.array(RIG['R_wl']); t_wl = np.array(RIG['t_wl'])
K = np.array(RIG['camera']['K']); Kinv = np.linalg.inv(K)
R_wc = np.array(RIG['camera']['R_wc']); C_w = np.array(RIG['camera']['centre_world'])
R_cl = np.array(RIG['extrinsic_lidar_to_camera']['R']); t_cl = np.array(RIG['extrinsic_lidar_to_camera']['t'])
W, H = 1280, 720

def scenarios():
    out = []
    for d in sorted(os.listdir(ROOT)):
        if not d.startswith('S0'): continue
        sub = [b for b in os.listdir(os.path.join(ROOT, d)) if os.path.isdir(os.path.join(ROOT, d, b))]
        out.append((d, sub[0], os.path.join(ROOT, d, sub[0])))
    return out

def read_csv(path):
    import csv
    with open(path, encoding='utf-8') as f:
        return list(csv.DictReader(f))

def read_pcd(path):
    with open(path, 'rb') as f:
        hdr = {}
        while True:
            line = f.readline().decode('ascii', 'ignore').strip()
            k, *v = line.split()
            hdr[k] = v
            if k == 'DATA': break
        data = f.read()
    fields = hdr['FIELDS']; sizes = list(map(int, hdr['SIZE'])); types = hdr['TYPE']; counts = list(map(int, hdr.get('COUNT', ['1'] * len(fields))))
    n = int(hdr['POINTS'][0])
    tmap = {('F', 4): 'f4', ('F', 8): 'f8', ('U', 1): 'u1', ('U', 2): 'u2', ('U', 4): 'u4', ('U', 8): 'u8', ('I', 1): 'i1', ('I', 2): 'i2', ('I', 4): 'i4', ('I', 8): 'i8'}
    dt = np.dtype([(fn, '<' + tmap[(ty, sz)]) for fn, sz, ty in zip(fields, sizes, types)])
    return np.frombuffer(data[:n * dt.itemsize], dtype=dt, count=n)

def lidar_to_world(p):
    return p @ R_wl.T + t_wl

def world_to_cam(pw):  # camera optical coords
    return (pw - C_w) @ R_wc

def project_world(pw):
    pc = world_to_cam(np.atleast_2d(pw))
    z = pc[:, 2]
    uv = pc @ K.T
    uv = uv[:, :2] / np.maximum(z[:, None], 1e-6)
    return uv, z

def pixel_ray_world(u, v):
    d = Kinv @ np.array([u, v, 1.0])
    return R_wc @ d

def pixel_to_ground(u, v, zg=0.0):
    d = pixel_ray_world(u, v)
    if d[2] >= -1e-6: return None
    s = (zg - C_w[2]) / d[2]
    return C_w + s * d

# ---- per-timestamp rig pose (rig moved during S01 / start of S02) ----
# rig frame = static frame of rig_real.json. p_world = Rz(yaw(t)) @ p_rig + [dx, dy, 0]
RIG_POSE_PATH = os.path.join(_ISAAC_DIR, "real", "rig_pose.json")
_RP = None
def _load_rp():
    global _RP
    if _RP is None:
        path = RIG_POSE_PATH if os.path.exists(RIG_POSE_PATH) else os.path.join(OUT, 'rig_pose_interim.json')
        if os.path.exists(path):
            J = json.load(open(path))
            E = J['poses'] if isinstance(J, dict) and 'poses' in J else (J['entries'] if isinstance(J, dict) and 'entries' in J else J)
            E = sorted(E, key=lambda e: e['t_ns'])
            _RP = (np.array([e['t_ns'] for e in E], np.int64), np.array([[e['yaw_deg'], e['dx'], e['dy']] for e in E], float))
        else:
            _RP = (np.zeros(0, np.int64), np.zeros((0, 3)))
    return _RP

def rig_pose(t):
    """(yaw_deg, dx, dy) at time t_ns; zero outside the listed range."""
    T, V = _load_rp()
    if len(T) == 0 or t < T[0] - 1e8 or t > T[-1] + 1e8: return 0.0, 0.0, 0.0
    if t <= T[0]: return tuple(V[0])
    if t >= T[-1]: return tuple(V[-1])
    k = np.searchsorted(T, t); a = (t - T[k - 1]) / (T[k] - T[k - 1])
    return tuple((1 - a) * V[k - 1] + a * V[k])

def _Rz(yaw):
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw)); return np.array([[c, -s], [s, c]])

def rig_to_world_xy(xy, t):
    y, dx, dy = rig_pose(t)
    if y == 0 and dx == 0 and dy == 0: return np.asarray(xy, float)
    return np.asarray(xy, float) @ _Rz(y).T + np.array([dx, dy])

def world_to_rig_xy(xy, t):
    y, dx, dy = rig_pose(t)
    if y == 0 and dx == 0 and dy == 0: return np.asarray(xy, float)
    return (np.asarray(xy, float) - np.array([dx, dy])) @ _Rz(y)

def rig_to_world_cov(R, t):
    y = rig_pose(t)[0]
    if y == 0: return R
    Rz = _Rz(y); return Rz @ R @ Rz.T
