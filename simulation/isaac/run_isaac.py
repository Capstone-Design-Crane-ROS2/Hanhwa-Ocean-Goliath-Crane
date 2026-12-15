"""Rebuild a capstone scene in NVIDIA Isaac Sim 4.2 and record a rosbag2 identical in layout to
the 2026-10-09 recordings (/point_cloud_A, /rgb, /camera_info, /tf_static, /clock, /eval/*).

Run with the Isaac Sim 4.2 conda env (pip install, isaacsim==4.2.0.2):
  conda activate env_isaacsim42
  python run_isaac.py scenes\\cap02_row_sweep_3p_1_50_s04_x005.0m_run01.json
  python run_isaac.py scenes\\<bag>.json --gui --frames 3 --stabilize 2     # watch a short run
  python run_isaac.py scenes\\<bag>.json --save-usd out\\<bag>.usda          # also save the built stage

Options worth knowing:
  --stage my_gallery.usd   open your own environment stage instead of the flat ground plane
  --assets assets.json     replace cuboid proxies with real USD models, keyed by object_class
  --lidar-config NAME      RTX lidar profile (default OS1_REV6_128ch10hz3600res_capstone, see lidar_configs/)

Notes for this machine:
  * Isaac is started with isaac42_capstone.kit (copied into isaacsim/apps on first run). The stock
    omni.isaac.sim.python.kit crashes here at start-up; the trimmed kit runs on D3D12.
  * The lidar profile lives in ./lidar_configs and is added to app.sensors.nv.lidar.profileBaseFolder.
"""
import argparse
import filecmp
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("scene", help="scenes/<bag>.json from make_scenes.py")
ap.add_argument("--out", default=None, help="output bag directory (default out/<bag>_isaac)")
ap.add_argument("--gui", action="store_true", help="show the Isaac Sim window (default headless)")
ap.add_argument("--stage", default=None, help="USD environment to open instead of building a ground plane")
ap.add_argument("--assets", default=None, help="JSON {object_class: usd_path} to use real models instead of cuboids")
ap.add_argument("--lidar-config", default="OS1_REV6_128ch10hz3600res_capstone")
ap.add_argument("--frames", type=int, default=None, help="measurement frames (default from scene)")
ap.add_argument("--stabilize", type=int, default=None, help="stabilising frames (default from rig)")
ap.add_argument("--warmup", type=int, default=60, help="max steps to wait for first sensor data")
ap.add_argument("--save-usd", default=None, help="export the built stage to this .usd/.usda path")
ap.add_argument("--keep-open", action="store_true", help="with --gui: leave the window open after recording")
ap.add_argument("--look", default="photoreal", choices=["photoreal", "basic"],
                help="photoreal: textured shipyard, NVIDIA/Blender assets (default); basic: cuboid proxies")
ap.add_argument("--render", default="rtx", choices=["rtx", "pt"], help="rtx real-time (default) or path tracing")
ap.add_argument("--sun", type=float, default=1335.0, help="sun intensity (photoreal)")
ap.add_argument("--sky", type=float, default=80.0, help="sky dome intensity (photoreal)")
ap.add_argument("--sun-el", type=float, default=54.0, help="sun elevation in degrees (fitted to the S2 worker shadow)")
ap.add_argument("--sun-az", type=float, default=-97.0, help="sun azimuth in the eval frame, degrees CCW from +x")
ap.add_argument("--rtx", action="append", default=[], metavar="KEY=VALUE",
                help="extra carb render setting, e.g. /rtx/indirectDiffuse/scalingFactor=2 (repeatable)")
ap.add_argument("--pr-set", action="append", default=[], metavar="NAME=VALUE",
                help="override a photoreal/scene_build.py constant, e.g. HANGAR_GLOW=80 (repeatable, python literal)")
ap.add_argument("--stream", action="store_true",
                help="like --view, and also served over WebRTC: open http://<this PC>:8211/streaming/webrtc-client?server=<this PC>")
ap.add_argument("--http-port", type=int, default=8211, help="--stream: web page port (change it when another Isaac already streams)")
ap.add_argument("--signal-port", type=int, default=49100, help="--stream: WebRTC signalling port; open the page with &signalPort=<this>")
ap.add_argument("--media-port", type=int, default=0, help="--stream: fixed UDP media port (needed when a second Isaac streams on this PC)")
ap.add_argument("--ui-test", default=None, metavar="DIR", help="with --view: drive the panel automatically, capture the window, then exit")
ap.add_argument("--demo", default=None, metavar="DIR", help="with --view: play the scripted panel tour (photoreal/demo_tour.py), capture every window frame, then exit")
ap.add_argument("--snapshot", default=None, help="save the first camera image to this PNG and exit")
ap.add_argument("--snapshot-t", type=float, default=None, help="with --snapshot: pose the movers at this sim time (s) first")
ap.add_argument("--shot-cam", default=None, metavar="EX,EY,EZ,TX,TY,TZ",
                help="with --snapshot: look from eye to target (eval frame) instead of the recording camera")
ap.add_argument("--risk-overlay", default=None, metavar="JSON",
                help="draw risk-zone bands and per-object level frames (risk_viz/overlay.py); optional t_s poses movers for --snapshot")
ap.add_argument("--risk-live", action="store_true", help="with --view: risk bands + per-object frames coloured by the risk time line, plus a level window")
ap.add_argument("--risk-video", default=None, metavar="DIR", help="render the scene's risk time line to DIR/frame_XXXX.jpg (10 fps) with --shot-cam, then exit")
ap.add_argument("--noise-test", default=None, metavar="JSON", help="measure frame-to-frame image noise of the still scene and exit")
ap.add_argument("--view", action="store_true",
                help="open the window and play the scene (moving objects loop, LiDAR points drawn) without recording")
args = ap.parse_args()
viewer_flags = [a for a in sys.argv[2:]]  # kept so the control panel can reopen this viewer after a recording
sys.argv = [sys.argv[0]]  # SimulationApp forwards unknown argv entries to Kit

# --------------------------------------------------------------------------- launch
apps_dir = os.path.join(os.path.dirname(sys.executable), "Lib", "site-packages", "isaacsim", "apps")
kit_src = os.path.join(HERE, "isaac42_capstone.kit")
kit_dst = os.path.join(apps_dir, "isaac42_capstone.kit")
if os.path.isdir(apps_dir) and (not os.path.exists(kit_dst) or not filecmp.cmp(kit_src, kit_dst, shallow=False)):
    shutil.copyfile(kit_src, kit_dst)  # the kit's ${app} paths only resolve from inside isaacsim/apps
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

from isaacsim import SimulationApp  # noqa: E402

if args.stream:
    args.view = True  # the stream mirrors the app window, so it needs a real window with its UI
if args.view:
    args.gui = True
launch = {"headless": not args.gui, "renderer": "RayTracedLighting", "width": 1280, "height": 720}
if args.stream:
    launch.update(width=1920, height=1080, window_width=1920, window_height=1080, hide_ui=False)
simulation_app = SimulationApp(launch, experience=kit_dst if os.path.exists(kit_dst) else "")
if args.stream:
    from omni.isaac.core.utils.extensions import enable_extension  # noqa: E402
    simulation_app.set_setting("/app/window/drawMouse", True)
    simulation_app.set_setting("/app/livestream/proto", "ws")
    simulation_app.set_setting("/exts/omni.services.transport.server.http/port", args.http_port)
    simulation_app.set_setting("/exts/omni.services.transport.server.http/allow_port_range", False)
    simulation_app.set_setting("/app/livestream/port", args.signal_port)
    if args.media_port:
        simulation_app.set_setting("/app/livestream/fixedHostPort", args.media_port)
    # exts/ holds a copy of the browser client whose signalling port comes from ?signalPort= (stock one is fixed to 49100)
    import omni.kit.app  # noqa: E402
    omni.kit.app.get_app().get_extension_manager().add_path(os.path.join(HERE, "exts"))
    enable_extension("omni.services.streamclient.webrtc-1.3.9")  # the patched copy; serves the browser client on --http-port
    enable_extension("omni.kit.livestream.webrtc")
    for _ in range(10):
        simulation_app.update()

import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.kit.commands  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from omni.isaac.core import World  # noqa: E402
from omni.isaac.core.objects import GroundPlane  # noqa: E402
from omni.isaac.core.utils.semantics import add_update_semantics  # noqa: E402
from omni.isaac.core.utils.stage import add_reference_to_stage, open_stage  # noqa: E402
from omni.isaac.sensor import Camera  # noqa: E402
from pxr import Gf, UsdGeom, UsdLux, UsdPhysics, Vt  # noqa: E402

import scene_lib as sl  # noqa: E402

COLORS = {"vehicle": [0.16, 0.47, 0.84], "person": [0.92, 0.41, 0.20], "two_wheeler": [0.11, 0.69, 0.48],
          "static_obstacle": [0.93, 0.63, 0.0], "ignore": [0.55, 0.58, 0.61]}


def log(*a):
    print("[capstone]", *a, flush=True)


def box_mesh(stage, path, center, size, yaw_deg, color):
    """Cuboid as a real Mesh: RTX lidar in 4.2 does not hit implicit UsdGeom.Cube prims, only meshes."""
    xf = UsdGeom.Xform.Define(stage, path)
    ops = UsdGeom.Xformable(xf)
    ops.AddTranslateOp().Set(Gf.Vec3d(*center))
    ops.AddRotateZOp().Set(float(yaw_deg))
    ops.AddScaleOp().Set(Gf.Vec3f(*size))
    m = UsdGeom.Mesh.Define(stage, path + "/mesh")
    pts = [(x, y, z) for z in (-0.5, 0.5) for y in (-0.5, 0.5) for x in (-0.5, 0.5)]
    faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in pts]))
    m.CreateFaceVertexCountsAttr(Vt.IntArray([4] * 6))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray([i for f in faces for i in f]))
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateDoubleSidedAttr(True)
    m.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*color)]))
    m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(-0.5, -0.5, -0.5), Gf.Vec3f(0.5, 0.5, 0.5)]))
    UsdPhysics.CollisionAPI.Apply(m.GetPrim())
    return xf.GetPrim()


def wxyz(q_xyzw):
    x, y, z, w = q_xyzw
    return np.array([w, x, y, z], float)


# --------------------------------------------------------------------------- scene
scene = sl.load_scene(args.scene)
rig = scene["rig"]
if args.frames is not None:
    rig["protocol"]["measurement_frames"] = args.frames
if args.stabilize is not None:
    rig["protocol"]["stabilize_frames"] = args.stabilize
out_dir = args.out or os.path.join(HERE, "out", scene["bag_name"] + "_isaac")
log(f"scene {scene['bag_name']}: {len(scene['objects'])} objects -> {out_dir}")

settings = carb.settings.get_settings()
key = "/app/sensors/nv/lidar/profileBaseFolder"
cfg_dir = os.path.join(HERE, "lidar_configs").replace("\\", "/") + "/"
folders = list(settings.get(key) or [])
if cfg_dir not in folders:
    settings.set(key, folders + [cfg_dir])

if args.stage:
    open_stage(args.stage)
dt = 1.0 / rig["protocol"]["sim_hz"]
world = World(stage_units_in_meters=1.0, physics_dt=dt, rendering_dt=dt)
stage = omni.usd.get_context().get_stage()
if args.look == "photoreal" and not args.stage:
    sys.path.insert(0, os.path.join(HERE, "photoreal"))
    import scene_build as pr  # noqa: E402
    import ast
    for kv in args.pr_set:
        k, v = kv.split("=", 1)
        setattr(pr, k, ast.literal_eval(v))
    if scene.get("site") == "b2":  # 2nd release (2026-11-22): new site rebuilt from its own recordings
        import site_b2
        env = site_b2.SiteB2(stage, scene, log)
        env.set_camera(rig["camera"]["K"], rig["camera"]["q_xyzw"], rig["camera"]["t"])
        env.build()
    else:
        env = pr.Environment(stage, scene, log)
        env.ground()
        env.markings()
        env.hangar()
        env.background()
        env.static_props("cap01b" if args.view else scene["case_name"])  # --view can switch scenarios: build every prop once
        env.set_camera(rig["camera"]["K"], rig["camera"]["q_xyzw"], rig["camera"]["t"])
        env.lidar_backdrop(os.path.join(HERE, "a", "env", "env_eval.npy"))
    env.lights(sun_el=args.sun_el, sun_az_deg=args.sun_az, sun_intensity=args.sun, dome_intensity=args.sky,
               hdri=None if pr.SKY_HDRI is None else os.path.join(HERE, "a", "sky", pr.SKY_HDRI).replace("\\", "/"))
    log("photoreal environment built; objects:")
    movers = pr.place_objects(stage, scene, log)
    log("vehicle lamps switched off:", pr.lights_off(stage, "/World/Objects", "/World/Env/Props"),
        "physics prims removed:", pr.strip_physics(stage, "/World/Objects", "/World/Env/Props"))
    asset_map = {}
    def _val(v):
        for f in (int, float):
            try:
                return f(v)
            except ValueError:
                pass
        return {"true": True, "false": False}.get(v.lower(), v)
    pr.render_settings(args.render, {k: _val(v) for k, v in (x.split("=", 1) for x in args.rtx)})
else:
    if not args.stage:
        GroundPlane("/World/GroundPlane", size=2000.0, z_position=0.0, color=np.array([0.45, 0.45, 0.44]))
        UsdLux.DomeLight.Define(stage, "/World/DomeLight").CreateIntensityAttr(350.0)
        sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
        sun.CreateIntensityAttr(900.0)
        sun.CreateAngleAttr(0.53)
        UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-35.0, 25.0, 0.0))

    asset_map = {}
    if args.assets:
        import json
        with open(args.assets, encoding="utf-8") as f:
            asset_map = json.load(f)
    UsdGeom.Xform.Define(stage, "/World/Objects")
    movers = []  # (object, translate op, base translation) for objects with a motion
    for o in scene["objects"]:
        path = "/World/Objects/" + o["object_id"]
        usd = asset_map.get(o["object_class"])
        if usd:
            # Real model: the GT world pose is the asset prim pose of the original stage.
            prim = add_reference_to_stage(usd, path)
            xf = UsdGeom.Xformable(prim)
            xf.ClearXformOpOrder()
            xf.AddTranslateOp().Set(Gf.Vec3d(*o["world_position"]))
            w, x, y, z = o["world_quaternion_wxyz"]
            xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(w, x, y, z))
        else:
            p = o["proxy"]
            prim = box_mesh(stage, path, p["center"], p["size"], p["yaw_deg"], COLORS.get(o["super_label"], COLORS["ignore"]))
        if o.get("moving"):
            op = UsdGeom.Xformable(prim).GetOrderedXformOps()[0]  # translate op (first in both branches)
            movers.append((o, op, np.array(op.Get(), float)))
        add_update_semantics(prim, o["object_class"], type_label="class")
        add_update_semantics(prim, o["super_label"], type_label="super_class")
    log("objects placed:", ", ".join(f"{o['object_class']}{'*' if o['object_class'] in asset_map else ''}" for o in scene["objects"]),
        "(* = USD asset, others cuboid proxies)")

risk_ov = None
if args.risk_overlay:
    import json as _json
    sys.path.insert(0, HERE)
    from risk_viz import overlay as _rov  # noqa: E402
    risk_ov = _json.load(open(args.risk_overlay, encoding="utf-8"))
    _rov.build(stage, scene, risk_ov, log)
risk_live = None
if args.risk_live or args.risk_video:
    sys.path.insert(0, HERE)
    from risk_viz import overlay as _rov  # noqa: E402
    risk_live = _rov.Live(stage, scene, log)

# --------------------------------------------------------------------------- sensors
L, C = rig["lidar"], rig["camera"]
lx, ly, lz, lw = L["q_xyzw"]
_, lidar_prim = omni.kit.commands.execute(
    "IsaacSensorCreateRtxLidar", path="/World/" + L["frame"], parent=None, config=args.lidar_config,
    translation=Gf.Vec3d(*L["t"]), orientation=Gf.Quatd(lw, Gf.Vec3d(lx, ly, lz)))
lidar_rp = rep.create.render_product(lidar_prim.GetPath(), [1, 1], name="lidar_rp")
# Full-revolution buffer (ticks x channels, zero points for no return), in the lidar frame. The per-frame
# point-cloud annotator drops sectors whenever two arrive in one step, so sectors are cut from this buffer.
lidar_ann = rep.AnnotatorRegistry.get_annotator("RtxSensorCpuIsaacCreateRTXLidarScanBuffer")
lidar_ann.initialize(keepOnlyPositiveDistance=False, transformPoints=False)
lidar_ann.attach([lidar_rp])
# Dynamic scenes also read the per-frame point cloud to know which sector was rendered in this step.
frame_ann = None
if movers:
    frame_ann = rep.AnnotatorRegistry.get_annotator("RtxSensorCpuIsaacComputeRTXLidarPointCloud")
    frame_ann.attach([lidar_rp])

W, H, fx = C["width"], C["height"], C["K"][0]
camera = Camera(prim_path="/World/" + C["frame"], resolution=(W, H))

world.reset()
camera.initialize()
camera.set_world_pose(np.array(C["t"]), wxyz(C["q_xyzw"]), camera_axes="usd")  # tf_static stores the USD camera pose
h_ap = 2.0955
camera.set_horizontal_aperture(h_ap)
camera.set_focal_length(h_ap * fx / W)  # pinhole: fx = focal * W / horizontal_aperture; principal point at centre
camera.set_clipping_range(0.05, 2000.0)
if abs(C["K"][2] - W / 2) > 0.5 or abs(C["K"][5] - H / 2) > 0.5:
    log("warning: principal point is off-centre; this script assumes cx = W/2, cy = H/2")

if args.save_usd:
    stage.Export(args.save_usd)
    log("stage saved:", args.save_usd)


# --------------------------------------------------------------------------- data access
N_SECT = L["sectors_per_rev"]
CH = L["channels"]
_sect = {"shift": None}


def _align(P):
    """Tick offset so that sector 0 starts at azimuth +120 deg and runs clockwise like the recordings
    (sector 0: 120 -> 0, sector 1: 0 -> -120, sector 2: -120 -> -240)."""
    G = P.reshape(-1, CH, 3).astype(np.float64)
    n = len(G)
    tick = np.repeat(np.arange(n)[:, None], CH, 1)
    hit = np.einsum("tkj,tkj->tk", G, G) > 1e-4
    az = np.degrees(np.arctan2(G[..., 1], G[..., 0]))[hit]
    best = None
    for sgn in (-1.0, 1.0):  # fit az(tick) = a0 + sgn * 360/n * tick
        x = np.radians(az - sgn * 360.0 / n * tick[hit])
        c, s_ = np.cos(x).mean(), np.sin(x).mean()
        if best is None or np.hypot(c, s_) > best[0]:
            best = (np.hypot(c, s_), sgn, np.degrees(np.arctan2(s_, c)))
    conc, sgn, a0 = best
    shift = int(round(((120.0 - a0) / (sgn * 360.0 / n)) % n))
    third = n // N_SECT
    if abs(shift - round(shift / third) * third) <= 3:
        shift = int(round(shift / third) * third) % n  # the renderer writes whole thirds; snap to them
    log(f"lidar scan: {n} ticks, {'clockwise' if sgn < 0 else 'counter-clockwise'}, tick 0 at {a0:.1f} deg "
        f"(fit {conc:.3f}); sectors start at tick {shift}")
    if sgn > 0:
        log("warning: scan runs counter-clockwise, unlike the recordings")
    return shift


def read_scan():
    """Latest full revolution as (sectors, points_per_sector, 3) in the OS1_A frame, or None until complete."""
    d = lidar_ann.get_data()
    arr = d.get("data") if isinstance(d, dict) else d
    if arr is None or np.size(arr) < 3 * CH * N_SECT:
        return None
    P = np.asarray(arr, np.float32).reshape(-1, 3)
    if len(P) % (CH * N_SECT):
        return None
    S = P.reshape(N_SECT, -1, 3)
    if not (np.einsum("skj,skj->sk", S, S) > 1e-4).any(axis=1).all():
        return None  # first revolution not complete yet
    if _sect["shift"] is None:
        _sect["shift"] = _align(P)
    G = np.roll(P.reshape(-1, CH, 3), -_sect["shift"], axis=0)
    return G.reshape(N_SECT, -1, 3)


_fresh = {"sig": None, "n": 0, "mismatch": 0, "dup": 0}


def read_lidar(sector):
    """Static scenes: sectors of the latest revolution in recorded order (identical every revolution).
    Dynamic scenes: the sector rendered in this step, or None if the renderer produced nothing new."""
    S = read_scan()
    if S is None:
        return None
    if frame_ann is None:
        return S[sector % N_SECT]
    d = frame_ann.get_data()
    arr = d.get("data") if isinstance(d, dict) else d
    if arr is None or np.size(arr) < 3:
        return None
    F = np.asarray(arr, np.float32).reshape(-1, 3)
    sig = (len(F), float(F[:512].sum()), float(F[-512:].sum()))
    if sig == _fresh["sig"]:
        _fresh["dup"] += 1
        return None  # same output as last step: nothing new was rendered
    _fresh["sig"] = sig
    az = np.arctan2(F[:, 1], F[:, 0])
    c = np.degrees(np.arctan2(np.sin(az).mean(), np.cos(az).mean()))
    k = 0 if 0 <= c <= 120 else 1 if -120 <= c < 0 else 2  # A: 120..0, B: 0..-120, C: -120..-240
    sect = S[k]
    n_buf = int((np.einsum("ij,ij->i", sect, sect) > 1e-4).sum())
    _fresh["n"] += 1
    if abs(n_buf - len(F)) > max(50, 0.02 * len(F)):
        _fresh["mismatch"] += 1
        return F  # scan buffer not updated yet for this sector: publish the per-frame points instead
    return sect


_spin = {}
_lidar_xf = UsdGeom.Xformable(lidar_prim)
_lidar_t0 = None
_crane = {"tr": None}


def crane_pose(t_ns):
    """2nd-release S10: the crane drives +x; LiDAR, camera and the crane's own structure ride with it."""
    global _lidar_t0
    if not scene.get("crane_motion"):
        return
    tr = sl.crane_travel(scene, t_ns * 1e-9)
    if tr == _crane["tr"]:
        return
    _crane["tr"] = tr
    if _lidar_t0 is None:
        _lidar_t0 = [op for op in _lidar_xf.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeTranslate][0]
    _lidar_t0.Set(Gf.Vec3d(L["t"][0] + tr, L["t"][1], L["t"][2]))
    camera.set_world_pose(np.array([C["t"][0] + tr, C["t"][1], C["t"][2]]), wxyz(C["q_xyzw"]), camera_axes="usd")
    e = globals().get("env")
    if e is not None and hasattr(e, "set_crane"):
        e.set_crane(tr)


_walk = None
if args.look == "photoreal" and not args.stage:
    import walk as _walk  # noqa: E402  (photoreal/ is on sys.path)


def pose_fn(t_ns):
    crane_pose(t_ns)
    for o, op, base in movers:
        dx, dy = sl.motion_offset(o, t_ns * 1e-9, scene)
        op.Set(Gf.Vec3d(base[0] + dx, base[1] + dy, base[2]))
        if args.look == "photoreal":
            if o["object_id"] not in _spin:
                _spin[o["object_id"]] = pr.wheel_spinners(stage, "/World/Objects/" + o["object_id"], 0.4)
                log("spinning wheels:", len(_spin[o["object_id"]]))
            dist = float(np.hypot(dx, dy))
            for sop, radius in _spin[o["object_id"]]:
                sop.Set(float(np.degrees(dist / radius)))
            if _walk and o["object_id"] in _walk.WALKERS:  # legs follow the distance walked; idle pose while holding
                m, ts = o["motion"], t_ns * 1e-9
                s_ = sl.motion_distance(m, ts)
                _walk.pose(o["object_id"], s_, (s_ - sl.motion_distance(m, ts - 0.05)) / 0.05)


def read_rgb():
    img = camera.get_rgba()
    if img is None or np.size(img) < W * H * 3:
        return None
    return np.asarray(img).reshape(H, W, -1)[..., :3].astype(np.uint8)


# --------------------------------------------------------------------------- run
pose_fn(rig["protocol"].get("sim_t0_ns", 0))

if args.view and args.look == "photoreal" and not args.stage:
    settings.set("/log/channels/rtx.mdltranslator.plugin", "fatal")  # a stock NVIDIA asset names a missing texture; keep it out of the status bar
    import panel as cp
    import ko_ui

    def _roller(case):
        if not stage.GetPrimAtPath("/World/Env/Props"):
            return
        for p in stage.GetPrimAtPath("/World/Env/Props").GetChildren():
            if p.GetName().startswith("road_roller"):
                UsdGeom.Imageable(p).GetVisibilityAttr().Set("inherited" if case.startswith("cap01b") else "invisible")

    def load_scene(path):
        """Swap the recorded objects in place; ground, hangar and shipyard stay. A scenario of the other site
        (1st / 2nd release) needs its own environment: this viewer hands over to a fresh one."""
        new = sl.load_scene(path)
        if new.get("site", "b1") != scene.get("site", "b1"):
            import subprocess
            flags = [f for f in viewer_flags if not f.endswith(".json")]
            subprocess.Popen([sys.executable, os.path.join(HERE, "photoreal", "reopen_view.py"), str(os.getpid()), sys.executable,
                              os.path.join(HERE, "run_isaac.py"), path, *flags],
                             creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP, close_fds=True)
            log("switching site: reopening the viewer with", path)
            return "reopen"
        omni.usd.get_context().get_selection().clear_selected_prim_paths()
        stage.GetPrimAtPath("/World/Objects").SetActive(False)  # let the renderer drop skinned meshes before they vanish
        for _ in range(3):
            simulation_app.update()
        stage.RemovePrim("/World/Objects")
        for _ in range(2):
            simulation_app.update()
        scene.clear()
        scene.update(new)
        _spin.clear()
        movers[:] = pr.place_objects(stage, scene, log)
        pr.lights_off(stage, "/World/Objects")
        pr.strip_physics(stage, "/World/Objects")
        _roller(scene["case_name"])
        crane_pose(scene["rig"]["protocol"].get("sim_t0_ns", 0))

    _roller(scene["case_name"])
    ctl = cp.ControlPanel(dict(app=simulation_app, world=world, stage=stage, scene=scene, pr=pr, env=env, here=HERE, log=log,
                               movers=movers, pose=pose_fn, lidar_rp=lidar_rp, rep=rep, load=load_scene, flags=viewer_flags))
    tr = ko_ui.Translator(log)
    test = None
    if args.ui_test:
        import ui_selftest
        test = ui_selftest.run(ctl, tr, args.ui_test, log)
    elif args.demo:
        import demo_tour
        test = demo_tour.run(ctl, tr, args.demo, log)
    log("viewing", scene["bag_name"], "- control panel ready")
    if risk_live is not None:  # --risk-live: start with the 주의/경고 display on (the panel button turns it off and on)
        ctl.risk = risk_live
        ctl.toggle_risk()
    _laid_out = 0
    while simulation_app.is_running() and not ctl.quit:
        ctl.tick()
        world.step(render=True)
        _laid_out += 1
        if _laid_out == 20:  # the stock layout must exist first
            tr.rename()
        elif _laid_out == 40:  # renamed windows only exist under their new title after a few frames
            tr.layout(ctl.window.title)
        elif _laid_out == 80:  # docking is deferred: bring the panel to the front once the tabs exist
            ctl.window.focus()
        tr.tick()
        if test is not None:
            try:
                next(test)
            except StopIteration:
                break
    simulation_app.close()
    sys.exit(0)

if args.view:
    from omni.isaac.core.utils.viewports import set_camera_view
    ef = scene["eval_frame"]
    reach = max(max(abs(c[1] - ef["oy"]) for c in o["box_corners_world"]) for o in scene["objects"])
    far = max(max(c[0] - ef["ox"] for c in o["box_corners_world"]) for o in scene["objects"])
    # overview from behind and above the sensor mast, looking out over the scene
    set_camera_view(eye=np.array([ef["ox"] - 14.0, ef["oy"] - 0.6 * reach - 8.0, 16.0 + 0.25 * far]),
                    target=np.array([ef["ox"] + 0.55 * far, ef["oy"], 0.0]))
    try:
        dbg = rep.writers.get("RtxLidarDebugDrawPointCloudBuffer")
        dbg.initialize()
        dbg.attach([lidar_rp])
    except Exception as e:  # noqa: BLE001
        log("lidar debug draw unavailable:", e)
    t0 = rig["protocol"].get("sim_t0_ns", 0)
    t_end = t0 + int(4e9)
    for o in scene["objects"]:
        m = o.get("motion")
        if m:
            t_end = max(t_end, int((sl.motion_end_s(m) + 3.0) * 1e9))
    log("viewing", scene["bag_name"], "- close the window to quit;",
        "moving objects loop every %.0f s of sim time" % ((t_end - t0) * 1e-9) if movers else "static scene")
    dt_ns = int(round(1e9 / rig["protocol"]["sim_hz"]))
    t = t0
    while simulation_app.is_running():
        pose_fn(t)
        world.step(render=True)
        t = t + dt_ns if t + dt_ns < t_end else t0
    simulation_app.close()
    sys.exit(0)

log("warming up sensors ...")
scan0 = img0 = None
for i in range(args.warmup):
    world.step(render=True)
    scan0, img0 = read_scan(), read_rgb()
    if scan0 is not None and img0 is not None:
        break
if scan0 is None or img0 is None:
    log(f"no sensor data after {args.warmup} steps (lidar={'ok' if scan0 is not None else 'none'}, "
        f"camera={'ok' if img0 is not None else 'none'}); try a larger --warmup")
    simulation_app.close()
    sys.exit(1)
n_ret = int((np.einsum("skj,skj->sk", scan0, scan0) > 1e-4).sum())
log(f"sensors ready after {i + 1} steps; full revolution {scan0.shape[0]} x {scan0.shape[1]} points ({n_ret} returns); "
    f"recordings use {L['points_per_msg']} per message")
if scan0.shape[1] != L["points_per_msg"]:
    log(f"warning: sector size {scan0.shape[1]} differs from the recordings ({L['points_per_msg']})")

if args.shot_cam:
    ex, ey, ez, tx, ty, tz = map(float, args.shot_cam.split(","))
    ef = scene["eval_frame"]
    eye, tgt = np.array([ex + ef["ox"], ey + ef["oy"], ez]), np.array([tx + ef["ox"], ty + ef["oy"], tz])
    f = (tgt - eye) / np.linalg.norm(tgt - eye)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    M = Gf.Matrix3d(*np.column_stack([r, np.cross(r, f), -f]).T.flatten().tolist())  # USD: row vectors, camera looks along -Z
    q = M.ExtractRotation().GetQuat()
    camera.set_world_pose(eye, np.array([q.GetReal(), *q.GetImaginary()]), camera_axes="usd")
if args.noise_test:
    import json as _json
    for _ in range(30):
        world.step(render=True)
    A = []
    for _ in range(16):
        world.step(render=True)
        A.append(read_rgb().astype(np.float32).mean(-1))
    A = np.stack(A)
    d = np.abs(np.diff(A, axis=0)).mean(0)
    lap = 4 * A[-1, 1:-1, 1:-1] - A[-1, :-2, 1:-1] - A[-1, 2:, 1:-1] - A[-1, 1:-1, :-2] - A[-1, 1:-1, 2:]
    res = dict(flicker_mean=round(float(d.mean()), 3), flicker_p99=round(float(np.percentile(d, 99)), 2),
               flicker_ground=round(float(d[700:1000, 100:800].mean()), 3), flicker_far=round(float(d[0:300, 0:1920].mean()), 3),
               sharpness=round(float(lap.var()), 1))
    log("noise", res)
    _json.dump(res, open(args.noise_test, "w"))
    simulation_app.close()
    sys.exit(0)

if args.risk_video:
    os.makedirs(args.risk_video, exist_ok=True)
    tl = risk_live.tl
    for _ in range(10):
        world.step(render=True)
    for k in range(len(tl["t"])):
        t_ns = int(round((tl["t0"] + tl["t"][k]) * 1e9))
        pose_fn(t_ns)
        risk_live.update(t_ns)
        for _ in range(3):
            world.step(render=True)
        from PIL import Image
        Image.fromarray(read_rgb()).save(os.path.join(args.risk_video, f"frame_{k:04d}.jpg"), quality=92)
    import json as _json
    _json.dump(tl, open(os.path.join(args.risk_video, "timeline.json"), "w"))
    log("risk video frames:", len(tl["t"]), "->", args.risk_video)
    simulation_app.close()
    sys.exit(0)

if args.snapshot:
    if risk_ov and risk_ov.get("t_s") is not None and movers:
        pose_fn(int(round(risk_ov["t_s"] * 1e9)))
    if args.snapshot_t is not None:
        pose_fn(int(round(args.snapshot_t * 1e9)))
    if scene.get("site") == "b2" and args.look == "photoreal" and not os.environ.get("B2_AA"):
        import carb as _cb
        _cb.settings.get_settings().set("/rtx/post/aa/op", 4)  # DLAA, as for the recordings
    if os.environ.get("B2_AA"):  # test: anti-aliasing mode forced after the sim is up
        import carb as _cb
        _cb.settings.get_settings().set("/rtx/post/aa/op", int(os.environ["B2_AA"]))
        for _kv in filter(None, os.environ.get("B2_SET", "").split(";")):
            _k, _v = _kv.split("=")
            _cb.settings.get_settings().set(_k, float(_v) if "." in _v else int(_v))
    if os.environ.get("B2_DUMP"):  # debugging: renderer settings in effect
        import carb as _cb
        _s = _cb.settings.get_settings()
        for _k in ("/rtx/post/aa/op", "/rtx/post/dlss/execMode", "/rtx/rendermode", "/rtx/post/aa/denoiser", "/app/renderer/resolution/width",
                   "/rtx/directLighting/sampledLighting/denoisingTechnique", "/rtx/post/taa/enabled", "/rtx/raytracing/subpixel/mode",
                   "/rtx/resampleScale", "/rtx/post/dlss/frameGeneration", "/rtx/hydra/mdlMaterialWarmup", "/rtx/textures/mipBias",
                   "/rtx/post/resample/fractionalScale", "/rtx/translucency/enabled", "/rtx/post/aa/sharpness"):
            log("setting", _k, _s.get(_k))
    for _ in range(20):  # let the renderer converge (TAA / denoiser history)
        world.step(render=True)
    img = read_rgb()
    from PIL import Image
    Image.fromarray(img if img is not None else img0).save(args.snapshot)
    log("snapshot saved:", args.snapshot)
    simulation_app.close()
    sys.exit(0)

if scene.get("site") == "b2" and args.look == "photoreal" and not os.environ.get("B2_AA"):
    # the sim start switches anti-aliasing back to DLSS auto (renders below 1920x1080 and upscales: soft image);
    # DLAA keeps the native resolution and matches the recordings' sharpness best (b2/sharp_test.py)
    import carb as _cb
    _cb.settings.get_settings().set("/rtx/post/aa/op", 4)
    for _ in range(8):
        world.step(render=True)
_sched_p = os.path.join(HERE, "b2", "sched", scene["bag_name"] + ".json")
_sched = None
if rig["protocol"].get("mode") == "b2" and os.path.exists(_sched_p) and not os.environ.get("B2_NO_REPLAY"):
    import json as _js
    _sched = _js.load(open(_sched_p, encoding="utf-8"))
    log("replaying the original message schedule:", _sched_p, len(_sched["messages"]), "messages")
rec = sl.Recorder(scene, out_dir, schedule=_sched)
if scene.get("site") == "b2" and _sched and not os.environ.get("B2_RAW_LIDAR") and os.path.exists(os.path.join(HERE, "b2", "lidar_bg.npz")):
    sys.path.insert(0, os.path.join(HERE, "b2"))
    import lidar_model as _lm  # noqa: E402
    rec.lidar_post = _lm.LidarModel(scene, rig, log).apply


def step_fn(sector):
    world.step(render=True)
    return read_lidar(sector)


_last_rgb = {"img": None, "stale": 0, "fixed": 0}


def render_fn():
    """Camera image of the current sim step. On LiDAR steps the annotator can hand back the previous frame unchanged
    (byte-identical; a real render always differs by noise): render again until the frame is fresh."""
    img = read_rgb()
    if img is not None and _last_rgb["img"] is not None and np.array_equal(img, _last_rgb["img"]):
        _last_rgb["stale"] += 1
        for _ in range(3):
            world.render()
            img2 = read_rgb()
            if img2 is not None and not np.array_equal(img2, _last_rgb["img"]):
                img = img2
                _last_rgb["fixed"] += 1
                break
    _last_rgb["img"] = img
    return img if img is not None else img0


B2_ORDER = (1, 2, 0)  # 2nd release: one message per revolution, columns from azimuth 0 clockwise (sectors B, C, A)


def step_fn_b2(publish):
    world.step(render=True)
    if frame_ann is not None:
        read_lidar(0)  # keep the per-frame sector bookkeeping of dynamic scenes current
    if not publish:
        return None
    S = read_scan()
    return None if S is None else np.concatenate([S[k] for k in B2_ORDER])


if _sched:
    rec.run_replay(step_fn_b2, render_fn, pose_fn=pose_fn, log=log)
elif rig["protocol"].get("mode") == "b2":
    rec.run_b2(step_fn_b2, render_fn, pose_fn=pose_fn, log=log)
else:
    rec.run(step_fn, render_fn, pose_fn=pose_fn if movers else None, log=log)
if movers:
    log(f"dynamic lidar: {_fresh['n']} fresh sectors, {_fresh['dup']} repeated outputs skipped, "
        f"{_fresh['mismatch']} taken from the per-frame cloud (scan buffer lagging)")
log("bag written:", out_dir, rec.w.counts)
if getattr(rec, "lidar_post", None) is not None:
    import json as _json
    _json.dump(dict(model="b2/lidar_model.py", background="b2/lidar_bg.npz", applied="recording"), open(os.path.join(out_dir, "lidar_model.json"), "w"), indent=1)
log(f"camera frames handed back unchanged by the annotator: {_last_rgb['stale']}, re-rendered fresh: {_last_rgb['fixed']}")
log("compare with:  python compare_bags.py <original bag dir> " + out_dir)

if args.keep_open and args.gui:
    while simulation_app.is_running():
        world.step(render=True)
simulation_app.close()
