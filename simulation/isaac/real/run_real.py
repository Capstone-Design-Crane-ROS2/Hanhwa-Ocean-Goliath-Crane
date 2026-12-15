"""Rebuild the 2026-11-19 real-sensor recordings (만해광장 운동장, RealSense D435i + Livox MID-360) in Isaac Sim 4.2.

  conda activate env_isaacsim42
  python real\\run_real.py --snapshot out\\real\\snap.png [--t 12.5 --scenario S01]
  python real\\run_real.py --scenario S04            # record the scenario bag (see real/README.md)

Scene: photographed site (real/site/build_site.py), sky-only lighting (the field is in shade in the recordings),
people from real/tracks (camera + LiDAR fused trajectories) as Isaac characters, camera with the recorded
intrinsics/extrinsics. LiDAR: an RTX lidar with a dense pattern gives the person hits; real/lidar_emul.py turns them
into Livox scans with each original scan's ray directions and point times.
"""
import argparse
import filecmp
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "photoreal"))

ap = argparse.ArgumentParser()
ap.add_argument("--scenario", default=None, help="S01..S09")
ap.add_argument("--snapshot", default=None, help="render one camera image (cropped 1280x720) and exit")
ap.add_argument("--t", type=str, default=None, help="with --snapshot: seconds from the scenario start (comma list: one image each, <snap>_<t>.png)")
ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="override a constant in this file (python literal)")
ap.add_argument("--rtx", action="append", default=[], metavar="KEY=VALUE")
ap.add_argument("--gui", action="store_true")
ap.add_argument("--tracks", default=None, help="tracks json (default real/tracks/<scenario>.json)")
ap.add_argument("--out", default=None)
ap.add_argument("--max-steps", type=int, default=None, help="debug: stop the recording after this many steps")
ap.add_argument("--resume", action="store_true", help="continue a recording that died: keep the finished 200-event chunks")
args = ap.parse_args()
sys.argv = [sys.argv[0]]

# ------------------------------------------------------------------ tunables (calibrated, see real/README.md)
DOME = 1150.0                     # sky dome intensity
DOME_TINT = (1.0, 1.0, 1.0)
GROUND_GAIN = (1.0, 1.0, 1.0)      # plate albedo gain on the lit site mesh
GI = 1.0                           # /rtx/indirectDiffuse/scalingFactor
EXPOSURE = 1.0                     # post gain applied to the rendered image (linear tone map)
RW, RH, X0, Y0 = 1291, 772, 10, 8
LIDAR_DEBUG = False
CAM_LEAD_NS = 20_000_000           # S06 test: 2 renders/no lead -19/-33 ms, 5 renders/no lead -6.5/-18.5 ms,
                                   # 5 renders/+38 ms +12/+8 ms (LS/median lag): ~20 ms lead with 5 camera renders
RENDERS_PER_EVENT = 2
CAM_RENDERS = 5                    # camera events: more renders flush the temporal AA / denoiser history (previous pose)
LIDAR_SENSOR_FRAME = True          # the point-cloud annotator reports sensor-frame points (world axes here)  # render size and crop: principal point (635.345, 378.224) after the crop
import ast  # noqa: E402
for kv in args.set:
    k, v = kv.split("=", 1)
    globals()[k] = ast.literal_eval(v)

apps_dir = os.path.join(os.path.dirname(sys.executable), "Lib", "site-packages", "isaacsim", "apps")
kit_src = os.path.join(ROOT, "isaac42_capstone.kit")
kit_dst = os.path.join(apps_dir, "isaac42_capstone.kit")
if os.path.isdir(apps_dir) and (not os.path.exists(kit_dst) or not filecmp.cmp(kit_src, kit_dst, shallow=False)):
    shutil.copyfile(kit_src, kit_dst)
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": not args.gui, "renderer": "RayTracedLighting", "width": RW, "height": RH},
                               experience=kit_dst if os.path.exists(kit_dst) else "")

import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from omni.isaac.core import World  # noqa: E402
from omni.isaac.sensor import Camera  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade  # noqa: E402

import scene_build as sb  # noqa: E402
from site_b2 import fast_mesh  # noqa: E402


def log(*a):
    print("[real]", *a, flush=True)


rig = json.load(open(os.path.join(HERE, "rig_real.json")))
C = rig["camera"]
K = np.array(C["K"])
world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 30, rendering_dt=1.0 / 30)
stage = omni.usd.get_context().get_stage()
for p in list(stage.Traverse()):  # only our sky lights the scene
    if p.HasAPI(UsdLux.LightAPI) or p.GetTypeName().endswith("Light"):
        stage.RemovePrim(p.GetPath())


def plate_material(name, plate, gain):
    path = f"/World/Looks/{name}"
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    sh.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.95)
    sh.CreateInput("specular_level", Sdf.ValueTypeNames.Float).Set(0.0)
    sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(plate.replace("\\", "/")))
    sh.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, gain)))
    mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
    return mat, sh


# ------------------------------------------------------------------ rig pose over time (real/rig_pose.json)
RIG_POSE = os.path.join(HERE, "rig_pose.json")
_rp = json.load(open(RIG_POSE)) if os.path.exists(RIG_POSE) else {"poses": []}
_rp_t = np.array([p["t_ns"] for p in _rp["poses"]], float)
_rp_v = np.array([[p["yaw_deg"], p["dx"], p["dy"]] for p in _rp["poses"]], float) if _rp["poses"] else np.zeros((0, 3))
T_MOVE = (_rp.get("move_start_ns", 0), _rp.get("move_end_ns", 0))


def rig_pose(t_ns):
    if len(_rp_t) == 0 or t_ns > _rp_t[-1]:
        return 0.0, 0.0, 0.0
    return tuple(float(np.interp(t_ns, _rp_t, _rp_v[:, i])) for i in range(3))


def Rz(a):
    a = np.radians(a)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


# ------------------------------------------------------------------ site: three photographed grounds
sites = {}
for name, mesh, plate in (("Final", "site_final.npz", "plate_s08.png"), ("Early", "site_early.npz", "plate_early.png"),
                          ("R1", "site_r1.npz", "plate_r1.png"), ("R2", "site_r2.npz", "plate_r2.png"),
                          ("Ortho", "site_ortho.npz", "ortho.png")):
    mp = os.path.join(HERE, "site", mesh)
    if not os.path.exists(mp):
        continue
    if name == "Final" and args.scenario and os.path.exists(os.path.join(HERE, "site", f"plate_{args.scenario.lower()}.png")):
        plate = f"plate_{args.scenario.lower()}.png"  # this scenario's own static background (site/plate_scen.py)
    mat, _ = plate_material("Plate" + name, os.path.join(HERE, "site", plate), GROUND_GAIN)
    m = np.load(mp)
    sites[name] = fast_mesh(stage, f"/World/Site/{name}", m["V"], m["F"], m["UV"], mat, up_normals=True)
dome = UsdLux.DomeLight.Define(stage, "/World/Sky")
dome.CreateIntensityAttr(float(DOME))
dome.CreateColorAttr(Gf.Vec3f(*DOME_TINT))
_site_now = {"name": None}


def show_site(t_ns):
    name = "Final"
    if T_MOVE[1] and t_ns < T_MOVE[1]:
        name = "Ortho"  # rig moving: world-space orthophoto ground
        for sg in _rp.get("sites", []):  # steady rig poses: the image-space plate of that pose
            if sg["t0_ns"] <= t_ns < sg["t1_ns"] and sg["name"] in sites:
                name = sg["name"]
    if name != _site_now["name"]:
        for k, m_ in sites.items():
            UsdGeom.Imageable(m_.GetPrim()).MakeVisible() if k == name else UsdGeom.Imageable(m_.GetPrim()).MakeInvisible()
        _site_now["name"] = name
        log("site ->", name)


log("sites:", list(sites), "rig move", T_MOVE, "final plate", args.scenario and f"plate_{args.scenario.lower()}.png")

# ------------------------------------------------------------------ people
crowd = None
T0 = 0
trk_path = args.tracks
if not trk_path and args.scenario:  # refine_tracks.py output (presence segments, LiDAR snap) if present
    trk_path = os.path.join(HERE, "tracks_refined", args.scenario + ".json")
    if not os.path.exists(trk_path):
        trk_path = os.path.join(HERE, "tracks", args.scenario + ".json")
if trk_path and os.path.exists(trk_path):
    import people_isaac
    tracks = json.load(open(trk_path, encoding="utf-8"))
    pj = os.path.join(HERE, "tracks", "people.json")
    people = json.load(open(pj, encoding="utf-8")) if os.path.exists(pj) else {}
    cj = os.path.join(HERE, "characters.json")  # per-person base character / colours (calibrated)
    if os.path.exists(cj):
        for k, v in json.load(open(cj, encoding="utf-8")).items():
            people.setdefault(k, {}).update(v)
    cs = os.path.join(HERE, "characters_scen.json")  # per-scenario garment colours (calibrated vs the original frames)
    if os.path.exists(cs) and args.scenario:
        for k, v in json.load(open(cs, encoding="utf-8")).get(args.scenario, {}).items():
            if k in people:
                people[k]["colors"] = dict(people[k].get("colors", {}), **v.get("colors", {}))
                people[k].update({a: b for a, b in v.items() if a != "colors"})  # e.g. hood up only in some scenarios
    log("people from", trk_path, len(tracks["people"]))
    crowd = people_isaac.Crowd(stage, tracks, people, log)
    T0 = tracks["t_start_ns"]

sb.GI_SCALE = GI
sb.render_settings("rtx", {k: ast.literal_eval(v) if v[:1].isdigit() or v[:1] in "-[" else v for k, v in (x.split("=", 1) for x in args.rtx)})

# ------------------------------------------------------------------ sensors
Rwc0 = np.array(C["R_wc"])
c0 = np.array(C["centre_world"])
L0 = np.array(rig["lidar"]["origin_world"])


def quat_wxyz(R):
    w_ = np.sqrt(max(0.0, 1 + np.trace(R))) / 2
    return np.array([w_, (R[2, 1] - R[1, 2]) / (4 * w_), (R[0, 2] - R[2, 0]) / (4 * w_), (R[1, 0] - R[0, 1]) / (4 * w_)])


camera = Camera(prim_path="/World/camera_color_optical_frame", resolution=(RW, RH))
lidar_ann = None
lidar_xf = None
if not args.snapshot:
    import omni.kit.commands
    import omni.replicator.core as rep
    settings = carb.settings.get_settings()
    key = "/app/sensors/nv/lidar/profileBaseFolder"
    cfg_dir = os.path.join(ROOT, "lidar_configs").replace("\\", "/") + "/"
    settings.set(key, list(settings.get(key) or []) + [cfg_dir])
    _, lidar_prim = omni.kit.commands.execute("IsaacSensorCreateRtxLidar", path="/World/DenseLidar", parent=None,
                                              config="dense_people_capstone", translation=Gf.Vec3d(*map(float, L0)),
                                              orientation=Gf.Quatd(1, 0, 0, 0))
    lidar_xf = UsdGeom.Xformable(lidar_prim)
    lidar_rp = rep.create.render_product(lidar_prim.GetPath(), [1, 1], name="dense_rp")
    lidar_ann = rep.AnnotatorRegistry.get_annotator("RtxSensorCpuIsaacComputeRTXLidarPointCloud")
    lidar_ann.initialize(keepOnlyPositiveDistance=True)
    lidar_ann.attach([lidar_rp])
world.reset()
camera.initialize()
h_ap = 2.0955
camera.set_horizontal_aperture(h_ap)
camera.set_focal_length(h_ap * K[0, 0] / RW)
camera.set_clipping_range(0.05, 2000.0)
seg_ann = None
if not args.snapshot and crowd is not None:
    # person masks for the moving-rig (orthophoto) frames: make_bag keeps the recorded background there and only
    # pastes the Isaac people (the orthophoto flattens upright objects)
    from omni.isaac.core.utils.semantics import add_update_semantics
    # v8: one semantic class per person ("person_<pid>"): an instance map (_i.png) gives exact per-person boxes of the
    # visible pixels for YOLO training labels (make_bag writes labels.json); "person" still matches every one of them
    PIDX = {pid: k + 1 for k, pid in enumerate(sorted(crowd.p))}
    for pid in crowd.p:
        add_update_semantics(stage.GetPrimAtPath(f"/World/People/{pid}"), f"person_{pid}")
    seg_ann = rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": False})
    seg_ann.attach([camera._render_product_path])
_pose_now = {"p": None}
_lab_logged = [False]


def rig_lidar_origin(t_ns):
    p = rig_pose(t_ns)
    return Rz(p[0]) @ L0 + [p[1], p[2], 0]


def place_rig(t_ns):
    p = rig_pose(t_ns)
    if p == _pose_now["p"]:
        return
    _pose_now["p"] = p
    Rz_ = Rz(p[0])
    Rwc = Rz_ @ Rwc0
    c = Rz_ @ c0 + [p[1], p[2], 0]
    camera.set_world_pose(c, quat_wxyz(Rwc @ np.diag([1.0, -1.0, -1.0])), camera_axes="usd")
    if lidar_xf is not None:
        lo = Rz_ @ L0 + [p[1], p[2], 0]
        op = next((o for o in lidar_xf.GetOrderedXformOps() if o.GetOpType() == UsdGeom.XformOp.TypeTranslate), None)
        if op is not None:
            op.Set(Gf.Vec3d(*map(float, lo)))


place_rig(T0)
carb.settings.get_settings().set("/rtx/post/aa/op", 4)  # DLAA: native resolution


def read_rgb():
    img = camera.get_rgba()
    if img is None or np.size(img) < RW * RH * 3:
        return None
    img = np.asarray(img).reshape(RH, RW, -1)[Y0:Y0 + 720, X0:X0 + 1280, :3].astype(np.float32)
    return np.clip(img * EXPOSURE, 0, 255).astype(np.uint8)


def pose_all(t_ns, people_dt=0, camera=False):
    place_rig(t_ns)
    show_site(t_ns)
    if crowd is not None:
        crowd.pose(t_ns + people_dt, camera=camera)


if args.snapshot:
    from PIL import Image
    ts_ = [float(x) for x in (args.t or "0").split(",")]
    os.makedirs(os.path.dirname(os.path.abspath(args.snapshot)), exist_ok=True)
    for i_, t_ in enumerate(ts_):
        pose_all(T0 + int(round(t_ * 1e9)), camera=True)
        for _ in range(30 if i_ == 0 else 12):
            world.step(render=True)
        carb.settings.get_settings().set("/rtx/post/aa/op", 4)
        for _ in range(10):
            world.step(render=True)
        img = read_rgb()
        out_ = args.snapshot if len(ts_) == 1 else args.snapshot.replace(".png", "_%.2f.png" % t_)
        Image.fromarray(img).save(out_)
        log("snapshot saved:", out_)
    simulation_app.close()
    sys.exit(0)

# ------------------------------------------------------------------ recording: every original camera stamp, 3 lidar sub-steps per scan
import time  # noqa: E402

from PIL import Image  # noqa: E402

import bagio_real as bio  # noqa: E402

bag = tracks["bag"]
sched = bio.load_schedule(bag)
out = args.out or os.path.join(ROOT, "out", "real", bag)
os.makedirs(os.path.join(out, "frames"), exist_ok=True)
if seg_ann is not None:
    json.dump(PIDX, open(os.path.join(out, "frames", "person_index.json"), "w"))
ev = []
for m_ in sched["messages"]:
    if m_["topic"] == "/camera/camera/color/image_raw":
        ev.append((m_["stamp"], 0, m_["stamp"]))
    elif m_["topic"] == "/livox/lidar":
        t_s, t_e = m_["stamp"], m_.get("t_last", m_["stamp"] + 100_000_000)
        for k in range(3):
            ev.append((int(t_s + (k + 0.5) * (t_e - t_s) / 3), 1, t_s))
ev.sort()
if args.max_steps:
    ev = ev[:args.max_steps]
log(f"recording {bag}: {sum(e[1] == 0 for e in ev)} camera frames, {sum(e[1] == 1 for e in ev)} lidar sub-steps -> {out}")
# checkpoints: the RTX-lidar compute node of Isaac 4.2 aborts the process now and then (c10 AbortHandler in
# omni.isaac.sensor.plugin); the recording is saved in chunks of 200 events and a rerun with --resume continues
CHUNK = 200
cdir = os.path.join(out, "chunks")
if not args.resume:
    shutil.rmtree(cdir, ignore_errors=True)
os.makedirs(cdir, exist_ok=True)
n_chunks = (len(ev) + CHUNK - 1) // CHUNK
ck0 = 0
while ck0 < n_chunks and os.path.exists(os.path.join(cdir, f"chunk_{ck0:04d}.npz")):
    ck0 += 1
i0 = ck0 * CHUNK
if i0:
    log(f"resuming at event {i0} (chunk {ck0} of {n_chunks})")
# the garment shells (people_isaac._shell) stay in the rest (T) pose until the skeleton animation changes after they
# are bound: v6 showed T-shaped puffer shells on every person in the first frame. Pose a moment earlier first.
if crowd is not None:
    for _P in crowd.p.values():  # a real change of every skeleton's animation (a standing person's key stays equal)
        _P._last = None
        _P.pose(0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    for _ in range(5):
        world.step(render=True)
    for _P in crowd.p.values():
        _P._last = None
pose_all(ev[min(i0, len(ev) - 1)][0] - 300_000_000)
for _ in range(5):
    world.step(render=True)
pose_all(ev[min(i0, len(ev) - 1)][0])
for _ in range(20):  # renderer / denoiser history
    world.step(render=True)
carb.settings.get_settings().set("/rtx/post/aa/op", 4)
for _ in range(5):
    world.step(render=True)
if os.environ.get("LATENCY_TEST"):
    # how many renders until a visibility change shows up in the camera / lidar annotator output
    from pxr import UsdGeom as _UG
    ppl = _UG.Imageable(stage.GetPrimAtPath("/World/People"))
    for phase, vis in (("hide", False), ("show", True), ("hide", False)):
        ppl.MakeVisible() if vis else ppl.MakeInvisible()
        for k in range(6):
            world.step(render=True)
            im = read_rgb(); d = lidar_ann.get_data()
            P = np.asarray(d.get("data", np.zeros((0, 3))), np.float32).reshape(-1, 3) if d else np.zeros((0, 3))
            log(f"LATENCY {phase} step {k + 1}: camera mean {im.astype(float).mean():.3f}  lidar points {len(P)}")
    # move every person by +1.5 m in y (translate op only) and see when the camera / lidar follow
    ppl.MakeVisible()
    for _ in range(4):
        world.step(render=True)
    for phase, dy in (("move", 1.5), ("back", 0.0)):
        for pid, Pp in crowd.p.items():
            v = Pp.op_t.Get()
            if v is not None and v[2] > -10:
                Pp.op_t.Set(Gf.Vec3d(v[0], (Pp._y0 if hasattr(Pp, "_y0") else v[1]) + dy, v[2]))
                if not hasattr(Pp, "_y0"):
                    Pp._y0 = v[1]
        prev_im = read_rgb().astype(np.int16); d = lidar_ann.get_data()
        prev_P = np.asarray(d.get("data", np.zeros((0, 3))), np.float32).reshape(-1, 3)
        for k in range(5):
            world.step(render=True)
            im = read_rgb().astype(np.int16); d = lidar_ann.get_data()
            P = np.asarray(d.get("data", np.zeros((0, 3))), np.float32).reshape(-1, 3) if d else np.zeros((0, 3))
            ch = int((np.abs(im - prev_im).max(-1) > 25).sum())
            n_up = int((P[:, 2] > 0.3 - rig_lidar_origin(T0)[2]).sum()) if len(P) else 0
            log(f"LATENCY {phase} step {k + 1}: camera changed px {ch}  lidar n {len(P)} (same as before: {len(P) == len(prev_P) and np.array_equal(P, prev_P)})")
            prev_im, prev_P = im, P
    simulation_app.close()
    sys.exit(0)
hits_t, hits_scan, hits_n, hits_p = [], [], [], []
t_wall = time.time()
last = None
last_l = None
n_stale = [0]
n_masks = [0]
for i, (t_ns, kind, ref) in enumerate(ev):
    if i < i0:
        continue
    pose_all(t_ns, CAM_LEAD_NS if kind == 0 else 0, camera=kind == 0)
    # the camera and RTX-lidar annotators return the PREVIOUS render: render twice so that what is read below shows
    # this event's poses (single stepping made every frame / scan show the event before it, incl. visibility changes)
    for _ in range(CAM_RENDERS if kind == 0 else RENDERS_PER_EVENT):
        world.step(render=True)
    if kind == 0:
        img = read_rgb()
        if img is not None and last is not None and np.array_equal(img, last):  # stale annotator frame: render again
            for _ in range(3):
                world.render()
                img2 = read_rgb()
                if img2 is not None and not np.array_equal(img2, last):
                    img = img2
                    break
        last = img
        Image.fromarray(img).save(os.path.join(out, "frames", f"{ref}.png"), compress_level=1)
        if seg_ann is not None:
            # Isaac person mask: moving-rig frames (_m: make_bag keeps the recorded background) and all others (_p:
            # make_bag puts the basketball stand back over people behind it, on their pixels only)
            sd = seg_ann.get_data()
            ids = [int(k) for k, v in (sd.get("info", {}).get("idToLabels", {}) or {}).items()
                   if "person" in str(v.get("class", v) if isinstance(v, dict) else v)]
            sm = np.asarray(sd["data"]).reshape(RH, RW)[Y0:Y0 + 720, X0:X0 + 1280]
            tag = "_m" if _site_now["name"] == "Ortho" else "_p"
            Image.fromarray((np.isin(sm, ids) * 255).astype(np.uint8)).save(os.path.join(out, "frames", f"{ref}{tag}.png"))
            inst = np.zeros(sm.shape, np.uint8)
            for k_, v_ in (sd.get("info", {}).get("idToLabels", {}) or {}).items():
                lab = str(v_.get("class", v_) if isinstance(v_, dict) else v_)
                for part in lab.split(","):
                    pp_ = part.strip()
                    if pp_.lower().startswith("person_") and pp_[7:].upper() in PIDX:  # labels come back lower-cased
                        inst[sm == int(k_)] = PIDX[pp_[7:].upper()]
            if not inst.any() and np.isin(sm, ids).any() and not _lab_logged[0]:
                log("instance map empty, idToLabels:", sd.get("info", {}).get("idToLabels"))
                _lab_logged[0] = True
            Image.fromarray(inst).save(os.path.join(out, "frames", f"{ref}_i.png"))
            n_masks[0] += tag == "_m"
    else:
        def _grab():
            d = lidar_ann.get_data()
            return np.asarray(d.get("data", np.zeros((0, 3))), np.float32).reshape(-1, 3) if d else np.zeros((0, 3), np.float32)
        P = _grab()
        if last_l is not None and len(P) == len(last_l) and np.array_equal(P, last_l):  # stale output: render again
            n_stale[0] += 1
            for _ in range(4):
                world.step(render=True)
                P2 = _grab()
                if not (len(P2) == len(last_l) and np.array_equal(P2, last_l)):
                    P = P2
                    break
        last_l = P
        if LIDAR_DEBUG and i < 400:
            log("lidar raw", len(P), "z pct", np.percentile(P[:, 2], [1, 50, 99]).round(2) if len(P) else None)
        if LIDAR_SENSOR_FRAME:
            P = P + np.array(rig_lidar_origin(t_ns), np.float32)
        P = P[(P[:, 2] > 0.06) & (P[:, 2] < 2.4)]
        hits_t.append(t_ns); hits_scan.append(ref); hits_n.append(len(P)); hits_p.append(P)
    if (i + 1) % CHUNK == 0 or i == len(ev) - 1:  # chunk finished: its frames are on disk, save its lidar hits
        np.savez_compressed(os.path.join(cdir, f"chunk_{i // CHUNK:04d}.npz"), t=np.array(hits_t, np.int64),
                            scan=np.array(hits_scan, np.int64), n=np.array(hits_n, np.int64),
                            p=np.concatenate(hits_p) if hits_p else np.zeros((0, 3), np.float32))
        hits_t, hits_scan, hits_n, hits_p = [], [], [], []
    if i % 200 == 0:
        el = time.time() - t_wall
        log(f"  {i}/{len(ev)} events, {el:.0f} s, {(i - i0) / max(el, 1e-3):.2f} ev/s")
C_ = [np.load(os.path.join(cdir, f"chunk_{c:04d}.npz")) for c in range(n_chunks)]
np.savez_compressed(os.path.join(out, "person_hits.npz"), t=np.concatenate([c["t"] for c in C_]),
                    scan=np.concatenate([c["scan"] for c in C_]), n=np.concatenate([c["n"] for c in C_]),
                    p=np.concatenate([c["p"] for c in C_]).astype(np.float32))
del C_
shutil.rmtree(cdir, ignore_errors=True)
json.dump(dict(bag=bag, scenario=args.scenario, events=len(ev), seconds=time.time() - t_wall, dome=DOME, gi=GI,
               rig_pose=os.path.exists(RIG_POSE)), open(os.path.join(out, "isaac_run.json"), "w"), indent=1)
log("done:", out, f"{time.time() - t_wall:.0f} s, stale lidar outputs re-rendered: {n_stale[0]}, person masks: {n_masks[0]}")
simulation_app.close()
