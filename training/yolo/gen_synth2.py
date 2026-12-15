"""v2 (2026-11-25): the former distractors are labelled (bus, fire engine, box/dump/semi truck, wheel loader ->
large_vehicle; stacker -> forklift; scooter -> bicycle), placed exactly as before (same 35 % draw, same seeds), and every
image also gets LiDAR + meta (all_objects). Otherwise identical to gen_synth.py.

Isaac Sim's own GT: random object layouts in the recreated shipyard, seen by the recording camera, under the PDF's
weather presets. Labels follow the same rule as the original GT (projected 3D box). Run with the Isaac env python:

  python gen_synth.py --n 6000 --split train [--seed 1] [--sheet]
"""
import argparse
import json
import math
import os
import random
import sys
# paths: folders of this repository unless set in the environment (see README)
_ISAAC_DIR = os.environ.get("CAPSTONE_ISAAC", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "simulation", "isaac")))

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=6000)
ap.add_argument("--split", default="train")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--settle", type=int, default=8)
ap.add_argument("--dataset", default="synth", help="folder under dataset/")
ap.add_argument("--dump-props", default="", help="save world boxes of the static yard props (/World/Env/Props) to this .json and exit")
ap.add_argument("--depth-plate", default="", help="save the empty-scene depth of the fixed camera to this .npy and exit")
ap.add_argument("--vary", action="store_true", help="vary camera pose and lens, LiDAR angle, time of day and sun per image; save LiDAR and GT")
a = ap.parse_args()
sys.argv = [sys.argv[0]]
HERE = os.path.dirname(os.path.abspath(__file__))
ISAAC = _ISAAC_DIR
sys.path[:0] = [ISAAC, os.path.join(ISAAC, "photoreal"), HERE]
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

from isaacsim import SimulationApp  # noqa: E402

kit = os.path.join(os.path.dirname(sys.executable), "Lib", "site-packages", "isaacsim", "apps", "isaac42_capstone.kit")
app = SimulationApp({"headless": True, "renderer": "RayTracedLighting", "width": 1280, "height": 720}, experience=kit)

import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from omni.isaac.core import World  # noqa: E402
from omni.isaac.sensor import Camera  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, Usd, UsdGeom  # noqa: E402
from scipy.spatial.transform import Rotation as Rot  # noqa: E402

import scene_build as pr  # noqa: E402
import scene_lib as sl  # noqa: E402
from common import CID, W, H, Cam, background_boxes, box2d, yolo_line  # noqa: E402

random.seed(a.seed)
np.random.seed(a.seed)
SETTLE = a.settle
scene = sl.load_scene(os.path.join(ISAAC, "scenes", "cap01a_gallery_vehicles_25m_s00_yaw180_run01.json"))
rig = scene["rig"]
world = World(stage_units_in_meters=1.0, physics_dt=1 / 30, rendering_dt=1 / 30)
stage = omni.usd.get_context().get_stage()
env = pr.Environment(stage, scene, print)
env.ground()
env.markings()
env.hangar()
env.background()
env.static_props("")
env.lights(sun_el=54.0, sun_az_deg=-97.0, sun_intensity=1335.0, dome_intensity=80.0, hdri=None)
pr.lights_off(stage, "/World/Env/Props")
pr.strip_physics(stage, "/World/Env/Props")
pr.render_settings("rtx")
index = json.load(open(pr.apath("index.json"), encoding="utf-8"))
ox, oy = scene["eval_frame"]["ox"], scene["eval_frame"]["oy"]

# class -> [(asset file, prim, unit, (L, W, H) target from the PDF, how many copies)]
A = lambda k: pr.apath(index[k])  # noqa: E731
M = lambda k: pr.apath("models", k + ".usd")  # noqa: E731
POOL = {
    "person": [("person", 4), ("rider", 2)],
    "car": [("car_suv", 2, 1.0, 4.0, 1.73), ("v_sedan_silver", 2, 1.0, 4.0, 1.73), ("car_camry", 1, 1.0, 4.0, 1.73)],
    "truck_empty": [("v_flatbed_blue", 2, 1.0, 4.9, 2.33), ("v_flatbed_plain", 1, 1.0, 4.9, 2.33), ("m:truck_empty", 1, 1.0, 4.9, 2.33)],
    "truck_loaded": [("v_flatbed_blue2", 1, 1.0, 5.0, 2.33), ("m:truck_loaded", 2, 1.0, 5.0, 2.33)],
    "forklift": [("forklift", 2, 0.01, 0, 0)],
    "excavator": [("v_excavator", 1, 1.0, 10.0, 5.7), ("m:excavator", 1, 1.0, 10.0, 5.7)],
    "telehandler": [("m:telehandler", 2, 1.0, 11.0, 9.2)],
    "scissor_lift": [("m:scissor_lift", 2, 1.0, 4.14, 8.09)],
    "bicycle": [("v_bicycle_rider", 2, 1.0, 0, 0), ("v_bicycle_red", 1, 1.0, 0, 0), ("m:bicycle", 1, 1.0, 0, 0)],
    "air_compressor": [("air_compressor", 2, 0.01, 0, 0)],
    "gas_cylinder_cart": [("gas_cylinder_cart", 2, 0.01, 0, 0)],
    "drum_hand_truck": [("drum_hand_truck", 2, 0.01, 0, 0)],
    "ibc_tank": [("ibc_tank", 2, 0.01, 0, 0)],
    "industrial_drum": [("industrial_drum", 2, 0.01, 0, 0), ("industrial_drum_b", 1, 0.01, 0, 0)],
    "pallet": [("pallet", 2, 0.01, 0, 0), ("pallet_b", 1, 0.01, 0, 0)],
    "traffic_cone": [("traffic_cone", 3, 0.01, 0, 0), ("traffic_cone_b", 1, 0.01, 0, 0)],
    "hand_cart": [("bin_cart", 2, 0.01, 0, 0)],
    "storage_rack": [("rack_a01", 2, 0.01, 0, 0)],
    "keel_block": [("m:keel_block", 2, 1.0, 1.4, 1.2)],
    "cargo_pile": [("pile", 2, 1.0, 3.5, 2.03)],
    "palletized_wood_crate": [("wood_crate_a03", 2, 0.01, 0, 0)],
    "wood_crate": [("wood_crate_b04", 2, 0.01, 0, 0)],
}
DISTRACT = ["v_bus", "v_fireengine", "v_boxtruck", "v_dump", "v_semi", "v_loader", "v_scooter", "v_stacker"]  # drawn as before
DISTRACT_CLS = {"v_bus": "large_vehicle", "v_fireengine": "large_vehicle", "v_boxtruck": "large_vehicle", "v_dump": "large_vehicle",
                "v_semi": "truck_empty", "v_loader": "large_vehicle", "v_scooter": "bicycle", "v_stacker": "stacker_unlabelled"}
# 2026-11-26: v_semi renders as a flatbed truck -> truck_empty; v_stacker (walk-behind stacker, three identical ones stand
# unlabelled in the yard) -> not a class. The first render got the same through fix_v2_labels.py. Parked yard objects in
# moving-camera images: see grey_v2_bg.py (their BACKGROUND boxes drift off the objects once the camera moves).  # v2: labelled
UsdGeom.Xform.Define(stage, "/World/Pool")
items = []  # dict(path, cls, op translate, op yaw, local corners, size)
poser = None
anim_files = [f for f in os.listdir(pr.apath("anim_idle", "SubUSDs")) if f.endswith(".usd")]
stage.DefinePrim("/World/Anims/Idle").GetReferences().AddReference(pr.apath("anim_idle", "SubUSDs", anim_files[0]))
poser = pr.PosePerson(stage, "/World/Anims/Idle")


def add_item(cls, key, k, unit=1.0, L=0.0, Hh=0.0):
    path = f"/World/Pool/{cls}_{key.replace(':', '_')}_{k}"
    holder = UsdGeom.Xform.Define(stage, path)
    t_op, r_op = holder.AddTranslateOp(), holder.AddRotateZOp()
    fit = stage.DefinePrim(path + "/fit", "Xform")
    inner = stage.DefinePrim(path + "/fit/asset", "Xform")
    if key == "person" or key == "rider":
        inner.GetReferences().AddReference(A(key), "/Item")
        inner.GetAttribute("xformOp:rotateXYZ").Set(Gf.Vec3d(0, 0, 0))
        poser.apply(stage, inner, path + "/Pose")
        corners = np.array([[x, y, z] for z in (0.0, 1.8) for x, y in ((-0.2, -0.27), (0.2, -0.27), (0.2, 0.27), (-0.2, 0.27))])
        return dict(path=path, cls=cls, t=t_op, r=r_op, c=corners, big=0.5)
    if key == "pile":
        for j, (n, (px, py, pz), yaw) in enumerate(pr.PILE):
            c = stage.DefinePrim(f"{inner.GetPath()}/c{j}", "Xform")
            pr._set_xform(c, t=(px, py, pz), yaw_deg=yaw)
            a_ = stage.DefinePrim(f"{inner.GetPath()}/c{j}/asset", "Xform")
            a_.GetReferences().AddReference(A(n), "/Item")
            pr._set_xform(a_, s=0.01)
    elif key.startswith("m:"):
        inner.GetReferences().AddReference(M(key[2:]), "/" + key[2:])
    else:
        inner.GetReferences().AddReference(A(key), "/Item")
    mn, mx = pr._local_bbox(stage, inner)
    mn, mx = mn * unit, mx * unit
    ext = np.maximum(mx - mn, 1e-3)
    s = min(L / ext[0], Hh / ext[2]) if L and Hh else 1.0
    ctr = (mn + mx) / 2
    xf = UsdGeom.Xformable(inner)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(-ctr[0], -ctr[1], -mn[2]))
    if unit != 1.0:
        xf.AddScaleOp().Set(Gf.Vec3f(unit))
    pr._set_xform(fit, s=s)
    e = ext * s / 2
    corners = np.array([[x, y, z] for z in (0.0, ext[2] * s) for x, y in ((-e[0], -e[1]), (e[0], -e[1]), (e[0], e[1]), (-e[0], e[1]))])
    return dict(path=path, cls=cls, t=t_op, r=r_op, c=corners, big=float(max(e[0], e[1])))


for cls, entries in POOL.items():
    for ent in entries:
        key, copies = ent[0], ent[1]
        unit, L, Hh = (ent[2], ent[3], ent[4]) if len(ent) > 2 else (1.0, 0, 0)
        if not (key == "pile" or key.startswith("m:") or index.get(key)):
            continue
        for k in range(copies):
            items.append(add_item(cls, key, k, unit, L, Hh))
for key in DISTRACT:
    if index.get(key):
        it_ = add_item(DISTRACT_CLS[key], key, 0)
        it_["distract"] = True
        items.append(it_)
pr.lights_off(stage, "/World/Pool")
pr.strip_physics(stage, "/World/Pool")
print("pool", len(items), flush=True)


def hide(it):
    UsdGeom.Imageable(stage.GetPrimAtPath(it["path"])).GetVisibilityAttr().Set("invisible")
    it["t"].Set(Gf.Vec3d(ox, oy - 500, -50))


for it in items:
    it["r"].Set(0.0)
    hide(it)
C = rig["camera"]
L = rig["lidar"]
lidar_ann, lidar_prim = None, None
if True:  # v2: LiDAR for every image
    import carb  # noqa: E402
    import omni.kit.commands  # noqa: E402
    import omni.replicator.core as rep  # noqa: E402

    settings = carb.settings.get_settings()
    settings.set("/app/sensors/nv/lidar/profileBaseFolder", list(settings.get("/app/sensors/nv/lidar/profileBaseFolder") or []) + [os.path.join(ISAAC, "lidar_configs").replace(chr(92), "/") + "/"])
    lx, ly, lz, lw = L["q_xyzw"]
    _, lidar_prim = omni.kit.commands.execute("IsaacSensorCreateRtxLidar", path="/World/" + L["frame"], parent=None, config="OS1_REV6_128ch10hz3600res_capstone",
                                              translation=Gf.Vec3d(*L["t"]), orientation=Gf.Quatd(lw, Gf.Vec3d(lx, ly, lz)))
    lidar_rp = rep.create.render_product(lidar_prim.GetPath(), [1, 1], name="lidar_rp")
    lidar_ann = rep.AnnotatorRegistry.get_annotator("RtxSensorCpuIsaacCreateRTXLidarScanBuffer")
    lidar_ann.initialize(keepOnlyPositiveDistance=False, transformPoints=False)
    lidar_ann.attach([lidar_rp])
camera = Camera(prim_path="/World/" + C["frame"], resolution=(W, H))
world.reset()
camera.initialize()
camera.set_world_pose(np.array(C["t"]), np.array([C["q_xyzw"][3], *C["q_xyzw"][:3]]), camera_axes="usd")
h_ap = 2.0955
camera.set_horizontal_aperture(h_ap)
camera.set_focal_length(h_ap * C["K"][0] / W)
camera.set_clipping_range(0.05, 2000.0)
cam = Cam(C["q_xyzw"], C["t"], C["K"])
if a.vary or a.depth_plate:
    camera.add_distance_to_image_plane_to_frame()
BG_LABELS = [yolo_line(CID[c], b) for c, b in background_boxes(cam, margin=1.0) if c in CID]  # parked objects are real here, so label them
rig_now = dict(yaw=0.0)
ORIGINAL_SHARE = 0.25  # part of the images keeps the recorded mount


def set_rig():
    """Camera and LiDAR share a mount that moves; the LiDAR can also tilt on its own. Returns the Cam used for labels."""
    r = dict(yaw=0.0, pitch=0.0, roll=0.0, focal=1.0, dx=0.0, dy=0.0, dz=0.0, l_pitch=0.0, l_roll=0.0, l_yaw=0.0)
    if random.random() >= ORIGINAL_SHARE:
        r.update(yaw=random.uniform(-30, 30), pitch=random.uniform(-10, 10), roll=random.uniform(-3, 3), focal=random.uniform(0.8, 1.25),
                 dx=random.uniform(-5, 5), dy=random.uniform(-5, 5), dz=random.uniform(-2.5, 6.5),
                 l_pitch=random.uniform(-15, 15), l_roll=random.uniform(-15, 15), l_yaw=random.uniform(-180, 180))
    d = np.array([r["dx"], r["dy"], r["dz"]])
    Rz = Rot.from_euler("z", r["yaw"], degrees=True)
    q = (Rz * Rot.from_quat(C["q_xyzw"]) * Rot.from_euler("x", r["pitch"], degrees=True) * Rot.from_euler("z", r["roll"], degrees=True)).as_quat()
    t = np.array(C["t"]) + d
    K = list(C["K"])
    K[0] *= r["focal"]
    K[4] *= r["focal"]
    camera.set_world_pose(t, np.array([q[3], q[0], q[1], q[2]]), camera_axes="usd")
    camera.set_focal_length(h_ap * K[0] / W)
    lq = (Rz * Rot.from_quat(L["q_xyzw"]) * Rot.from_euler("y", r["l_pitch"], degrees=True) * Rot.from_euler("x", r["l_roll"], degrees=True) * Rot.from_euler("z", r["l_yaw"], degrees=True)).as_quat()
    lt = np.array(L["t"]) + d
    for op in UsdGeom.Xformable(lidar_prim).GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            op.Set(Gf.Vec3d(*lt))
        elif op.GetOpType() == UsdGeom.XformOp.TypeOrient:
            old = op.Get()
            op.Set(type(old)(float(lq[3]), type(old.GetImaginary())(*map(float, lq[:3]))))
    r.update(cam_t=t.tolist(), cam_q=q.tolist(), K=K, lidar_t=lt.tolist(), lidar_q=lq.tolist())
    return r, Cam(q, t, K)


def visible(b, corners, depth, c_):
    """False when something nearer covers most of the box: the hull, a building or another object."""
    if depth is None:
        return True
    _, _, z = c_.project(corners)
    x0, y0, x1, y1 = (int(v) for v in b)
    roi = depth[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)]
    return roi.size == 0 or float(np.mean(roi < z.min() - 1.0)) <= 0.7



KEEP_OUT = [(40.0, 64.0, 16.0, 36.0), (82.0, 99.0, 9.5, 17.0), (-40.0, 21.0, 15.5, 25.5)]  # hull 1, stair tower, deck legs (eval x0,x1,y0,y1)
WEATHERS = list(pr.WEATHER)
OUT = os.path.join(HERE, "dataset", a.dataset, a.split)
for sub in ("images", "labels", "lidar", "meta"):
    os.makedirs(f"{OUT}/{sub}", exist_ok=True)


def sample_layout(yaw0=0.0):
    """Picks objects with no overlap, on the ground in the camera's view (x 6-90 m, inside the road/apron)."""
    groups = {}
    for it in items:
        groups.setdefault("_distract" if it.get("distract") else it["cls"], []).append(it)
    n = random.randint(4, 14)
    placed = []
    classes = [c for c in groups if c != "_distract"]
    # weight: people and rare classes appear often, mirrors what the recordings need
    pick = []
    for _ in range(n):
        c = "person" if random.random() < 0.22 else random.choice(classes)
        free = [i for i in groups[c] if i not in pick]
        if free:
            pick.append(random.choice(free))
    if random.random() < 0.35 and groups.get("_distract"):
        pick.append(random.choice(groups["_distract"]))
    for it in pick:
        for _ in range(25):
            dist = max(6.5, 3.0 * it["big"]) + (random.random() ** 1.6) * 75.0  # big machines do not stand next to the mast
            ang = math.radians(yaw0 + random.uniform(-46, 46))
            x, y = dist * math.cos(ang), dist * math.sin(ang)
            if not -26.0 + it["big"] < y < 60.0:
                continue
            if any(x0 - it["big"] < x < x1 + it["big"] and y0 - it["big"] < y < y1 + it["big"] for x0, x1, y0, y1 in KEEP_OUT):
                continue
            if any(math.hypot(x - p[1], y - p[2]) < it["big"] + p[0]["big"] + 0.6 for p in placed):
                continue
            placed.append((it, x, y, random.uniform(0, 360)))
            break
    return placed


def corners_world(it, x, y, yaw):
    c, s_ = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    R = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
    return it["c"] @ R.T + [x + ox, y + oy, 0.0]


current = []
for _ in range(20):
    world.step(render=True)
if a.dump_props:  # exact world boxes of the parked yard objects (common.BACKGROUND only approximates them)
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    rows = []
    root = stage.GetPrimAtPath("/World/Env/Props")
    for p in root.GetChildren():
        r_ = bc.ComputeWorldBound(p).ComputeAlignedRange()
        if r_.IsEmpty():
            continue
        mn, mx = r_.GetMin(), r_.GetMax()
        rows.append(dict(path=str(p.GetPath()), min=[mn[0], mn[1], mn[2]], max=[mx[0], mx[1], mx[2]]))
    json.dump(dict(ox=ox, oy=oy, props=rows), open(a.dump_props, "w"), indent=1)
    print("PROPS_SAVED", len(rows), flush=True)
    app.close()
    sys.exit(0)
if a.depth_plate:  # empty scene (every pool item hidden), fixed recording camera
    for _ in range(SETTLE * 3):
        world.step(render=True)
    d_ = camera.get_current_frame().get("distance_to_image_plane")
    np.save(a.depth_plate, np.asarray(d_, np.float32).reshape(H, W))
    print("DEPTH_PLATE_SAVED", a.depth_plate, flush=True)
    app.close()
    sys.exit(0)
done = 0
weather = "맑음"
import time  # noqa: E402

t_start = time.time()
for idx in range(a.start, a.start + a.n):
    for it, *_ in current:
        hide(it)
    if a.vary:
        rig_now, cam = set_rig()
    placed = sample_layout(rig_now["yaw"])
    labels, boxes = [], []
    for it, x, y, yaw in placed:
        cw = corners_world(it, x, y, yaw)
        b = box2d(cw, cam)
        boxes.append((it, x, y, yaw, b, math.hypot(x, y)))
    current = []
    for it, x, y, yaw, b, d in boxes:
        hidden = False
        if b is not None:  # drop objects mostly hidden behind a nearer one
            area = (b[2] - b[0]) * (b[3] - b[1])
            for jt, _, _, _, b2, d2 in boxes:
                if jt is it or b2 is None or d2 >= d:
                    continue
                ix = max(0, min(b[2], b2[2]) - max(b[0], b2[0])) * max(0, min(b[3], b2[3]) - max(b[1], b2[1]))
                if ix > 0.55 * area:
                    hidden = True
        if hidden:
            continue
        UsdGeom.Imageable(stage.GetPrimAtPath(it["path"])).GetVisibilityAttr().Set("inherited")
        it["t"].Set(Gf.Vec3d(x + ox, y + oy, 0.0))
        it["r"].Set(float(yaw))
        current.append((it, x, y, yaw))
        if b is not None and it["cls"] in CID:
            labels.append((it, x, y, yaw, b))
    hour = 12.0
    if a.vary:  # every preset gets a fair share, at a random clock hour and sun strength
        weather = random.choice(WEATHERS)
        hour = random.uniform(6.5, 17.5)
        pr.apply_weather(stage, weather, sun=pr.WEATHER[weather][0] * random.uniform(0.7, 1.3), hour=hour)
    elif idx % 5 == 0:  # weather changes every few layouts: 60 % clear like the recordings, the rest from the PDF presets
        weather = "맑음" if random.random() < 0.6 else random.choice(WEATHERS)
        pr.apply_weather(stage, weather)
    for _ in range(SETTLE):  # the camera output lags the stage by a few frames, and the denoiser needs them too
        world.step(render=True)
    img = camera.get_rgba()
    if img is None or np.size(img) < W * H * 3:
        continue
    rgb = np.asarray(img).reshape(H, W, -1)[..., :3].astype(np.uint8)
    name = f"s{a.seed}_{idx:06d}"
    Image.fromarray(rgb).save(f"{OUT}/images/{name}.jpg", quality=92)
    depth = None
    if a.vary:
        depth = camera.get_current_frame().get("distance_to_image_plane")
        depth = None if depth is None or np.size(depth) != W * H else np.asarray(depth).reshape(H, W)
    keep_objs, lines = [], list(BG_LABELS) if not a.vary else []
    for it, x, y, yaw, b in labels:
        cw = corners_world(it, x, y, yaw)
        if visible(b, cw, depth, cam):
            lines.append(yolo_line(CID[it["cls"]], b))
            keep_objs.append(dict(cls=it["cls"], x=x, y=y, yaw=yaw, box=list(map(float, b)), corners=cw.tolist(), path=it["path"]))
    if a.vary:
        for c_, b_ in background_boxes(cam, margin=1.0):
            if c_ in CID:
                lines.append(yolo_line(CID[c_], b_))
    arr = lidar_ann.get_data()
    arr = arr.get("data") if isinstance(arr, dict) else arr
    P = np.asarray(arr, np.float32).reshape(-1, 3)
    P = P[(P * P).sum(1) > 1e-4]
    np.savez(f"{OUT}/lidar/{name}.npz", p=np.clip(np.round(P * 100), -32767, 32767).astype(np.int16))  # centimetres, LiDAR frame
    shown = {o["path"] for o in keep_objs}
    all_objs = [dict(cls=it["cls"], path=it["path"], x=x, y=y, yaw=yaw, corners=corners_world(it, x, y, yaw).tolist(), labelled=it["path"] in shown,
                     distract=bool(it.get("distract"))) for it, x, y, yaw in current]
    rig_full = rig_now if a.vary else dict(rig_now, cam_t=list(C["t"]), cam_q=list(C["q_xyzw"]), K=list(C["K"]), lidar_t=list(L["t"]), lidar_q=list(L["q_xyzw"]))
    json.dump(dict(weather=weather, hour=hour, rig=rig_full, objects=keep_objs, all_objects=all_objs), open(f"{OUT}/meta/{name}.json", "w", encoding="utf-8"), ensure_ascii=False)
    with open(f"{OUT}/labels/{name}.txt", "w") as f:
        f.write("\n".join(lines))
    done += 1
    if done % 50 == 0:
        print(f"SYNTH {done}/{a.n} {done / (time.time() - t_start):.2f} img/s", flush=True)
print("SYNTH_DONE", done, flush=True)
app.close()
