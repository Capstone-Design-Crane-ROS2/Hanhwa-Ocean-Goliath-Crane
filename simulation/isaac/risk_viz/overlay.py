"""Risk-zone overlay prims for run_isaac.py --risk-overlay (visual only, for snapshots).

Ground bands from the crane face (eval x = 0): WARNING 0-2 m, CAUTION 2-5 m, 'velocity unknown' CAUTION 5-UNK m.
Each object gets a wireframe of its GT box coloured by its risk level.
"""
import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

COL = {2: (0.85, 0.04, 0.03), 1: (1.0, 0.38, 0.0), 0: (0.05, 0.75, 0.25), "unk": (0.95, 0.82, 0.15), "line": (1, 1, 1)}


def _mat(stage, name, rgb, emit=0.6):
    path = f"/World/RiskOverlay/Looks/{name}"
    m = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/S")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[c * emit for c in rgb]))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return m


def _cuboid(stage, path, center, size, yaw_deg, mat, rgb):
    xf = UsdGeom.Xform.Define(stage, path)
    ops = UsdGeom.Xformable(xf)
    ops.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    ops.AddRotateZOp().Set(float(yaw_deg))
    ops.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    m = UsdGeom.Mesh.Define(stage, path + "/m")
    pts = [(x, y, z) for z in (-0.5, 0.5) for y in (-0.5, 0.5) for x in (-0.5, 0.5)]
    faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in pts]))
    m.CreateFaceVertexCountsAttr(Vt.IntArray([4] * 6))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray([i for f in faces for i in f]))
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*rgb)]))
    m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(-0.5, -0.5, -0.5), Gf.Vec3f(0.5, 0.5, 0.5)]))
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)


def _bar(stage, path, a, b, w, mat, rgb):
    a, b = np.asarray(a, float), np.asarray(b, float)
    v = b - a
    L = float(np.linalg.norm(v))
    if L < 1e-6:
        return
    c = (a + b) / 2
    # orient a unit cube's x axis along v: yaw then pitch
    yaw = np.degrees(np.arctan2(v[1], v[0]))
    pitch = -np.degrees(np.arcsin(np.clip(v[2] / L, -1, 1)))
    xf = UsdGeom.Xform.Define(stage, path)
    ops = UsdGeom.Xformable(xf)
    ops.AddTranslateOp().Set(Gf.Vec3d(*map(float, c)))
    ops.AddRotateZOp().Set(float(yaw))
    ops.AddRotateYOp().Set(float(pitch))
    ops.AddScaleOp().Set(Gf.Vec3f(L + w, w, w))
    _cuboid(stage, path + "/c", (0, 0, 0), (1, 1, 1), 0, mat, rgb)


def build(stage, scene, ov, log=print):
    ef = scene["eval_frame"]

    def w(x, y, z):  # eval -> world
        return (ef["ox"] + x / ef["dx"], ef["oy"] + y / ef["sy"], z)

    UsdGeom.Xform.Define(stage, "/World/RiskOverlay")
    mats = {k: _mat(stage, f"m_{k}", c, 0.25) for k, c in COL.items()}
    for bp in ("/World/Env/LidarBackdrop", "/World/Env/StructLidar"):  # LiDAR-only stand-ins, never meant for a camera
        bd = stage.GetPrimAtPath(bp)
        if bd and bd.IsValid():
            UsdGeom.Imageable(bd).MakeInvisible()
    zone = UsdGeom.Xform.Define(stage, "/World/RiskOverlay/zone")  # bands ride with the crane (2nd release S10)
    if not zone.GetOrderedXformOps():
        zone.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0))
    Y = float(ov.get("band_half_width", 30.0))
    unk = float(ov.get("unk", 8.0))
    z = 0.03
    bands = [(0.0, 2.0, 2), (2.0, 5.0, 1), (5.0, unk, "unk")]
    for i, (x0, x1, k) in enumerate(bands):
        if k == "unk":  # dashed: CAUTION here only while the object's velocity is still unknown
            for n, y0 in enumerate(np.arange(-Y, Y, 3.0)):
                cx, cy, _ = w((x0 + x1) / 2, y0 + 0.9, 0)
                _cuboid(stage, f"/World/RiskOverlay/zone/band{i}_{n}", (cx, cy, z), (x1 - x0, 1.8, 0.02), 0, mats[k], COL[k])
            continue
        cx, cy, _ = w((x0 + x1) / 2, 0, 0)
        _cuboid(stage, f"/World/RiskOverlay/zone/band{i}", (cx, cy, z), (x1 - x0, 2 * Y, 0.02), 0, mats[k], COL[k])
    for i, x in enumerate([0.0, 2.0, 5.0, unk]):
        cx, cy, _ = w(x, 0, 0)
        _cuboid(stage, f"/World/RiskOverlay/zone/line{i}", (cx, cy, z + 0.015), (0.25 if x == 0 else 0.10, 2 * Y, 0.02), 0,
                mats["line"], COL["line"])
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    for j, o in enumerate(ov["objects"]):
        E = np.asarray(o["corners_eval"], float)
        P = [w(*p) for p in E]
        lv = int(o["level"])
        size = float(np.ptp(E[:, :2], axis=0).max())
        th = 0.07 if size < 1.5 else 0.12
        for k, (a, b) in enumerate(edges):
            _bar(stage, f"/World/RiskOverlay/obj{j}/e{k}", P[a], P[b], th, mats[lv], COL[lv])
    log(f"risk overlay: bands 0/2/5/{unk:g} m, {len(ov['objects'])} object frames")


class Live:
    """Bands plus per-object frames whose position follows the motion and whose colour follows the
    risk time line (risk_eval.timeline: thresholds, 1/2-frame raise, 2 s clear with +1 m/+1 s)."""

    def __init__(self, stage, scene, log=print, unk=8.0):
        import os, sys
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import risk_eval
        import scene_lib
        self.re, self.sl = risk_eval, scene_lib
        self.stage, self.log, self.unk = stage, log, unk
        build(stage, scene, dict(objects=[], unk=unk), log)
        self.mats = {k: UsdShade.Material.Get(stage, f"/World/RiskOverlay/Looks/m_{k}") for k in (0, 1, 2)}
        self.bag = None
        self.rebuild(scene)

    def rebuild(self, scene):
        st = self.stage
        if st.GetPrimAtPath("/World/RiskOverlay/live"):
            st.RemovePrim("/World/RiskOverlay/live")
        UsdGeom.Xform.Define(st, "/World/RiskOverlay/live")
        self.scene, self.bag = scene, scene["bag_name"]
        self.tl = self.re.timeline(scene, self.unk)
        self.objs = []
        edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
        for j, o in enumerate(scene["objects"]):
            g = f"/World/RiskOverlay/live/obj{j}"
            op = UsdGeom.Xformable(UsdGeom.Xform.Define(st, g)).AddTranslateOp()
            op.Set(Gf.Vec3d(0, 0, 0))
            P = np.asarray(o["box_corners_world"], float)
            th = 0.07 if float(np.ptp(P[:, :2], axis=0).max()) < 1.5 else 0.12
            for k, (a, b) in enumerate(edges):
                _bar(st, f"{g}/e{k}", P[a], P[b], th, self.mats[0], COL[0])
            meshes = [p for p in st.GetPrimAtPath(g).GetAllChildren()]
            meshes = [m for e in meshes for m in _descend(e) if m.GetTypeName() == "Mesh"]
            self.objs.append(dict(o=o, op=op, meshes=meshes, lv=0))
        self.log(f"risk live overlay: {self.bag}, {len(self.objs)} objects, {len(self.tl['t'])} steps")

    def index(self, t_ns):
        i = int(round((t_ns * 1e-9 - self.tl["t0"]) * self.tl["hz"]))
        return min(max(i, 0), len(self.tl["t"]) - 1)

    def update(self, t_ns, scene=None):
        if scene is not None and scene["bag_name"] != self.bag:
            self.rebuild(scene)
        i = self.index(t_ns)
        if self.scene.get("crane_motion"):
            z = UsdGeom.Xformable(self.stage.GetPrimAtPath("/World/RiskOverlay/zone")).GetOrderedXformOps()[0]
            z.Set(Gf.Vec3d(self.sl.crane_travel(self.scene, t_ns * 1e-9), 0.0, 0.0))
        for k, ob in enumerate(self.objs):
            o = ob["o"]
            if o.get("moving"):
                dx, dy = self.sl.motion_offset(o, t_ns * 1e-9, self.scene)
                ob["op"].Set(Gf.Vec3d(dx, dy, 0.0))
            lv = self.tl["objects"][k]["level"][i]
            if lv != ob["lv"]:
                for m in ob["meshes"]:
                    UsdShade.MaterialBindingAPI(m).Bind(self.mats[lv])
                ob["lv"] = lv
        return self.hud(i)

    def hud(self, i):
        if not self.objs:
            return dict(level=0, d=None, ttc=None, cls=None, t=self.tl["t"][i])
        k = min(range(len(self.objs)), key=lambda k: self.tl["objects"][k]["d"][i])
        ob = self.tl["objects"][k]
        return dict(level=self.tl["scene"][i], d=ob["d"][i], ttc=ob["ttc"][i], cls=ob["cls"], t=self.tl["t"][i])


def _descend(p):
    yield p
    for c in p.GetAllChildren():
        yield from _descend(c)
