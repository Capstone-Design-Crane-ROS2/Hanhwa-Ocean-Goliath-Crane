"""Photoreal scene for run_isaac.py (Isaac Sim 4.2, pxr only).

build_environment(): ground (concrete + road), painted markings measured from the recordings, the blue
hangar, the shipyard background, an invisible-to-camera LiDAR backdrop behind the crane, sun + sky.
place_objects(): GT objects with the original NVIDIA assets where they match the GT boxes exactly
(placed with the recorded world pose) and Blender models elsewhere (fitted to the GT box).
"""
import json
import math
import re
import os

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, UsdSkel, Vt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
A = os.path.join(ROOT, "a")
TEX = os.path.join(A, "tex")


def apath(*p):
    return os.path.join(A, *p).replace("\\", "/")


def lin(rgb):
    def f(c):
        c = c / 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return Gf.Vec3f(*[f(c) for c in rgb])


# --------------------------------------------------------------------------- materials / meshes
_mats = {}


def omnipbr(stage, name, rgb=(200, 200, 200), rough=0.6, metal=0.0, tex=None, normal=None, rough_tex=None, tint=None,
            emissive=None, emissive_intensity=0.0):
    if name in _mats:
        return _mats[name]
    path = f"/World/Looks/{name}"
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    sh.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    sh.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(lin(rgb))
    sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(float(rough))
    sh.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(float(metal))
    if tex:
        sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(tex))
        if tint is not None:
            sh.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*tint))
    if normal:
        inp = sh.CreateInput("normalmap_texture", Sdf.ValueTypeNames.Asset)
        inp.Set(Sdf.AssetPath(normal))
        inp.GetAttr().SetColorSpace("raw")  # data texture: sRGB decoding would tilt every normal
    if rough_tex:
        inp = sh.CreateInput("reflectionroughness_texture", Sdf.ValueTypeNames.Asset)
        inp.Set(Sdf.AssetPath(rough_tex))
        inp.GetAttr().SetColorSpace("raw")
        sh.CreateInput("reflection_roughness_texture_influence", Sdf.ValueTypeNames.Float).Set(1.0)
    if emissive is not None:
        sh.CreateInput("enable_emission", Sdf.ValueTypeNames.Bool).Set(True)
        sh.CreateInput("emissive_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
        sh.CreateInput("emissive_intensity", Sdf.ValueTypeNames.Float).Set(float(emissive_intensity))
    mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
    _mats[name] = mat
    return mat


def mesh(stage, path, pts, faces, uv=None, material=None, double=False, collide=True):
    path = re.sub(r"[^A-Za-z0-9_/]", "_", path)  # names built from coordinates may contain '.' or '-'
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in pts]))
    m.CreateFaceVertexCountsAttr(Vt.IntArray([len(f) for f in faces]))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray([int(i) for f in faces for i in f]))
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateDoubleSidedAttr(double)
    if uv is not None:
        pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        pv.Set(Vt.Vec2fArray([Gf.Vec2f(float(a), float(b)) for a, b in uv]))
    pts_np = np.asarray(pts, float)
    m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*pts_np.min(0)), Gf.Vec3f(*pts_np.max(0))]))
    if material is not None:
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(material)
    if collide:
        UsdPhysics.CollisionAPI.Apply(m.GetPrim())
    return m


class QuadBatch:
    """Many flat quads (decals) in one mesh."""

    def __init__(self):
        self.pts, self.faces = [], []

    def quad(self, corners):
        i = len(self.pts)
        self.pts += corners
        self.faces.append((i, i + 1, i + 2, i + 3))

    def segment(self, p0, p1, w, z):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        d = p1 - p0
        n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9) * w / 2
        self.quad([(*(p0 - n), z), (*(p1 - n), z), (*(p1 + n), z), (*(p0 + n), z)])

    def rect(self, x0, x1, y0, y1, z):
        self.quad([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)])


def box_mesh_pts(c, size, yaw=0.0):
    """8 corners + 6 quads of a box centred at c (x, y, z) with size (L, W, H), rotated by yaw."""
    L, W, H = size
    cy, sy = math.cos(yaw), math.sin(yaw)
    pts = []
    for z in (-H / 2, H / 2):
        for (a, b) in ((-L / 2, -W / 2), (L / 2, -W / 2), (L / 2, W / 2), (-L / 2, W / 2)):
            pts.append((c[0] + a * cy - b * sy, c[1] + a * sy + b * cy, c[2] + z))
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return pts, faces


# --------------------------------------------------------------------------- environment
GLYPHS = {  # monoline glyphs in a unit cell (u right, v up), segments of polylines
    "0": [[(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]],
    "1": [[(0.35, 0), (0.35, 1), (0.15, 0.65)]],  # flag points left (measured on the S1b frame)
    "2": [[(0, 1), (1, 1), (1, 0.5), (0, 0.5), (0, 0), (1, 0)]],
    "3": [[(0, 1), (1, 1), (1, 0), (0, 0)], [(0.15, 0.5), (1, 0.5)]],
    "4": [[(0, 1), (0, 0.5), (1, 0.5)], [(0.8, 1), (0.8, 0)]],
    "5": [[(1, 1), (0, 1), (0, 0.5), (1, 0.5), (1, 0), (0, 0)]],
    "6": [[(1, 1), (0, 1), (0, 0), (1, 0), (1, 0.5), (0, 0.5)]],
    "7": [[(0, 1), (1, 1), (0.45, 0)]],
    "8": [[(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)], [(0, 0.5), (1, 0.5)]],
    "9": [[(1, 0.5), (0, 0.5), (0, 1), (1, 1), (1, 0), (0, 0)]],
    "M": [[(0.13, 0), (0, 0.74), (0.24, 1), (0.52, 0.74), (0.78, 1), (1, 0.74), (1, 0)]],  # angular lower-case m
}


class Environment:
    def __init__(self, stage, scene, log=print):
        self.stage, self.scene, self.log = stage, scene, log
        ef = scene["eval_frame"]
        self.ox, self.oy, self.dx, self.sy = ef["ox"], ef["oy"], ef["dx"], ef["sy"]
        UsdGeom.Xform.Define(stage, "/World/Env")
        UsdGeom.Xform.Define(stage, "/World/Looks")
        self.camera = None

    def set_camera(self, K, q_xyzw, t):
        x, y, z, w = q_xyzw
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        self.camera = (np.array(K).reshape(3, 3), R, np.array(t))

    def w(self, x, y, z=0.0):
        """eval -> world"""
        return (self.ox + x / self.dx, self.oy + y / self.sy, z)

    def wp(self, pts):
        return [self.w(*p) for p in pts]

    # ground ------------------------------------------------------------------
    def ground(self, albedo_gain=1.0):
        st = self.stage
        g = albedo_gain
        conc = omnipbr(st, "Concrete", tex=os.path.join(TEX, "concrete_albedo.png").replace("\\", "/"),
                       rough_tex=os.path.join(TEX, "concrete_rough.png").replace("\\", "/"), rough=0.8, tint=(g, g, g),
                       normal=os.path.join(TEX, "concrete_normal.png").replace("\\", "/"))
        asph = omnipbr(st, "RoadSurface", tex=os.path.join(TEX, "asphalt_albedo.png").replace("\\", "/"), rough=0.85, tint=(g, g, g))
        T = 4.0
        def plane(path, x0, x1, y0, y1, mat):
            pts = self.wp([(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)])
            uv = [(p[0] / T, p[1] / T) for p in pts]
            mesh(st, path, pts, [(0, 1, 2, 3)], uv, mat)
        plane("/World/Env/GroundConcrete", -120, 320, -3.25, 160, conc)
        plane("/World/Env/GroundRoad", -120, 320, -27.6, -3.25, asph)
        plane("/World/Env/GroundBeyond", -120, 320, -140, -27.6, conc)  # under / behind the hangar

    def markings(self, gain=1.0):
        st = self.stage
        z = 0.004
        def c(rgb):
            return tuple(min(255, v * gain) for v in rgb)
        groups = {"yellow": (QuadBatch(), omnipbr(st, "PaintYellow", c((254, 250, 22)), rough=0.55)),
                  "lane": (QuadBatch(), omnipbr(st, "PaintLane", c((254, 250, 212)), rough=0.55)),
                  "white": (QuadBatch(), omnipbr(st, "PaintWhite", c((252, 252, 250)), rough=0.55)),
                  "black": (QuadBatch(), omnipbr(st, "PaintBlack", (14, 16, 26), rough=0.5))}
        Y, LN, WH, BK = (groups[k][0] for k in ("yellow", "lane", "white", "black"))
        Y.rect(-100, 300, -0.79, 0.69, z)                       # centre stripe (measured)
        for k in range(-12, 34):                                 # lane dashes (period 9.07 m, 3.65 x 0.66 m)
            cx = 2.12 + 9.07 * k
            for yl in (-4.175, -13.11, -22.045):  # third line found inside the hangar shadow
                LN.rect(cx - 1.825, cx + 1.825, yl - 0.33, yl + 0.33, z)
        BK.rect(-100, 300, -3.265, -3.235, z)                   # joint between the concrete apron and the road
        WH.rect(0.0, 110.0, 2.675, 2.725, z)                    # ruler line with 1 m ticks
        for k in range(0, 110):
            WH.rect(k + 0.115, k + 0.165, 2.7, 3.4, z)
        sw = 0.075
        for N in range(10, 101, 10):
            text = str(N)
            xb, h = N + 1.16, 2.47                                # baseline (viewer bottom) and glyph height
            for i, ch in enumerate(text + "M"):
                yc = 1.5 + 1.75 * i                               # measured cell starts: 1.5, 3.25, 5.0 m
                wcell = 1.1 if ch == "M" else 1.35
                for line in GLYPHS[ch]:
                    for (u0, v0), (u1, v1) in zip(line[:-1], line[1:]):
                        # text is read from the far end: u -> +y, v (up) -> -x
                        BK.segment((xb - v0 * h, yc + u0 * wcell), (xb - v1 * h, yc + u1 * wcell), sw, z + 0.001)
            BK.segment((N, -0.75), (N, 0.72), 0.04, z + 0.001)   # 10 m mark across the stripe
            BK.segment((N, -0.75), (N - 1.2, -0.75), 0.04, z + 0.001)
            BK.segment((N + 1.17, 0.84), (N - 1.25, 0.84), 0.05, z + 0.001)  # long tick just left of the stripe
            Y.rect(N + 1.15, N + 1.19, 1.4, 3.6, z)
        for name, (qb, mat) in groups.items():
            if qb.pts:
                mesh(st, f"/World/Env/Marks_{name}", self.wp(qb.pts), qb.faces, None, mat, collide=False)

    # hangar ------------------------------------------------------------------
    def hangar(self):
        st = self.stage
        wall = omnipbr(st, "HangarCladding", tex=os.path.join(TEX, "corrugated_albedo.png").replace("\\", "/"),
                       normal=os.path.join(TEX, "corrugated_normal.png").replace("\\", "/"), rough=0.35, metal=HANGAR_METAL, tint=HANGAR_TINT,
                       emissive=HANGAR_EMIT, emissive_intensity=HANGAR_GLOW)  # stands in for the glossy sky reflection
        trim = omnipbr(st, "HangarTrim", (30, 70, 190), rough=0.4, metal=0.4, emissive=HANGAR_EMIT,
                       emissive_intensity=HANGAR_GLOW * 0.8)  # door frames are painted like the cladding
        door_m = omnipbr(st, "HangarDoor", tex=os.path.join(TEX, "corrugated_albedo.png").replace("\\", "/"),
                         normal=os.path.join(TEX, "corrugated_normal.png").replace("\\", "/"), rough=0.4, metal=HANGAR_METAL, tint=HANGAR_TINT,
                         emissive=HANGAR_EMIT, emissive_intensity=HANGAR_GLOW)
        base_m = omnipbr(st, "HangarBase", (95, 98, 105), rough=0.8)
        yf, x0, x1, H, D = -27.35, -90.0, 96.0, 14.5, 45.0  # front wall ends at x ~ 93-96 m; H from its shadow edge on the road
        # front wall (UV: 2 m tiles), side walls and roof
        def wall_quad(path, p, uvsc=2.0, mat=wall):
            P = self.wp(p)
            uv = [((q[0] + q[1]) / uvsc, q[2] / uvsc) for q in P]
            mesh(st, path, P, [(0, 1, 2, 3)], uv, mat, double=True)
        wall_quad("/World/Env/HangarFront", [(x0, yf, 0), (x1, yf, 0), (x1, yf, H), (x0, yf, H)])
        wall_quad("/World/Env/HangarBack", [(x0, yf - D, 0), (x1, yf - D, 0), (x1, yf - D, H), (x0, yf - D, H)])
        wall_quad("/World/Env/HangarEndA", [(x0, yf, 0), (x0, yf - D, 0), (x0, yf - D, H), (x0, yf, H)])
        wall_quad("/World/Env/HangarEndB", [(x1, yf, 0), (x1, yf - D, 0), (x1, yf - D, H), (x1, yf, H)])
        P = self.wp([(x0, yf + 0.6, H + 0.3), (x1, yf + 0.6, H + 0.3), (x1, yf - D, H + 1.8), (x0, yf - D, H + 1.8)])
        mesh(st, "/World/Env/HangarRoof", P, [(0, 1, 2, 3)], None, trim, double=True)
        pts, faces = box_mesh_pts(self.w((x0 + x1) / 2, yf + 0.35, H + 0.15), (x1 - x0, 0.7, 0.3))
        mesh(st, "/World/Env/HangarEave", pts, faces, None, trim)
        pts, faces = box_mesh_pts(self.w((x0 + x1) / 2, yf + 0.12, 0.25), (x1 - x0, 0.24, 0.5))
        mesh(st, "/World/Env/HangarPlinth", pts, faces, None, base_m)
        # sliding door bays: 4 leaves of 10 m x 12.5 m, stiffener rails, frame posts
        k = 0
        for bx in (10.0, 52.0):
            for j in range(4):
                cx = bx + j * 10.0 + 5.0
                pts, faces = box_mesh_pts(self.w(cx, yf + 0.25 + 0.12 * (j % 2), 6.5), (9.9, 0.18, 12.5))
                P = np.asarray(pts)
                uv = [((q[0] + q[1]) / 2.0, q[2] / 2.0) for q in P]
                mesh(st, f"/World/Env/Door_{k}", pts, faces, uv, door_m)
                for zr in (0.7, 6.2, 12.4):  # two big inset panels per leaf
                    pts, faces = box_mesh_pts(self.w(cx, yf + 0.4 + 0.12 * (j % 2), zr), (9.9, 0.14, 0.35))
                    mesh(st, f"/World/Env/DoorRail_{k}_{int(zr * 10)}", pts, faces, None, trim)
                for xs in (cx - 4.8, cx + 4.8):
                    pts, faces = box_mesh_pts(self.w(xs, yf + 0.4 + 0.12 * (j % 2), 6.5), (0.3, 0.14, 12.3))
                    mesh(st, f"/World/Env/DoorStile_{k}_{int(xs * 10)}", pts, faces, None, trim)
                pts, faces = box_mesh_pts(self.w(cx + 4.3 * (1 if j % 2 else -1), yf + 0.52 + 0.12 * (j % 2), 4.8), (0.12, 0.1, 0.5))
                mesh(st, f"/World/Env/DoorHandle_{k}", pts, faces, None, omnipbr(st, "HandleSteel", (190, 190, 195), rough=0.3, metal=0.9))
                k += 1
            pts, faces = box_mesh_pts(self.w(bx - 0.3, yf + 0.35, 7.0), (0.6, 0.7, 14.0))
            mesh(st, f"/World/Env/DoorPost_{k}", pts, faces, None, trim)
            pts, faces = box_mesh_pts(self.w(bx + 20.0, yf + 0.5, 13.4), (40.6, 0.5, 0.6))
            mesh(st, f"/World/Env/DoorHead_{k}", pts, faces, None, trim)

    # shipyard background (static across all recordings, positions from LiDAR + image back-projection)
    def _frustum_block(self, path, bot, top, zb, zt, ztop, mat, uv_scale=8.0):
        """Ship block: inverted truncated pyramid from the flat bottom (zb) to the widest section (zt),
        then vertical sides up to ztop. bot/top = (x0, x1, y0, y1) in eval coordinates."""
        def ring(r, z):
            x0, x1, y0, y1 = r
            return [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]
        pts = self.wp(ring(bot, zb) + ring(top, zt) + ring(top, ztop))
        faces = [(3, 2, 1, 0)]
        for a, b in ((0, 4), (4, 8)):
            for k in range(4):
                i, j = k, (k + 1) % 4
                faces.append((a + i, a + j, b + j, b + i))
        faces.append((8, 9, 10, 11))
        uv = [((p[0] + p[1]) / uv_scale, p[2] / uv_scale) for p in pts]
        mesh(self.stage, path, pts, faces, uv, mat)

    def _box(self, path, c, size, mat, yaw=0.0):
        pts, faces = box_mesh_pts(self.w(*c), size, yaw)
        mesh(self.stage, path, pts, faces, None, mat)

    def _cyl(self, path, c, r, h, mat, n=16):
        pts, faces = [], []
        for z in (0.0, h):
            for k in range(n):
                a = 2 * math.pi * k / n
                pts.append(self.w(c[0] + r * math.cos(a), c[1] + r * math.sin(a), c[2] + z))
        for k in range(n):
            faces.append((k, (k + 1) % n, n + (k + 1) % n, n + k))
        faces.append(tuple(range(n - 1, -1, -1)))
        faces.append(tuple(range(n, 2 * n)))
        mesh(self.stage, path, pts, faces, None, mat)

    def _strut(self, path, p0, p1, w, mat):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        d = p1 - p0
        L = np.linalg.norm(d)
        yaw = math.atan2(d[1], d[0])
        pitch = math.atan2(d[2], math.hypot(d[0], d[1]))
        c = (p0 + p1) / 2
        base = np.array([[sx * L / 2, sy * w / 2, sz * w / 2] for sz in (-1, 1) for (sx, sy) in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        cp, sp, cy, sy_ = math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
        Ry = np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])
        Rz = np.array([[cy, -sy_, 0], [sy_, cy, 0], [0, 0, 1]])
        P = (base @ Ry.T) @ Rz.T + c
        faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        mesh(self.stage, path, self.wp([tuple(p) for p in P]), faces, None, mat)

    def background(self):
        """Shipyard background, every piece placed from the accumulated LiDAR (a/env/env_eval.npy) and checked by
        projecting it into the original frames: hull 1 on keel blocks, the grey stair tower (front face x 83.8,
        y 12.6-16.0) with its straight yellow flight (x 87-97, y 10.4-12.9), the elevated deck on the left
        (y 16.2-24.5, z 4.2-8.1, ends at x 20) with a diagonal strut, and far hull blocks beyond LiDAR range."""
        st = self.stage
        hull = omnipbr(st, "HullPaint", tex=os.path.join(TEX, "hull_albedo.png").replace("\\", "/"), rough=0.55, metal=0.05)
        keel = omnipbr(st, "KeelConcrete", tex=os.path.join(TEX, "block_albedo.png").replace("\\", "/"), rough=0.85)
        grey = omnipbr(st, "TowerGrey", (196, 198, 200), rough=0.6, metal=0.2)
        dgrey = omnipbr(st, "SteelGrey", (120, 122, 126), rough=0.5, metal=0.5)
        grating = omnipbr(st, "Grating", (70, 72, 78), rough=0.7, metal=0.4)
        yellow = omnipbr(st, "SafetyYellow", (244, 200, 20), rough=0.4, metal=0.2)
        black = omnipbr(st, "Black", (25, 25, 27), rough=0.6)
        # hull 1: silhouette fit (photoreal/fit_hull.py); near-end face at x 42.3 from LiDAR
        self._frustum_block("/World/Env/Hull1", (42.6, 61.5, 22.2, 30.0), (42.0, 62.0, 18.0, 34.0), 1.8, 7.3, 24.0, hull)
        for k, x in enumerate((44.5, 49.0, 53.5, 58.0)):
            self._box(f"/World/Env/Keel1_{k}", (x, 26.1, 0.9), (2.4, 7.0, 1.8), keel)
        # far hull blocks (v ~ 30 px in the recordings => ~120-150 m away, no LiDAR returns)
        self._frustum_block("/World/Env/FarHull1", (136.0, 158.0, 14.0, 34.0), (134.0, 160.0, 9.0, 39.0), 2.6, 9.0, 21.0, hull)
        self._frustum_block("/World/Env/FarHull2", (150.0, 176.0, -18.0, 2.0), (148.0, 178.0, -23.0, 7.0), 2.6, 9.0, 19.0, hull)
        for k, x in enumerate(np.arange(138.0, 157.0, 4.5)):
            self._box(f"/World/Env/FarKeel1_{k}", (x, 24.0, 1.3), (2.4, 14.0, 2.6), keel)
        for k, x in enumerate(np.arange(152.0, 175.0, 4.5)):
            self._box(f"/World/Env/FarKeel2_{k}", (x, -8.0, 1.3), (2.4, 14.0, 2.6), keel)
        # stair tower: light grey core with panel joints, straight yellow flight rising towards it
        tx0, tx1, ty0, ty1, th = 83.8, 87.2, 12.6, 16.0, 18.0
        self._box("/World/Env/TowerCore", ((tx0 + tx1) / 2, (ty0 + ty1) / 2, th / 2), (tx1 - tx0, ty1 - ty0, th), grey)
        for k in range(1, int(th / 1.2)):
            self._box(f"/World/Env/TowerJoint_{k}", (tx0 - 0.01, (ty0 + ty1) / 2, 1.2 * k), (0.03, ty1 - ty0 + 0.02, 0.05), dgrey)
        self._box("/World/Env/TowerDoor", (tx0 - 0.02, 14.9, 1.1), (0.04, 1.0, 2.2), dgrey)
        fy0, fy1 = 10.6, 12.6
        x_lo, x_hi, z_top = 97.4, tx1, 7.2
        for y in (fy0, fy1):
            self._strut(f"/World/Env/Stringer_{y}", (x_lo, y, 0.15), (x_hi, y, z_top), 0.28, yellow)
            self._strut(f"/World/Env/Handrail_{y}", (x_lo, y, 1.15), (x_hi, y, z_top + 1.0), 0.06, yellow)
            for j in range(9):
                f = (j + 0.5) / 9
                xa, za = x_lo + (x_hi - x_lo) * f, 0.15 + (z_top - 0.15) * f
                self._strut(f"/World/Env/RailPost_{y}_{j}", (xa, y, za), (xa, y, za + 1.0), 0.05, yellow)
        n_steps = 36
        for j in range(n_steps):
            f = (j + 0.5) / n_steps
            self._box(f"/World/Env/Step_{j}", (x_lo + (x_hi - x_lo) * f, (fy0 + fy1) / 2, 0.15 + (z_top - 0.15) * f),
                      (0.28, fy1 - fy0 - 0.1, 0.04), grating)
        for j, xp in enumerate((95.0, 92.0, 89.0)):
            zp = 0.15 + (z_top - 0.15) * (x_lo - xp) / (x_lo - x_hi)
            for y in (fy0, fy1):
                self._strut(f"/World/Env/StairLeg_{j}_{y}", (xp, y, 0.0), (xp, y, zp - 0.1), 0.18, yellow)
            self._strut(f"/World/Env/StairBrace_{j}", (xp, fy0, 0.2), (xp, fy1, zp - 0.3), 0.08, yellow)
            if j < 2:
                xq = (95.0, 92.0, 89.0)[j + 1]
                zq = 0.15 + (z_top - 0.15) * (x_lo - xq) / (x_lo - x_hi)
                self._strut(f"/World/Env/StairDiag_{j}", (xp, fy0 - 0.05, 0.3), (xq, fy0 - 0.05, zq - 0.2), 0.08, yellow)
        self._box("/World/Env/StairLanding", (tx1 + 0.6, (fy0 + fy1) / 2, z_top), (1.4, fy1 - fy0 + 0.2, 0.12), grating)
        # elevated deck on the left (dark grating seen from above), posts, railing and a diagonal strut
        dx0, dx1, dy0, dy1, dz = -30.0, 20.0, 16.2, 24.5, 4.2
        self._box("/World/Env/Deck", ((dx0 + dx1) / 2, (dy0 + dy1) / 2, dz - 0.08), (dx1 - dx0, dy1 - dy0, 0.16), grating)
        self._box("/World/Env/DeckEdge", ((dx0 + dx1) / 2, dy0 + 0.05, dz - 0.15), (dx1 - dx0, 0.1, 0.3), dgrey)
        for x in np.arange(dx0 + 2.0, dx1 - 9.0, 8.0):
            for y in (dy0 + 0.3, dy1 - 0.3):
                self._box(f"/World/Env/DeckCol_{x}_{y}", (x, y, (dz - 0.4) / 2), (0.5, 0.5, dz - 0.4), dgrey)
        for x in np.arange(dx0 + 1.0, dx1 + 0.01, 2.0):
            self._strut(f"/World/Env/DeckPost_{x}", (x, dy0 + 0.05, dz), (x, dy0 + 0.05, dz + 1.1), 0.05, dgrey)
        self._strut("/World/Env/DeckRail", (dx0, dy0 + 0.05, dz + 1.1), (dx1, dy0 + 0.05, dz + 1.1), 0.06, dgrey)
        self._strut("/World/Env/DeckRailMid", (dx0, dy0 + 0.05, dz + 0.55), (dx1, dy0 + 0.05, dz + 0.55), 0.04, dgrey)
        self._strut("/World/Env/DeckStrut", (19.3, 17.0, dz), (14.5, 17.4, 14.5), 0.45, omnipbr(st, "StrutBrown", (125, 108, 100), rough=0.5, metal=0.3))
        for x in (6.0, 12.0):
            self._strut(f"/World/Env/DeckMast_{x}", (x, dy0 + 0.4, dz), (x, dy0 + 0.4, 14.5), 0.18, dgrey)
        # far-left yellow ground lines (y ~ 48 and ~ 61 by back-projection)
        lines = QuadBatch()
        for y in (48.3, 61.4):
            lines.rect(15.0, 260.0, y - 0.15, y + 0.15, 0.012)
        mesh(st, "/World/Env/FarLines", self.wp(lines.pts), lines.faces, None, omnipbr(st, "PaintYellowFar", (236, 214, 40), rough=0.55), collide=False)
        lx, ly = 49.2, 18.4
        for k in range(3):
            a = 2 * math.pi * k / 3
            self._strut(f"/World/Env/TripodLeg_{k}", (lx + 0.7 * math.cos(a), ly + 0.7 * math.sin(a), 0.0), (lx, ly, 1.6), 0.04, black)
        self._strut("/World/Env/TripodMast", (lx, ly, 1.5), (lx, ly, 2.6), 0.05, black)
        self._cyl("/World/Env/TripodLamp", (lx, ly, 2.55), 0.22, 0.32, yellow)

    def static_props(self, case_name=""):
        """Vehicles and equipment parked around the yard in every recording (+ scenario-specific extras)."""
        st = self.stage
        index = json.load(open(apath("index.json"), encoding="utf-8"))
        items = [("car", "v_sedan_silver", (51.6, -13.3), -100.0, 0.9), ("forklift", "forklift", (44.6, -15.0), 160.0, 0.01),
                 ("stacker", "stacker", (28.8, -19.6), 95.0, 0.01), ("stacker", "stacker", (63.4, -4.2), 180.0, 0.01),
                 ("stacker", "stacker", (86.6, 18.3), 180.0, 0.01), ("forklift", "forklift", (124.4, -12.9), 200.0, 0.01),
                 ("drum_truck", "drum_hand_truck", (37.5, 26.3), 30.0, 0.01), ("drum_truck", "drum_hand_truck", (28.8, 24.8), -60.0, 0.01),
                 ("car", "car_suv", (150.0, -13.5), -95.0, 0.85), ("car", "car_suv", (175.0, -14.0), -85.0, 0.85)]
        if case_name.startswith("cap01b"):  # the props gallery also has a road roller parked behind the row
            items.append(("road_roller", None, (28.5, 18.0), 127.0, 0.69))
        UsdGeom.Xform.Define(st, "/World/Env/Props")
        for k, (name, key, (x, y), yaw, unit) in enumerate(items):
            holder = UsdGeom.Xform.Define(st, f"/World/Env/Props/{name}_{k}").GetPrim()
            inner = st.DefinePrim(f"/World/Env/Props/{name}_{k}/asset", "Xform")
            if key is None:
                inner.GetReferences().AddReference(apath("models", name + ".usd"), "/" + name)
            elif index.get(key):
                inner.GetReferences().AddReference(apath(index[key]), "/Item")
            else:
                continue
            if unit != 1.0:
                _set_xform(inner, s=unit)
            _set_xform(holder, t=self.w(x, y, 0.0), yaw_deg=yaw)

    # LiDAR backdrop -------------------------------------------------------------
    def lidar_backdrop(self, env_npy, voxel=0.3):
        """Voxelised static structure behind the crane face (never in the camera view) so the rear sectors
        return like the recordings."""
        if not os.path.exists(env_npy):
            self.log("no LiDAR backdrop cloud:", env_npy)
            return
        E = np.load(env_npy)
        E = E[(E[:, 2] > 0.2) & (np.abs(E[:, 1] + 27.4) > 0.8)]
        # keep only structure the camera never sees (it is modelled properly where visible)
        if self.camera is not None:
            K, Rc, Tc = self.camera
            P = np.stack([E[:, 0] / self.dx + self.ox, E[:, 1] / self.sy + self.oy, E[:, 2]], 1)
            pc = (P - Tc) @ Rc
            Z = -pc[:, 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                u = K[0, 0] * pc[:, 0] / Z + K[0, 2]
                v = K[1, 1] * -pc[:, 1] / Z + K[1, 2]
            seen = (Z > 0.3) & (u > -60) & (u < 1980) & (v > -60) & (v < 1140)
            E = E[~seen]
        sel = E[E[:, 1] > -26.6]
        keys = np.unique(np.floor(sel / voxel).astype(np.int32), axis=0)
        pts, faces = [], []
        for k in keys:
            c = (k + 0.5) * voxel
            p, f = box_mesh_pts(self.w(*c), (voxel, voxel, voxel))
            i = len(pts)
            pts += p
            faces += [tuple(i + a for a in q) for q in f]
        mat = omnipbr(self.stage, "CraneSteel", (170, 120, 60), rough=0.5, metal=0.6)
        m = mesh(self.stage, "/World/Env/LidarBackdrop", pts, faces, None, mat, collide=False)
        # LiDAR stand-in for structure the camera never sees: keep its blocky shadow out of the images
        UsdGeom.PrimvarsAPI(m).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
        self.log(f"LiDAR backdrop: {len(keys)} voxels")

    # lights ------------------------------------------------------------------
    def lights(self, sun_el=59.0, sun_az_deg=-90.0, sun_intensity=3000.0, dome_intensity=900.0, hdri=None):
        st = self.stage
        # Kit adds /Environment/defaultLight to new stages; only our sun and sky may light the scene
        for p in list(st.Traverse()):
            if p.HasAPI(UsdLux.LightAPI) or p.GetTypeName().endswith("Light"):
                if not str(p.GetPath()).startswith("/World/Env/"):
                    self.log("removing stage light", p.GetPath())
                    st.RemovePrim(p.GetPath())
        sun = UsdLux.DistantLight.Define(st, "/World/Env/Sun")
        sun.CreateIntensityAttr(sun_intensity)
        sun.CreateAngleAttr(0.53)
        sun.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
        # direction towards the sun in eval frame -> world (dx = sy = 1 here)
        el, az = math.radians(sun_el), math.radians(sun_az_deg)
        s = Gf.Vec3d(math.cos(el) * math.cos(az) / self.dx, math.cos(el) * math.sin(az) / self.sy, math.sin(el)).GetNormalized()
        rot = Gf.Rotation(Gf.Vec3d(0, 0, 1), s)  # light shines along its -Z, so +Z points at the sun
        xf = UsdGeom.Xformable(sun)
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(rot.GetQuat())
        dome = UsdLux.DomeLight.Define(st, "/World/Env/Sky")
        dome.CreateIntensityAttr(dome_intensity)
        dome.CreateColorAttr(Gf.Vec3f(*SKY_TINT))  # skylight: the recordings' shadows are dark navy
        if hdri:
            dome.CreateTextureFileAttr(Sdf.AssetPath(hdri))
            dome.CreateTextureFormatAttr("latlong")
        self.sky_backdrop()

    def sky_backdrop(self):
        """Horizon haze: a far, sun-lit pale panel tilted back 60 deg, beyond the ground and LiDAR range."""
        st = self.stage
        mat = omnipbr(st, "Haze", HAZE_RGB, rough=1.0)
        pts = []
        for (y, z) in ((-900.0, -10.0), (900.0, -10.0), (900.0, 400.0), (-900.0, 400.0)):
            pts.append(self.w(650.0 + z * 0.577, y, z))  # top leans away (tan 30 deg)
        m = mesh(st, "/World/Env/HazePanel", pts, [(0, 1, 2, 3)], None, mat, double=True, collide=False)
        UsdGeom.PrimvarsAPI(m).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
        g = omnipbr(st, "Concrete", rough=0.8)  # reuse the apron material for the far ground
        P = self.wp([(320.0, -900.0, 0.0), (660.0, -900.0, 0.0), (660.0, 900.0, 0.0), (320.0, 900.0, 0.0)])
        mesh(st, "/World/Env/GroundFar", P, [(0, 1, 2, 3)], [(p[0] / 4.0, p[1] / 4.0) for p in P], g)


# --------------------------------------------------------------------------- objects
ORIGINAL = {  # class -> collected NVIDIA asset (cm, Z up) whose bbox equals the GT box
    "air_compressor": "air_compressor", "gas_cylinder_cart": "gas_cylinder_cart", "drum_hand_truck": "drum_hand_truck",
    "ibc_tank": "ibc_tank", "industrial_drum": "industrial_drum", "pallet": "pallet", "traffic_cone": "traffic_cone",
    "forklift": "forklift", "static_prop": "wood_crate_a05", "palletized_wood_crate": "wood_crate_a03",
    "wood_crate": "wood_crate_b04", "hand_cart": "bin_cart", "storage_rack": "rack_a01",
}
FIT_NVIDIA = {"car": ("car_suv", 1.0), "truck_empty": ("v_flatbed_blue", 1.0), "truck_loaded": ("v_flatbed_blue2", 1.0),
              "excavator": ("v_excavator", 1.0), "bicycle": ("v_bicycle_rider", 1.0),
              # 2nd release (2026-11-22) classes: closest NVIDIA vehicle, stretched into the GT box
              "car_sedan": ("car_camry", 1.0), "sedan_mid": ("v_sedan_silver", 1.0), "suv_sportage": ("car_suv", 1.0),
              "suv_sorento": ("car_suv", 1.0), "bus": ("v_bus", 1.0), "fire_pumper": ("v_fireengine", 1.0),
              "truck_flatbed": ("v_flatbed_blue", 1.0), "forklift_electric": ("forklift", 0.01)}  # recorded: a sit-down counterbalance truck, not a stacker
FIT_EXACT = {"car_sedan", "sedan_mid", "suv_sportage", "suv_sorento", "bus", "fire_pumper", "truck_flatbed",
             "forklift_electric", "van_starex", "van_staria", "ambulance_staria", "minibus"}  # always fill the GT box
FIT_FREE = {"truck_empty": (0.72, 0.85, 0.96), "truck_loaded": (0.72, 0.85, 0.96)}  # 7 m NVIDIA truck -> the recorded 4.9 m one  # class -> (real NVIDIA asset, metres per asset unit) scaled into the GT box
PILE = [("ply_b06", (0.0, -0.75, 0.0), 0.0), ("ply_b03", (0.45, 1.25, 0.0), 0.0),  # cargo_pile composition (m)
        ("ply_b01", (-0.7, -0.9, 1.02), 8.0), ("ply_b02", (0.55, -0.55, 1.02), -5.0), ("ply_b01", (0.6, 1.2, 1.02), 3.0)]
ASSET_YAW = {"forklift_electric": float(os.environ.get("B2_FORK_YAW", 90.0))}  # assets whose front is not +X (degrees about Z)
MAX_SCALE = {"bicycle": 1.0}  # life size: the recorded bicycle was blown up ~1.7x (1.2 m wheels, taller than the cars)
MODELS = {"truck_empty", "truck_loaded", "car", "excavator", "telehandler", "scissor_lift", "bicycle", "keel_block",
          "van_starex", "van_staria", "ambulance_staria", "minibus"}
BIKE_SCALE = 0.70 / 236.9  # Predator_Viz is Y-up in arbitrary units; its 236.9-unit wheel is a 700c wheel (0.70 m)
BIKE_YAW = 90.0  # asset +Z (front) -> local +X
BIKE_REAL_ASSET = False  # Predator_Viz is a part-by-part design demo, not an assembled bicycle: the Blender model is used
RIDER = dict(t=(-0.17, 0.0, 0.03), yaw=90.0)  # rider on the saddle, relative to the bicycle's footprint centre


def _set_xform(prim, t=None, q_wxyz=None, s=None, yaw_deg=None):
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    ops = []
    if t is not None:
        op = xf.AddTranslateOp()
        op.Set(Gf.Vec3d(*map(float, t)))
        ops.append(op)
    if q_wxyz is not None:
        w, x, y, z = map(float, q_wxyz)
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(w, x, y, z))
    if yaw_deg is not None:
        xf.AddRotateZOp().Set(float(yaw_deg))
    if s is not None:
        xf.AddScaleOp().Set(Gf.Vec3f(*map(float, s)) if hasattr(s, "__len__") else Gf.Vec3f(float(s)))
    return ops[0] if ops else None


def _local_bbox(stage, prim):
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"], useExtentsHint=False)
    r = bc.ComputeUntransformedBound(prim).ComputeAlignedRange()
    return np.array(r.GetMin()), np.array(r.GetMax())


def _fit(stage, path, holder, o, ref_file, ref_prim, unit, builder=None):
    """Scale an asset into the GT box: footprint centred, bottom on the ground, +X along the GT heading.
    Non-uniform scaling is used unless the box and the asset disagree strongly (then proportions are kept)."""
    fit = stage.DefinePrim(path + "/fit", "Xform")
    inner = stage.DefinePrim(path + "/fit/asset", "Xform")
    if builder is not None:
        builder(inner)
    else:
        inner.GetReferences().AddReference(ref_file, ref_prim)
    mn, mx = _local_bbox(stage, inner)
    mn, mx = mn * unit, mx * unit
    heading = o["world_yaw_deg"]
    (L, W, H), cxy, z0 = _box_frame(o["box_corners_world"], heading)
    ext = np.maximum(mx - mn, 1e-3)
    s = np.array([L / ext[0], W / ext[1], H / ext[2]])
    if s.max() / s.min() > 1.15 and o["object_class"] not in FIT_EXACT:  # GT boxes often include mirrors or riders: keep proportions, trust length/height
        s = np.full(3, min(s[0], s[2]))
    s = np.minimum(s, MAX_SCALE.get(o["object_class"], 9.0))
    if o["object_class"] in FIT_FREE and FIT_NVIDIA.get(o["object_class"]):
        s = np.array(FIT_FREE[o["object_class"]])
    _set_xform(fit, s=s)
    ctr = (mn + mx) / 2
    xf = UsdGeom.Xformable(inner)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(-ctr[0], -ctr[1], -mn[2]))
    if unit != 1.0:
        xf.AddScaleOp().Set(Gf.Vec3f(unit))
    op = _set_xform(holder, t=(cxy[0], cxy[1], z0), yaw_deg=heading)
    return op, np.round(s, 2).tolist()


def _box_frame(corners, heading_deg):
    """Extents of a GT box measured along the heading axes."""
    c = np.asarray(corners, float)
    hd = math.radians(heading_deg)
    f, l = np.array([math.cos(hd), math.sin(hd)]), np.array([-math.sin(hd), math.cos(hd)])
    xy = c[:, :2] - c[:4, :2].mean(0)
    return (np.ptp(xy @ f), np.ptp(xy @ l), c[:, 2].max() - c[:, 2].min()), c[:4, :2].mean(0), c[:, 2].min()


# joint -> (child joint, target direction of the bone in skeleton space); applied parent first
POSES = {
    "stand": [("L_Upperarm", "L_Forearm", (0.16, 0.06, -1.0)), ("R_Upperarm", "R_Forearm", (-0.16, 0.06, -1.0)),
              ("L_Forearm", "L_Hand", (0.12, -0.18, -1.0)), ("R_Forearm", "R_Hand", (-0.12, -0.18, -1.0))],
    "ride": [("Spine01", "Head", (0.0, -0.45, 1.0)),
             ("L_Thigh", "L_Calf", (0.22, -0.28, -0.95)), ("R_Thigh", "R_Calf", (-0.1, -0.8, -0.6)),
             ("L_Calf", "L_Foot", (0.1, 0.0, -1.0)), ("R_Calf", "R_Foot", (-0.03, 0.1, -1.0)),
             ("L_Upperarm", "L_Forearm", (0.12, -0.45, -0.85)), ("R_Upperarm", "R_Forearm", (-0.12, -0.45, -0.85)),
             ("L_Forearm", "L_Hand", (0.04, -0.8, -0.6)), ("R_Forearm", "R_Hand", (-0.04, -0.8, -0.6))],
}


def _pose_rl(skel, rest, names, spec):
    """Rotate bones so each (joint -> child) points along its target direction; children follow."""
    parents = list(UsdSkel.Topology(skel.GetJointsAttr().Get()).GetParentIndices())
    locals_ = list(rest)

    def worlds():
        w = [None] * len(locals_)
        for i in range(len(locals_)):
            w[i] = locals_[i] if parents[i] < 0 else locals_[i] * w[parents[i]]
        return w

    for joint, child, target in spec:
        if joint not in names or child not in names:
            continue
        i, c = names.index(joint), names.index(child)
        w = worlds()
        p0 = w[i].ExtractTranslation()
        d = (w[c].ExtractTranslation() - p0).GetNormalized()
        t = Gf.Vec3d(*target).GetNormalized()
        rq = Gf.Matrix4d().SetRotate(Gf.Rotation(d, t))
        new_w = w[i] * Gf.Matrix4d().SetTranslate(-p0) * rq * Gf.Matrix4d().SetTranslate(p0)
        locals_[i] = new_w if parents[i] < 0 else new_w * w[parents[i]].GetInverse()
    return locals_


class PosePerson:
    """Applies the first frame of an Isaac idle animation (joint rotations only) to a character skeleton,
    keeping the character's own rest translations so unit differences do not matter."""

    def __init__(self, stage, anim_root):
        self.anim = next((p for p in Usd.PrimRange(stage.GetPrimAtPath(anim_root)) if p.IsA(UsdSkel.Animation)), None)

    def apply(self, stage, char_prim, path, mode="stand"):
        skel_prim = next((p for p in Usd.PrimRange(char_prim) if p.IsA(UsdSkel.Skeleton)), None)
        if skel_prim is None:
            return False
        skel = UsdSkel.Skeleton(skel_prim)
        joints = list(skel.GetJointsAttr().Get())
        rest = [Gf.Matrix4d(m) for m in skel.GetRestTransformsAttr().Get()]
        names = [str(j).split("/")[-1] for j in joints]
        locals_ = list(rest)
        amap = {}
        if self.anim is not None:
            anim = UsdSkel.Animation(self.anim)
            ajoints = [str(j).split("/")[-1] for j in anim.GetJointsAttr().Get()]
            times = anim.GetRotationsAttr().GetTimeSamples()
            arot = anim.GetRotationsAttr().Get(times[0] if times else Usd.TimeCode.Default())
            amap = dict(zip(ajoints, arot))
        if sum(n in amap for n in names) > len(names) // 2:
            for i, n in enumerate(names):  # same rig as the animation: copy its joint rotations
                if n in amap:
                    m = Gf.Matrix4d().SetRotate(Gf.Quatd(amap[n]))
                    m.SetTranslateOnly(rest[i].ExtractTranslation())
                    locals_[i] = m
        else:
            # Reallusion rig in T-pose (skeleton space: Z up, character faces -Y, left side +X)
            locals_ = _pose_rl(skel, rest, names, POSES[mode])
        rots = [Gf.Quatf(m.ExtractRotationQuat()) for m in locals_]
        trans = [Gf.Vec3f(m.ExtractTranslation()) for m in locals_]
        pose = UsdSkel.Animation.Define(stage, path)
        pose.CreateJointsAttr(Vt.TokenArray(joints))
        pose.CreateRotationsAttr(Vt.QuatfArray(rots))
        pose.CreateTranslationsAttr(Vt.Vec3fArray(trans))
        pose.CreateScalesAttr(Vt.Vec3hArray([Gf.Vec3h(1, 1, 1)] * len(joints)))
        UsdSkel.BindingAPI.Apply(skel_prim).CreateAnimationSourceRel().SetTargets([pose.GetPath()])
        return True


def wheel_spinners(stage, root_path, radius):
    """(rotate op, radius) for every wheel under a Blender vehicle, so a driven truck does not slide on locked wheels."""
    out = []
    for p in Usd.PrimRange(stage.GetPrimAtPath(root_path)):
        if (re.fullmatch(r"(wf|wr|wr2)_-?1", p.GetName()) or re.fullmatch(r"wheel_?\d+", p.GetName(), re.I)) and p.IsA(UsdGeom.Xformable):
            out.append((UsdGeom.Xformable(p).AddRotateYOp(UsdGeom.XformOp.PrecisionFloat, "spin"), radius))
    return out


def strip_physics(stage, *roots):
    """The dsready vehicles come rigged as drivable PhysX vehicles; here they are posed props moved by the recording."""
    n = 0
    for root in roots:
        pr = stage.GetPrimAtPath(root)
        if not pr:
            continue
        for p in list(Usd.PrimRange(pr)):
            if p.GetTypeName().startswith(("Physx", "Physics")):
                p.SetActive(False)
                n += 1
                continue
            for sch in list(p.GetAppliedSchemas()):
                if sch.startswith(("Physx", "Physics")):
                    p.RemoveAppliedSchema(sch)
                    n += 1
    return n


def lights_off(stage, *roots):
    """Vehicle assets ship with working head/tail lamps (UsdLux); parked vehicles have them off."""
    n = 0
    for root in roots:
        pr = stage.GetPrimAtPath(root)
        if not pr:
            continue
        for p in list(Usd.PrimRange(pr, Usd.TraverseInstanceProxies())):
            if p.HasAPI(UsdLux.LightAPI) or p.GetTypeName().endswith("Light"):
                q = p
                while q.IsInstanceProxy():  # lamps inside an instance: open the instance first
                    q = q.GetParent()
                if q.IsInstance():
                    q.SetInstanceable(False)
                stage.GetPrimAtPath(p.GetPath()).SetActive(False)
                n += 1
    return n


# PDF section 2.2 presets (camera only: sky, brightness, fog; no rain drawn). sun, sun colour, sky, sky colour, fog (colour, near m, far m)
WEATHER = {
    "맑음": (1335.0, (1.0, 1.0, 1.0), 80.0, None, None),
    "흐림": (160.0, (1.0, 1.0, 1.0), 330.0, (0.78, 0.84, 0.95), None),
    "해무": (110.0, (0.95, 0.97, 1.0), 170.0, (0.72, 0.78, 0.85), ((0.68, 0.72, 0.76), 15.0, 150.0)),
    "황사": (420.0, (1.0, 0.85, 0.62), 130.0, (0.95, 0.78, 0.5), ((0.78, 0.66, 0.44), 20.0, 220.0)),
    "폭우": (55.0, (0.9, 0.95, 1.0), 110.0, (0.6, 0.68, 0.8), ((0.42, 0.46, 0.5), 25.0, 240.0)),
    "폭풍": (25.0, (0.9, 0.95, 1.0), 60.0, (0.5, 0.58, 0.72), ((0.28, 0.3, 0.34), 15.0, 150.0)),
    "야간 비": (0.0, (1.0, 1.0, 1.0), 4.0, (0.5, 0.6, 0.9), ((0.03, 0.035, 0.05), 25.0, 240.0)),
    "새벽 안개": (70.0, (1.0, 0.85, 0.75), 95.0, (0.7, 0.72, 0.88), ((0.56, 0.56, 0.62), 12.0, 130.0)),
    "저녁 비": (120.0, (1.0, 0.62, 0.38), 75.0, (0.55, 0.52, 0.72), ((0.36, 0.3, 0.32), 25.0, 240.0)),
    "야간 + 조명": (0.0, (1.0, 1.0, 1.0), 8.0, (0.5, 0.6, 0.9), None),
    "야간 비 + 조명": (0.0, (1.0, 1.0, 1.0), 6.0, (0.5, 0.6, 0.9), ((0.05, 0.05, 0.06), 25.0, 240.0)),
}


NOON_EL, NOON_AZ = 54.0, -97.0  # sun fitted to the recordings; they are treated as 12:00


def sun_at(hour):
    """(elevation deg, azimuth deg, daylight 0-1) for a clock hour; the sun is up from 6 to 18."""
    up = math.sin(math.pi * (hour - 6.0) / 12.0)
    el = NOON_EL * up
    return el, NOON_AZ + (hour - 12.0) * 15.0, max(0.0, up)


def apply_weather(stage, name, sun=None, ox=398.884, oy=0.052, hour=12.0):
    import carb
    w = WEATHER[name]
    st = carb.settings.get_settings()
    el, az, day = sun_at(hour)
    s_ = UsdLux.DistantLight(stage.GetPrimAtPath("/World/Env/Sun"))
    # keep the presets' look at noon; a low sun gets weaker, the night presets stay dark
    light = float(w[0] if sun is None else sun)
    s_.GetIntensityAttr().Set(light * (math.sin(math.radians(max(el, 0.0))) / math.sin(math.radians(NOON_EL))) if el > 0 else 0.0)
    s_.GetColorAttr().Set(Gf.Vec3f(*w[1]))
    if el > 0:
        e_, a_ = math.radians(el), math.radians(az)
        v = Gf.Vec3d(math.cos(e_) * math.cos(a_), math.cos(e_) * math.sin(a_), math.sin(e_)).GetNormalized()
        ops = UsdGeom.Xformable(s_).GetOrderedXformOps()
        if ops:
            ops[0].Set(Gf.Rotation(Gf.Vec3d(0, 0, 1), v).GetQuat())
    d = UsdLux.DomeLight(stage.GetPrimAtPath("/World/Env/Sky"))
    d.GetIntensityAttr().Set(float(w[2]) * (0.06 + 0.94 * day) if w[0] > 0 else float(w[2]))  # night presets keep their own dark sky
    d.GetColorAttr().Set(Gf.Vec3f(*(w[3] or SKY_TINT)))
    if w[4]:
        col, near, far = w[4]
        st.set("/rtx/fog/enabled", True)
        st.set("/rtx/fog/fogColor", list(col))
        st.set("/rtx/fog/fogColorIntensity", 1.0)
        st.set("/rtx/fog/fogStartDist", near * 100.0)  # RTX fog distances are in centimetres
        st.set("/rtx/fog/fogEndDist", far * 100.0)
    else:
        st.set("/rtx/fog/enabled", False)
    lit = name.endswith("조명")
    if not stage.GetPrimAtPath("/World/Env/YardLights"):
        UsdGeom.Xform.Define(stage, "/World/Env/YardLights")
        for k, (x, y) in enumerate(((5, 12), (22, 12), (40, 12), (58, 12), (5, -10), (25, -10), (45, -10), (-1, 3))):
            l_ = UsdLux.SphereLight.Define(stage, f"/World/Env/YardLights/L{k}")
            l_.CreateRadiusAttr(0.5)
            l_.CreateIntensityAttr(90000.0)
            l_.CreateColorAttr(Gf.Vec3f(1.0, 0.92, 0.78))
            UsdGeom.Xformable(l_).AddTranslateOp().Set(Gf.Vec3d(x + ox, y + oy, 11.0))
    UsdGeom.Imageable(stage.GetPrimAtPath("/World/Env/YardLights")).GetVisibilityAttr().Set("inherited" if lit else "invisible")


PAINT = {"bus": (196, 28, 34), "car_sedan": (226, 226, 224), "sedan_mid": (150, 152, 156), "suv_sportage": (196, 198, 202),
         "suv_sorento": (214, 214, 214), "truck_flatbed": (30, 80, 190)}  # body colour of the recorded vehicle where the asset differs


# 2nd-release site: albedo gain per class (sRGB ratio original / Isaac on the vehicle crops, b2/veh_compare.py);
# the recorded vehicles are lighter than the stand-in models under the same sun
VEH_GAIN_B2 = {"car_sedan": 1.06, "sedan_mid": 1.15, "suv_sportage": 1.10, "suv_sorento": 0.93, "van_starex": 1.15,
               "van_staria": 1.18, "ambulance_staria": 1.30, "minibus": 1.10, "bus": 1.12, "fire_pumper": 1.10, "truck_flatbed": 1.03,
               "forklift_electric": 1.0}


def brighten(stage, root, ratio, log=print):
    """Scale every albedo colour under root by an sRGB ratio (instanced NVIDIA parts are opened first)."""
    inst = set()
    for p in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
        if p.IsA(UsdShade.Shader):
            q = p
            while q.IsInstanceProxy():
                q = q.GetParent()
            if q.IsInstance():
                inst.add(q.GetPath())
    for path in sorted(inst, key=lambda x: len(str(x))):
        q = stage.GetPrimAtPath(path)
        if q and q.IsInstance():
            q.SetInstanceable(False)
    g = ratio ** 2.2  # sRGB ratio -> linear albedo gain
    n = 0
    for p in list(Usd.PrimRange(stage.GetPrimAtPath(root))):
        if not p.IsA(UsdShade.Shader):
            continue
        for i in UsdShade.Shader(p).GetInputs():
            if i.GetTypeName() == Sdf.ValueTypeNames.Color3f and i.GetBaseName() in ("diffuseColor", "diffuse_color_constant", "diffuse_tint", "base_color"):
                v = i.Get()
                if v is None:
                    continue
                i.Set(Gf.Vec3f(*[min(float(c) * g, 0.95) for c in v]))
                n += 1
    log("   albedo x%.2f (sRGB x%.2f) on %d inputs under %s" % (g, ratio, n, root))
    return n


def recolor(stage, root, rgb, log=print):
    """Repaint an NVIDIA vehicle: every colour input of its car-paint shaders gets the recorded body colour."""
    inst = set()
    for p in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
        if p.IsA(UsdShade.Shader) and "paint" in str(p.GetPath()).lower():
            q = p
            while q.IsInstanceProxy():
                q = q.GetParent()
            if q.IsInstance():
                inst.add(q.GetPath())
    for path in sorted(inst, key=lambda x: len(str(x))):  # stage edits only after the traversal
        q = stage.GetPrimAtPath(path)
        if q and q.IsInstance():
            q.SetInstanceable(False)
    n, names = 0, set()
    shaders = [p.GetPath() for p in Usd.PrimRange(stage.GetPrimAtPath(root))
               if p.IsA(UsdShade.Shader) and "paint" in str(p.GetPath()).lower()]
    for path in shaders:
        sh = UsdShade.Shader(stage.GetPrimAtPath(path))
        for i in sh.GetInputs():
            nm = i.GetBaseName()
            if i.GetTypeName() == Sdf.ValueTypeNames.Color3f and nm in ("diffuse_color_constant", "diffuse_tint", "base_color"):
                i.Set(lin(rgb))
                names.add(nm)
                n += 1
    log("   repainted", root, len(inst), "instances opened,", n, "inputs", sorted(names))
    return n


def place_objects(stage, scene, log=print):
    """Returns [(object, translate op, base translation)] for moving objects and a per-object report."""
    UsdGeom.Xform.Define(stage, "/World/Objects")
    index = json.load(open(apath("index.json"), encoding="utf-8"))
    poser = None
    anim_files = [f for f in os.listdir(apath("anim_idle", "SubUSDs")) if f.endswith(".usd")] if os.path.isdir(apath("anim_idle", "SubUSDs")) else []
    if anim_files:
        # reference the animation layer itself: the collector wrapper declares an Xform and would mask the SkelAnimation type
        a = stage.DefinePrim("/World/Anims/Idle")
        a.GetReferences().AddReference(apath("anim_idle", "SubUSDs", anim_files[0]))
        poser = PosePerson(stage, "/World/Anims/Idle")
    import walk
    walk.reset()
    movers, report = [], []
    for o in scene["objects"]:
        cls = o["object_class"]
        path = "/World/Objects/" + o["object_id"]
        holder = UsdGeom.Xform.Define(stage, path).GetPrim()
        kind = "proxy"
        orig = ORIGINAL.get(cls)
        if cls == "person" and index.get("person"):
            inner = stage.DefinePrim(path + "/asset", "Xform")
            inner.GetReferences().AddReference(apath(index["person"]), "/Item")
            # the character mesh is already Z-up; cancel the Y-up root rotation it ships with
            UsdGeom.Xformable(inner).GetOrderedXformOps()  # composed ops: translate, rotateXYZ(-90,0,0), scale
            inner.GetAttribute("xformOp:rotateXYZ").Set(Gf.Vec3d(0, 0, 0))
            op = _set_xform(holder, t=o["world_position"], q_wxyz=o["world_quaternion_wxyz"])
            posed = poser.apply(stage, inner, path + "/Pose") if poser else False
            kind = "nvidia character" + (" (idle pose)" if posed else "")
            if posed and o.get("motion") and os.path.exists(walk.ANIM) and walk.attach(stage, o["object_id"], inner, path + "/Pose"):
                kind += " + walk cycle"
        elif orig and index.get(orig):
            inner = stage.DefinePrim(path + "/asset", "Xform")
            inner.GetReferences().AddReference(apath(index[orig]), "/Item")
            _set_xform(inner, s=0.01)  # collected DigitalTwin / ArchVis assets are in centimetres
            op = _set_xform(holder, t=o["world_position"], q_wxyz=o["world_quaternion_wxyz"])
            kind = "nvidia original"
        elif cls == "bicycle" and BIKE_REAL_ASSET and index.get("bike_predator"):
            def build_bike(inner):
                rot = stage.DefinePrim(f"{inner.GetPath()}/rot", "Xform")
                xf = UsdGeom.Xformable(rot)
                xf.AddRotateZOp().Set(BIKE_YAW)
                xf.AddRotateXOp().Set(90.0)  # asset is Y-up
                xf.AddScaleOp().Set(Gf.Vec3f(BIKE_SCALE))
                a_ = stage.DefinePrim(f"{rot.GetPath()}/asset", "Xform")
                a_.GetReferences().AddReference(apath(index["bike_predator"]), "/Item")
            op, sc = _fit(stage, path, holder, o, None, None, 1.0, builder=build_bike)
            kind = f"nvidia Predator bicycle x{sc}"
            if index.get("rider") or index.get("person"):
                rider = stage.DefinePrim(path + "/rider", "Xform")
                _set_xform(rider, t=RIDER["t"], yaw_deg=RIDER["yaw"])
                body = stage.DefinePrim(path + "/rider/asset", "Xform")
                body.GetReferences().AddReference(apath(index.get("rider") or index["person"]), "/Item")
                body.GetAttribute("xformOp:rotateXYZ").Set(Gf.Vec3d(0, 0, 0))
                if poser:
                    poser.apply(stage, body, path + "/RiderPose", mode="ride")
                kind += " + rider"
        elif cls in FIT_NVIDIA and index.get(FIT_NVIDIA[cls][0]):
            key, unit = FIT_NVIDIA[cls]
            if cls in ASSET_YAW:
                def build_rot(inner, _f=apath(index[key]), _u=unit, _y=ASSET_YAW[cls]):
                    rot = stage.DefinePrim(f"{inner.GetPath()}/rot", "Xform")
                    xf = UsdGeom.Xformable(rot)
                    xf.AddRotateZOp().Set(_y)
                    xf.AddScaleOp().Set(Gf.Vec3f(_u))
                    stage.DefinePrim(f"{rot.GetPath()}/a", "Xform").GetReferences().AddReference(_f, "/Item")
                op, sc = _fit(stage, path, holder, o, None, None, 1.0, builder=build_rot)
            else:
                op, sc = _fit(stage, path, holder, o, apath(index[key]), "/Item", unit)
            kind = f"nvidia {key} x{sc}"
            if PAINT.get(cls):
                recolor(stage, path, PAINT[cls], log)
            if cls == "truck_loaded" and index.get("ply_b01"):
                for k, (px, pz, sz) in enumerate(((0.6, 1.05, 1.5), (-0.9, 1.05, 1.1))):
                    c = stage.DefinePrim(f"{path}/fit/asset/cargo{k}", "Xform")
                    _set_xform(c, t=(px, 0.0, pz), s=0.01 * sz)
                    stage.DefinePrim(f"{c.GetPath()}/a", "Xform").GetReferences().AddReference(apath(index["ply_b01"]), "/Item")
        elif cls in MODELS and os.path.exists(apath("models", cls + ".usd")):
            op, sc = _fit(stage, path, holder, o, apath("models", cls + ".usd"), "/" + cls, 1.0)
            kind = f"blender model x{sc}"
            if cls == "bicycle" and (index.get("rider") or index.get("person")):
                rider = stage.DefinePrim(path + "/rider", "Xform")
                _set_xform(rider, t=RIDER["t"], yaw_deg=RIDER["yaw"])
                body = stage.DefinePrim(path + "/rider/asset", "Xform")
                body.GetReferences().AddReference(apath(index.get("rider") or index["person"]), "/Item")
                body.GetAttribute("xformOp:rotateXYZ").Set(Gf.Vec3d(0, 0, 0))
                if poser:
                    poser.apply(stage, body, path + "/RiderPose", mode="ride")
                kind += " + rider"
        elif cls == "cargo_pile" and all(index.get(n) for n, _, _ in PILE):
            def build(inner):
                for k, (n, (px, py, pz), yaw) in enumerate(PILE):
                    c = stage.DefinePrim(f"{inner.GetPath()}/c{k}", "Xform")
                    _set_xform(c, t=(px, py, pz), yaw_deg=yaw)
                    a_ = stage.DefinePrim(f"{inner.GetPath()}/c{k}/asset", "Xform")
                    a_.GetReferences().AddReference(apath(index[n]), "/Item")
                    _set_xform(a_, s=0.01)
            op, sc = _fit(stage, path, holder, o, None, None, 1.0, builder=build)
            kind = f"crate pile x{sc}"
        else:
            inner = None
            op = None
            kind = "missing"
        for lab, typ in ((cls, "class"), (o["super_label"], "super_class")):
            try:
                from omni.isaac.core.utils.semantics import add_update_semantics
                add_update_semantics(holder, lab, type_label=typ)
            except Exception:
                pass
        if scene.get("site") == "b2" and VEH_GAIN_B2.get(cls, 1.0) != 1.0 and kind not in ("missing", "proxy"):
            brighten(stage, path, VEH_GAIN_B2[cls], log)
            kind += f" (albedo x{VEH_GAIN_B2[cls]})"
        if o.get("moving") and op is not None:
            movers.append((o, op, np.array(op.Get(), float)))
        report.append((o["object_id"], cls, kind))
    for r in report:
        log("  ", *r)
    return movers


TONEMAP_OP = 1
SKY_HDRI = None  # file in a/sky, or None = uniform tinted dome (matches the recordings' pale sky and navy shadows best)
GI_SCALE = 4.0  # calibrated on S1b crate faces + S2 person shadow (photoreal/look_trials.py)
SKY_TINT = (0.3, 0.56, 1.0)
HAZE_RGB = (226, 236, 255)
HANGAR_GLOW = 500.0
HANGAR_EMIT = (0.1, 0.3, 1.0)
HANGAR_TINT = (0.8, 1.6, 1.8)
HANGAR_METAL = 0.1  # facade colour matched in cap01a yaw000 (out/snap/hg_*)


def render_settings(mode="rtx", extra=None):
    """Renderer quality settings for photoreal capture; extra = {carb setting: value} applied last."""
    import carb
    st = carb.settings.get_settings()
    if mode == "pt":
        st.set("/rtx/rendermode", "PathTracing")
        st.set("/rtx/pathtracing/spp", 64)
        st.set("/rtx/pathtracing/totalSpp", 64)
        st.set("/rtx/pathtracing/optixDenoiser/enabled", True)
    else:
        st.set("/rtx/rendermode", "RaytracedLighting")
        st.set("/rtx/indirectDiffuse/enabled", True)
        st.set("/rtx/ambientOcclusion/enabled", True)
        st.set("/rtx/reflections/enabled", True)
        st.set("/rtx/translucency/enabled", True)
        st.set("/rtx/shadows/enabled", True)
        st.set("/rtx/directLighting/sampledLighting/enabled", True)
        st.set("/rtx/post/aa/op", 2)  # TAA-free FXAA keeps single-frame captures sharp
        # strong one-bounce GI: the recordings' camera-facing sides are lit mostly by the sunlit concrete
        st.set("/rtx/indirectDiffuse/scalingFactor", GI_SCALE)
    st.set("/rtx/post/tonemap/op", TONEMAP_OP)  # 1 = linear: keeps saturated paint like the recordings (ACES washes it out)
    st.set("/rtx/post/histogram/enabled", False)
    st.set("/rtx/post/aa/autoExposureMode", 0)
    st.set("/rtx/post/lensFlares/enabled", False)
    # distance haze towards the horizon, as in the recordings
    st.set("/rtx/fog/enabled", False)  # RTX fog adds a constant veil here; the horizon haze is a backdrop instead
    st.set("/rtx/fog/fogColor", [0.86, 0.9, 0.95])
    st.set("/rtx/fog/fogColorIntensity", 0.9)
    st.set("/rtx/fog/fogStartDist", 12000.0)  # RTX fog distances are in centimetres
    st.set("/rtx/fog/fogEndDist", 160000.0)
    st.set("/rtx/fog/fogDistanceDensity", 1.0)
    st.set("/rtx/fog/fogHeightDensity", 0.0)
    st.set("/rtx/post/motionblur/enabled", False)
    for k, v in (extra or {}).items():
        st.set(k, v)
