"""2nd-release site (2026-11-22 recordings, crane face at world x 156) for run_isaac.py.

The site is rebuilt from the recordings themselves (b2/env.py, b2/plate.py):
  * ground: an image-space mesh on z = 0 covering every ground pixel of the recording camera, textured with
    the clean background plate (objects removed) and lit, so the GT objects cast their shadows on it;
  * structures: the accumulated static LiDAR as 0.25 m voxels; voxels inside the camera view carry the plate
    by projective texturing (unlit), so from the recording camera the site looks like the recordings and from a
    moved camera (S10 crane drive) the structures keep their true depth;
  * far shell: the plate on a shell 450 m out (beyond LiDAR range) for sky / far pixels;
  * crane: voxels that ride with the crane (sensor mast, gantry legs) under /World/Crane, moved by crane travel;
  * ground beyond the view: plain concrete / asphalt planes for LiDAR returns and the viewer's free camera.
"""
import math
import os

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt

import scene_build as pr

ENV = os.path.join(pr.A, "env_b2")
PLATE = os.path.join(ENV, "plate.png").replace("\\", "/")
PLATE = os.environ.get("B2_PLATE", PLATE)  # test override
VOX = 0.25
GROUND_GAIN = float(os.environ.get("B2_GROUND", 1.0))  # plate albedo gain on the lit ground (calibrated on the recordings)
SHELL_R = 450.0


def fast_mesh(stage, path, V, F, UV=None, material=None, cast_shadow=True, double=False, visible_camera=True, up_normals=False,
              secondary=True):
    V = np.asarray(V, np.float32)
    F = np.asarray(F, np.int32)
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(V))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(F), F.shape[1], np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(F.reshape(-1)))
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateDoubleSidedAttr(double)
    m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, V.min(0))), Gf.Vec3f(*map(float, V.max(0)))]))
    pv = UsdGeom.PrimvarsAPI(m)
    if up_normals:  # lit exactly like the ground: the photographed plate keeps its recorded shading
        m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.tile(np.array([[0, 0, 1]], np.float32), (len(V), 1))))
        m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    if UV is not None:
        st = pv.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set(Vt.Vec2fArray.FromNumpy(np.asarray(UV, np.float32)))
    if not cast_shadow:
        pv.CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
    if not secondary:  # no shadow / AO / GI rays hit it (a photographed backdrop must not shade itself)
        pv.CreatePrimvar("invisibleToSecondaryRays", Sdf.ValueTypeNames.Bool).Set(True)
    if not visible_camera:
        pv.CreatePrimvar("invisibleToCamera", Sdf.ValueTypeNames.Bool).Set(True)  # hidden from primary rays only
    if material is not None:
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(material)
    return m


GROUND_TINT = (1.047, 1.028, 0.997)  # orig / Isaac, linear, measured on S8 ground pixels (b2/calib.py)
STRUCT_TINT = (1.041, 0.986, 0.958)  # same on the structure pixels


def _plate_mat(stage, name, emissive, gain, tint=(1.0, 1.0, 1.0)):
    """OmniPBR with the plate either as albedo (lit) or as emission (unlit, black diffuse)."""
    path = f"/World/Looks/{name}"
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    sh.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.9)
    sh.CreateInput("specular_level", Sdf.ValueTypeNames.Float).Set(0.0 if emissive else 0.2)
    if emissive:
        sh.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
        sh.CreateInput("enable_emission", Sdf.ValueTypeNames.Bool).Set(True)
        sh.CreateInput("emissive_color_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(PLATE))
        sh.CreateInput("emissive_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1, 1, 1))
        sh.CreateInput("emissive_intensity", Sdf.ValueTypeNames.Float).Set(float(gain))
    else:
        sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(PLATE))
        sh.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*(gain * t for t in tint)))
    if os.environ.get("B2_UVSHIFT"):  # test: plate offset in texels (x, y)
        dx, dy = (float(v) for v in os.environ["B2_UVSHIFT"].split(","))
        sh.CreateInput("texture_translate", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(dx / 1920.0, dy / 1080.0))
    mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
    return mat, sh


def _vox_faces(C, size):
    """Exposed faces of a voxel set (centres C): vertices, quads."""
    o = np.array([[x, y, z] for z in (-.5, .5) for y in (-.5, .5) for x in (-.5, .5)]) * size
    F6 = np.array([(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)])
    nb = np.array([(0, 0, -1), (0, 0, 1), (0, -1, 0), (0, 1, 0), (-1, 0, 0), (1, 0, 0)])
    k = np.floor(C / size).astype(np.int64)
    occ = set(map(tuple, k.tolist()))
    keep = np.array([[tuple(r + n) not in occ for n in nb] for r in k.tolist()], bool).reshape(-1)
    V = (C[:, None, :] + o[None]).reshape(-1, 3)
    F = (np.arange(len(C))[:, None, None] * 8 + F6[None]).reshape(-1, 4)[keep]
    return V, F


class SiteB2(pr.Environment):
    """Same interface as scene_build.Environment for run_isaac.py and the control panel."""

    site = "b2"

    def build(self):
        st = self.stage
        log = self.log
        if os.environ.get("B2_EMISSIVE"):  # test: unlit plate (sharpness / filtering check)
            self.mat_ground, self.sh_ground = _plate_mat(st, "PlateGround", True, float(os.environ["B2_EMISSIVE"]))
        else:
            self.mat_ground, self.sh_ground = _plate_mat(st, "PlateGround", False, GROUND_GAIN, GROUND_TINT)
        self.mat_struct, self.sh_struct = _plate_mat(st, "PlateStruct", False, GROUND_GAIN, STRUCT_TINT)
        g = np.load(os.path.join(ENV, "ground_mesh.npz"))
        fast_mesh(st, "/World/Env/GroundPlate", g["V"], g["F"], g["UV"], self.mat_ground)
        # ground outside the recording view (LiDAR, free viewer camera): plain planes a hair below the plate
        conc = pr.omnipbr(st, "Concrete", tex=os.path.join(pr.TEX, "concrete_albedo.png").replace("\\", "/"),
                          rough_tex=os.path.join(pr.TEX, "concrete_rough.png").replace("\\", "/"), rough=0.8,
                          normal=os.path.join(pr.TEX, "concrete_normal.png").replace("\\", "/"))
        P = np.array(self.wp([(-160, -160, -0.01), (300, -160, -0.01), (300, 160, -0.01), (-160, 160, -0.01)]))
        fast_mesh(st, "/World/Env/GroundBeyond", P, [[0, 1, 2, 3]], P[:, :2] / 4.0, conc)
        # structures
        E = np.load(os.path.join(ENV, "env_vox.npy")).astype(float)
        K, Rc, Tc = self.camera
        uv, Z = self._proj(E)
        incam = (Z > 0.5) & (uv[:, 0] > -40) & (uv[:, 0] < 1960) & (uv[:, 1] > -40) & (uv[:, 1] < 1120)
        sm = np.load(os.path.join(ENV, "struct_mesh.npz"))
        fast_mesh(st, "/World/Env/StructPlate", sm["V"], sm["F"], sm["UV"], self.mat_struct, cast_shadow=False, up_normals=True,
                  secondary=False)
        steel = pr.omnipbr(st, "YardStructure", (150, 150, 145), rough=0.6, metal=0.2)
        V2, F2 = _vox_faces(E[~incam], VOX)  # LiDAR geometry outside the view; in view the plate meshes are the geometry
        fast_mesh(st, "/World/Env/StructLidar", V2, F2, None, steel, cast_shadow=False)
        log(f"site b2: ground plate {len(g['F'])} quads, structure plate {len(sm['F'])} quads, {len(E)} LiDAR voxels ({incam.sum()} in view)")
        # far shell for sky / beyond-LiDAR pixels
        us, vs = np.meshgrid(np.arange(-64, 1920 + 65, 32, dtype=float), np.arange(-64, 1080 + 65, 32, dtype=float))
        d = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones_like(us)], -1)
        dw = np.stack([d[..., 0], -d[..., 1], -d[..., 2]], -1) @ Rc.T
        dw /= np.linalg.norm(dw, axis=-1, keepdims=True)
        S = (Tc + dw * SHELL_R).reshape(-1, 3)
        n0, n1 = us.shape
        idx = np.arange(us.size).reshape(us.shape)
        Fs = np.stack([idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()], 1)
        fast_mesh(st, "/World/Env/FarShell", S, Fs, np.stack([us.ravel() / 1920.0, 1 - vs.ravel() / 1080.0], 1),
                  self.mat_struct, cast_shadow=False, double=True, up_normals=True, secondary=False)
        for h in filter(None, os.environ.get("B2_HIDE", "").split(",")):  # debugging aid
            UsdGeom.Imageable(st.GetPrimAtPath("/World/Env/" + h)).GetVisibilityAttr().Set("invisible")
        # crane parts riding with the crane
        cr = UsdGeom.Xform.Define(st, "/World/Crane")
        self.crane_op = UsdGeom.Xformable(cr).AddTranslateOp()
        self.crane_op.Set(Gf.Vec3d(0, 0, 0))
        Cc = np.load(os.path.join(ENV, "crane_vox.npy")).astype(float)
        V3, F3 = _vox_faces(Cc, 0.3)
        craned = pr.omnipbr(st, "CraneSteel", (170, 120, 60), rough=0.5, metal=0.6)
        fast_mesh(st, "/World/Crane/Structure", V3, F3, None, craned, cast_shadow=False)

    def _proj(self, P):
        K, Rc, Tc = self.camera
        pc = (np.asarray(P, float) - Tc) @ Rc
        Z = -pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = K[0, 0] * pc[:, 0] / Z + K[0, 2]
            v = K[1, 1] * -pc[:, 1] / Z + K[1, 2]
        return np.stack([u, v], 1), Z

    def set_crane(self, travel_m):
        self.crane_op.Set(Gf.Vec3d(float(travel_m), 0.0, 0.0))

    # the 1st-site pieces do not exist here
    def ground(self, *a, **k):
        pass

    def markings(self, *a, **k):
        pass

    def hangar(self):
        pass

    def background(self):
        pass

    def static_props(self, case_name=""):
        pass

    def lidar_backdrop(self, *a, **k):
        pass

    def sky_backdrop(self):
        pass

    def weather(self, name, hour):
        """The plates are lit by the scene's sun and sky, so weather presets darken them without extra work."""
        return
