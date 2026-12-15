"""Isaac characters for the real recordings: one Reallusion-rig character per tracked person, garments re-tinted
to the person's clothing colours, scaled to the measured height, posed every step from the track
(walk cycle by distance walked, idle stand, squat), blended smoothly."""
import json
import math
import os

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdSkel, Vt

import scene_build as sb
import walk

HERE = os.path.dirname(os.path.abspath(__file__))
A = sb.A
CHARS = {  # base character -> (usd relative to a/, garment meshes: role) ; roles: upper, lower, shoes, coat, hide
    "M_Medical_01": ("people/M_Medical_01/M_Medical_01.usda",
                     {"labcoat": "coat", "scrubsshirt": "upper", "scrubspants": "lower", "sneakers": "shoes",
                      "stethoscope": "hide", "idbadge": "hide"}),
    "F_Medical_01": ("people/F_Medical_01/F_Medical_01.usda", {}),
    "F_Business_02": ("people/F_Business_02/F_Business_02.usda",
                      {"shirt": "upper", "vest": "coat", "bluejeans": "lower", "tennisshoes": "shoes"}),
    "male_adult_police_04": ("people/male_adult_police_04/male_adult_police_04.usda",
                             {"policeshirt": "upper", "policepants": "lower", "policeshoes": "shoes", "safetyvest": "hide",
                              "policehat": "hide", "policeradio": "hide", "sunglasses": "hide"}),
    "male_adult_construction_03": ("people/male_adult_construction_03/male_adult_construction_03.usda",
                                   {"shirt": "upper", "jeans": "lower", "workboots": "shoes", "safetyvest": "hide",
                                    "hardhat": "hide", "earprotection": "hide"}),
    "construction_01": ("person/person.usda", {}),
}
ROLE_KEYS = {"coat": ("coat", "jacket", "vest", "labcoat"), "upper": ("shirt", "top", "sweater", "hoodie"),
             "lower": ("pants", "jeans", "trousers", "skirt", "scrubspants"), "shoes": ("shoe", "sneaker", "boot")}
HIDE_KEYS = ("stethoscope", "idbadge", "badge", "radio", "sunglasses", "hat", "helmet", "safetyvest", "reflective", "glove",
             "earprotection")


def _lin(rgb):
    return tuple(float(((c / 255.0 + 0.055) / 1.055) ** 2.4 if c / 255.0 > 0.04045 else c / 255.0 / 12.92) for c in rgb)


def _role(mesh_name, table):
    n = mesh_name.lower()
    for k, r in table.items():
        if k in n:
            return r
    if any(h in n for h in HIDE_KEYS):
        return "hide"
    for r, keys in ROLE_KEYS.items():
        if any(k in n for k in keys):
            return r
    return None


# compact squat as in the S03 originals: back rounded but upright, knees high, forearms on the knees with the hands
# together in front (phone); the v4-v6 squat leaned 37 deg forward with the hands spread low, which made the camera box
# ~9 % taller (seen from the high camera) while the LiDAR top was 0.02-0.2 m low
SQUAT = [("Spine01", "NeckTwist01", (0.0, -0.42, 0.91)), ("NeckTwist01", "Head", (0.0, -0.38, 0.92)),
         ("L_Thigh", "L_Calf", (0.12, -0.86, 0.50)), ("R_Thigh", "R_Calf", (-0.12, -0.86, 0.50)),
         ("L_Calf", "L_Foot", (0.03, 0.62, -0.78)), ("R_Calf", "R_Foot", (-0.03, 0.62, -0.78)),
         ("L_Foot", "L_ToeBase", (0.05, -0.95, -0.3)), ("R_Foot", "R_ToeBase", (-0.05, -0.95, -0.3)),
         ("L_Upperarm", "L_Forearm", (0.04, -0.42, -0.91)), ("R_Upperarm", "R_Forearm", (-0.04, -0.42, -0.91)),
         ("L_Forearm", "L_Hand", (-0.38, -0.90, 0.20)), ("R_Forearm", "R_Hand", (0.38, -0.90, 0.20))]
# standing variants (winter: hands in the jacket pockets, or holding a phone at the chest) instead of one stiff pose
POCKETS = [("L_Upperarm", "L_Forearm", (0.20, 0.16, -1.0)), ("R_Upperarm", "R_Forearm", (-0.20, 0.16, -1.0)),
           ("L_Forearm", "L_Hand", (-0.30, -0.80, -0.52)), ("R_Forearm", "R_Hand", (0.30, -0.80, -0.52))]
PHONE = [("L_Upperarm", "L_Forearm", (0.14, 0.05, -1.0)), ("R_Upperarm", "R_Forearm", (-0.22, -0.10, -1.0)),
         ("L_Forearm", "L_Hand", (0.10, -0.15, -1.0)), ("R_Forearm", "R_Hand", (0.45, -0.85, 0.30))]
FEET = ("L_Foot", "R_Foot", "L_ToeBase", "R_ToeBase")


def _qarr(locals_):
    r = np.array([[m.ExtractRotationQuat().GetReal(), *m.ExtractRotationQuat().GetImaginary()] for m in locals_])
    t = np.array([list(m.ExtractTranslation()) for m in locals_])
    return r, t


def _grounded(skel, rest, names, spec):
    """Pose by bone directions, then move the hip so the lowest foot joint stays at its rest height."""
    parents = list(UsdSkel.Topology(skel.GetJointsAttr().Get()).GetParentIndices())
    feet = [names.index(f) for f in FEET if f in names]
    hip = names.index("Hip")
    ground = min(walk._worlds(rest, parents)[i].ExtractTranslation()[2] for i in feet)
    loc = sb._pose_rl(skel, rest, names, spec)
    low = min(walk._worlds(loc, parents)[i].ExtractTranslation()[2] for i in feet)
    loc[hip] = Gf.Matrix4d(loc[hip])
    loc[hip].SetTranslateOnly(loc[hip].ExtractTranslation() + Gf.Vec3d(0, 0, ground - low))
    return _qarr(loc)



# ------------------------------------------------------------------ garment shells (winter clothing over the base asset)
def _vertex_normals(P, cnt, idx):
    starts = np.r_[0, np.cumsum(cnt)[:-1]]
    tris = []
    for c in np.unique(cnt):
        st_ = starts[cnt == c]
        for k in range(1, c - 1):
            tris.append(np.stack([idx[st_], idx[st_ + k], idx[st_ + k + 1]], 1))
    T = np.concatenate(tris)
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    N = np.zeros_like(P)
    for j in range(3):
        np.add.at(N, T[:, j], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)


def _shell(stage, src, name, face_keep, thick, mat, axis_ref):
    """Offset copy of (part of) a skinned mesh: same skin weights, points pushed out along the normals by thick (m).
    face_keep(centroids) -> bool mask; axis_ref(points) -> reference points inside the body (orients the normals)."""
    m = UsdGeom.Mesh(src)
    P = np.array(m.GetPointsAttr().Get(), float)
    cnt = np.array(m.GetFaceVertexCountsAttr().Get(), int)
    idx = np.array(m.GetFaceVertexIndicesAttr().Get(), int)
    starts = np.r_[0, np.cumsum(cnt)[:-1]]
    cen = np.array([P[idx[a:a + c]].mean(0) for a, c in zip(starts, cnt)])
    keep = face_keep(cen)
    if keep.sum() < 4:
        return None
    N = _vertex_normals(P, cnt, idx)
    used = np.unique(np.concatenate([idx[a:a + c] for a, c, k in zip(starts, cnt, keep) if k]))
    if np.mean(np.sum(N[used] * (P[used] - axis_ref(P[used])), 1)) < 0:
        N = -N  # winding is clockwise in this asset
    t = thick(P) if callable(thick) else thick
    P2 = P + N * (np.asarray(t)[:, None] if np.ndim(t) else t)
    sub_c = cnt[keep]
    sub_i = np.concatenate([idx[a:a + c] for a, c, k in zip(starts, cnt, keep) if k])
    mesh = UsdGeom.Mesh.Define(stage, src.GetParent().GetPath().AppendChild(name))
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, v)) for v in P2]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([int(c) for c in sub_c]))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([int(i) for i in sub_i]))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    sb_ = UsdSkel.BindingAPI(src)
    b = UsdSkel.BindingAPI.Apply(mesh.GetPrim())
    tg = sb_.GetSkeletonRel().GetTargets() if sb_.GetSkeletonRel() else []
    if tg:
        b.CreateSkeletonRel().SetTargets(tg)
    ji, jw = sb_.GetJointIndicesPrimvar(), sb_.GetJointWeightsPrimvar()
    b.CreateJointIndicesPrimvar(False, ji.GetElementSize()).Set(ji.Get())
    b.CreateJointWeightsPrimvar(False, jw.GetElementSize()).Set(jw.Get())
    g = sb_.GetGeomBindTransformAttr().Get() if sb_.GetGeomBindTransformAttr() else None
    if g is not None:
        b.CreateGeomBindTransformAttr(g)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
    return mesh


_SPEC = [None]  # per-person specular level override (very dark garments: the dome reflection set a brightness floor)


def _cloth(stage, name, rgb, rough=0.85):
    mat = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
    sh = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Shader"))
    sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    sh.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    sh.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*_lin(rgb)))
    sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(float(rough))
    sh.CreateInput("specular_level", Sdf.ValueTypeNames.Float).Set(0.3 if _SPEC[0] is None else float(_SPEC[0]))
    mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
    return mat


class Person:
    def __init__(self, stage, pid, spec, log=print):
        self.pid = pid
        base = spec.get("base", "M_Medical_01")
        rel, table = CHARS[base]
        path = f"/World/People/{pid}"
        self.holder = UsdGeom.Xform.Define(stage, path)
        xf = UsdGeom.Xformable(self.holder)
        self.op_t = xf.AddTranslateOp()
        self.op_r = xf.AddRotateZOp()
        self.op_s = xf.AddScaleOp()
        inner = stage.DefinePrim(path + "/asset", "Xform")
        inner.GetReferences().AddReference(os.path.join(A, rel).replace("\\", "/"), "/Item")
        a = inner.GetAttribute("xformOp:rotateXYZ")
        if a:
            a.Set(Gf.Vec3d(0, 0, 0))  # mesh already Z-up; cancel the shipped Y-up root rotation
        # garments
        cols = spec.get("colors", {})
        _SPEC[0] = spec.get("specular")
        tinted, hidden = [], []
        by_role = {}
        for p in Usd.PrimRange(inner):
            if not p.IsA(UsdGeom.Mesh):
                continue
            role = _role(p.GetName(), table)
            by_role.setdefault(role or ("skin" if "skin" in p.GetName().lower() else None), []).append(p)
            if role == "hide" and spec.get("show_hat") and "hat" in p.GetName().lower():
                role = "hat"
                cols = dict(cols, hat=spec.get("hat_rgb", (24, 24, 26)))
            if role == "hide":
                UsdGeom.Imageable(p).MakeInvisible()
                hidden.append(p.GetName())
                continue
            rgb = cols.get(role) or (cols.get("upper") if role == "coat" else None)
            if role and rgb is not None:
                mat = UsdShade.Material.Define(stage, f"/World/Looks/{pid}_{p.GetName()}")
                src = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0]
                sh_src = next((q for q in Usd.PrimRange(src.GetPrim()) if q.IsA(UsdShade.Shader)), None) if src else None
                sh = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Shader"))
                sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
                sh.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
                sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
                if sh_src is not None:
                    for i in UsdShade.Shader(sh_src).GetInputs():
                        v = i.Get()
                        if v is not None and i.GetBaseName() not in ("diffuse_tint", "diffuse_color_constant", "diffuse_texture"):
                            if isinstance(v, Sdf.AssetPath):  # relative to the asset's layer: resolve before moving it
                                if not v.resolvedPath:
                                    continue
                                v = Sdf.AssetPath(v.resolvedPath.replace("\\", "/"))
                            inp = sh.CreateInput(i.GetBaseName(), i.GetTypeName())
                            inp.Set(v)
                            cs_ = i.GetAttr().GetColorSpace()
                            if cs_:
                                inp.GetAttr().SetColorSpace(cs_)
                # the atlas is near white on garments: the tint is the garment albedo
                # the garment albedo is set directly (the atlases of some characters are dark under the garments)
                sh.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*_lin(rgb)))
                sh.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1, 1, 1))
                sh.CreateInput("specular_level", Sdf.ValueTypeNames.Float).Set(float(spec.get("specular", 0.25)))
                mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
                UsdShade.MaterialBindingAPI.Apply(p).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
                tinted.append(f"{p.GetName()}={role}")
        # skeleton and poses
        skel_prim = next(p for p in Usd.PrimRange(inner) if p.IsA(UsdSkel.Skeleton))
        skel = UsdSkel.Skeleton(skel_prim)
        joints = list(skel.GetJointsAttr().Get())
        names = [str(j).split("/")[-1] for j in joints]
        rest = [Gf.Matrix4d(m) for m in skel.GetRestTransformsAttr().Get()]
        self.stand = _grounded(skel, rest, names, {"pockets": POCKETS, "phone": PHONE}.get(spec.get("stand_pose"), sb.POSES["stand"]))
        # per-person squat override {parent bone: direction} (S03 P02 squats deeper, knees apart, head down)
        sq_o = {k: tuple(v) for k, v in spec.get("squat_dirs", {}).items()}
        self.squat = _grounded(skel, rest, names, [(a, b, sq_o.get(a, d)) for a, b, d in SQUAT] +
                               [(a, b, d) for a, (b, d) in spec.get("squat_extra", {}).items()])
        self.walk = walk.cycle_for(skel)
        self.anim = UsdSkel.Animation.Define(stage, path + "/Pose")
        self.anim.CreateJointsAttr(Vt.TokenArray(joints))
        self.anim.CreateScalesAttr(Vt.Vec3hArray([Gf.Vec3h(1, 1, 1)] * len(joints)))
        # values must exist before the binding: skel imaging falls back to the rest (T) pose otherwise
        self.anim.CreateRotationsAttr(Vt.QuatfArray([Gf.Quatf(*map(float, q)) for q in self.stand[0]]))
        self.anim.CreateTranslationsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, v)) for v in self.stand[1]]))
        UsdSkel.BindingAPI.Apply(skel_prim).CreateAnimationSourceRel().SetTargets([self.anim.GetPath()])
        # height: top of the head in rest pose ~ head joint + 0.115 * stature
        parents = list(UsdSkel.Topology(skel.GetJointsAttr().Get()).GetParentIndices())
        head_w = walk._worlds(rest, parents)[names.index("Head")].ExtractTranslation()
        head_z = head_w[2]
        W = walk._worlds(rest, parents)
        J = {n_: np.array(W[names.index(n_)].ExtractTranslation()) for n_ in ("Hip", "Spine02", "NeckTwist01", "Head", "L_Upperarm", "L_Hand", "L_Calf") if n_ in names}
        style = spec.get("hair_style", "short")
        if spec.get("hood"):
            style = "hood"
        if spec.get("hair", base in ("M_Medical_01", "male_adult_police_04", "male_adult_construction_03")) or style != "short":
            rgb_h = cols.get("upper") if style == "hood" else spec.get("hair_rgb", (22, 20, 20))
            self._hair(stage, inner, skel_prim, names.index("Head"), head_w, rgb_h, pid, style=style,
                       spine=names.index("Spine02") if "Spine02" in names else None, J=J)
        self._garments(stage, pid, spec, cols, by_role, J)
        # white trim (S08 P09: sherpa collar round the neck under the hood, white cuffs): skinned torus rings
        if spec.get("collar_rgb") or spec.get("cuff_rgb"):
            Wn = {n_: np.array(W[names.index(n_)].ExtractTranslation()) for n_ in names}
            if spec.get("collar_rgb") and "NeckTwist01" in Wn:
                # a wide shawl collar at the base of the neck, outside the puffer shell and the hood's lower rim
                c_ = Wn["NeckTwist01"] + np.array([0.0, 0.015, -0.02])
                self._ring(stage, inner, skel_prim, names.index("NeckTwist01"),
                           c_, tuple(spec.get("collar_r", (0.12, 0.11))), 2, float(spec.get("collar_tube", 0.04)),
                           spec["collar_rgb"], f"{pid}_collar")
            if spec.get("cuff_rgb"):
                for sd in ("L", "R"):
                    if f"{sd}_Hand" in Wn and f"{sd}_Forearm" in Wn:
                        h_, f_ = Wn[f"{sd}_Hand"], Wn[f"{sd}_Forearm"]
                        c_ = h_ + (f_ - h_) / np.linalg.norm(f_ - h_) * 0.05
                        self._ring(stage, inner, skel_prim, names.index(f"{sd}_Forearm"), c_, (0.055, 0.055), 0,
                                   0.022, spec["cuff_rgb"], f"{pid}_cuff{sd}")
            self.garments = getattr(self, "garments", []) + ["trim"]
        self.rest_h = head_z / 0.885
        self.scale = float(spec.get("height_m", self.rest_h)) / self.rest_h
        g = float(spec.get("girth", 1.0))  # padded winter clothes: wider body
        # anisotropic: winter people are wide across the shoulders but not deep. With one factor (v5/v6 girth 1.07 in
        # both axes) the S05 line-up facing the sensor was too narrow (Isaac split it where the real people merged)
        # while side-on people in S06 were too deep (Isaac merged them where the real ones were apart)
        gx, gy = g * float(spec.get("girth_side", 1.06)), g * float(spec.get("girth_depth", 0.93))
        self.op_s.Set(Gf.Vec3f(self.scale * gx, self.scale * gy, self.scale))
        self.hidden_root = path
        self._last = None
        log(f"  {pid}: {base}, height {spec.get('height_m', 0):.2f} m (x{self.scale:.3f}), tinted {tinted}, hidden {hidden}, garments {self.garments}")

    def _garments(self, stage, pid, spec, cols, by_role, J):
        """winter clothing: puffer / coat thickness over the upper garment, long sleeves over the bare arms, a coat
        hem down to the knee, wide trousers / long skirt over the legs (all skinned like the mesh they copy)"""
        made = []
        sh_x, hand_x = abs(J["L_Upperarm"][0]), abs(J["L_Hand"][0])
        z_sh, y_c = J["L_Upperarm"][2], J["Spine02"][1]

        def axis_ref(P):  # body axis: the arm bone line out to the side, the vertical spine line in the trunk
            R = np.stack([np.zeros(len(P)), np.full(len(P), y_c), P[:, 2]], 1)
            arm = np.abs(P[:, 0]) > sh_x
            R[arm, 0] = P[arm, 0]
            R[arm, 2] = z_sh
            return R
        up_rgb = cols.get("coat") or cols.get("upper")
        thick = float(spec.get("puffer", 0.0))
        if spec.get("sleeves") and by_role.get("skin"):
            # bare forearms of the short-sleeve assets: a sleeve from the shoulder to the wrist
            end = hand_x - 0.035
            for k, src in enumerate(by_role["skin"]):
                if _shell(stage, src, f"Sleeve{k}", lambda C: (np.abs(C[:, 0]) > sh_x * 0.9) & (np.abs(C[:, 0]) < end),
                          0.012 + 0.6 * thick, _cloth(stage, f"{pid}_sleeve", spec.get("sleeve_rgb", up_rgb)), axis_ref):
                    made.append("sleeves")
        if thick > 0:
            for role in ("upper", "coat"):
                for k, src in enumerate(by_role.get(role, [])):
                    # thinner at the cuffs and the collar line so hands and neck stay clear
                    def tk(P, t=thick):
                        r = np.full(len(P), t)
                        r[np.abs(P[:, 0]) > hand_x - 0.08] *= 0.5
                        return r
                    if _shell(stage, src, f"Puffer_{role}{k}", lambda C: np.ones(len(C), bool), tk,
                              _cloth(stage, f"{pid}_puffer", up_rgb), axis_ref):
                        made.append(f"puffer {thick:.3f}")
        coat_to = spec.get("coat_to")  # 'knee' / 'thigh': the coat continues over the trousers down to there
        if coat_to and by_role.get("lower"):
            z_cut = J["L_Calf"][2] + (0.04 if coat_to == "knee" else 0.22)
            for k, src in enumerate(by_role["lower"]):
                if _shell(stage, src, f"CoatHem{k}", lambda C: C[:, 2] > z_cut, max(thick, 0.02) + 0.01,
                          _cloth(stage, f"{pid}_coathem", up_rgb), axis_ref):
                    made.append("coat to " + coat_to)
        wide = float(spec.get("wide_lower", 0.0))  # wide trousers / long skirt
        if wide > 0 and by_role.get("lower"):
            for k, src in enumerate(by_role["lower"]):
                if _shell(stage, src, f"Wide{k}", lambda C: C[:, 2] > 0.08, wide,
                          _cloth(stage, f"{pid}_wide", cols.get("lower", (120, 120, 120))), axis_ref):
                    made.append(f"wide lower {wide:.3f}")
        self.garments = made

    def _hair(self, stage, inner, skel_prim, head_idx, hw, rgb, pid, style="short", spine=None, J=None):
        """Hair cap skinned rigidly to the Head joint, fitted to the skin mesh's skull. style 'short' (dark short hair),
        'long' (cap + a curtain down the back to the shoulders, Head -> Spine02 weights), 'hood' (a raised hood in the
        jacket colour, open at the face)."""
        root = next((p for p in Usd.PrimRange(inner) if p.IsA(UsdSkel.Root)), None)
        skin = next((p for p in Usd.PrimRange(inner) if p.IsA(UsdGeom.Mesh) and "skin" in p.GetName().lower()), None)
        if root is None or skin is None:
            return
        P = np.array(UsdGeom.Mesh(skin).GetPointsAttr().Get(), float)
        zt = P[np.abs(P[:, 0]) < 0.2, 2].max()
        ring = P[(abs(P[:, 2] - (zt - 0.09)) < 0.012) & (abs(P[:, 0]) < 0.2)]
        cx, cy = (ring[:, 0].min() + ring[:, 0].max()) / 2, (ring[:, 1].min() + ring[:, 1].max()) / 2
        rx, ry = (ring[:, 0].max() - ring[:, 0].min()) / 2 * 1.10, (ring[:, 1].max() - ring[:, 1].min()) / 2 * 1.08
        cz, rz = zt - 0.10, 0.10 * 1.20
        if style == "hood":
            rx, ry, rz = rx * 1.30, ry * 1.25, rz * 1.22
            cz += 0.01

        def th_max(y):  # y = +1 back of the head, -1 face
            if style == "hood":  # forehead at the front, down past the jaw at the sides and back
                return math.radians(58 + 82 * min(1.0, max(0.0, (y + 1.0) / 1.15)) ** 0.8)
            return math.radians(64 + 52 * (0.5 + 0.5 * y))  # hairline high at the front, low at the back
        # rings j = 1..nv plus one pole vertex: the crown is a triangle fan (degenerate quads at a collapsed pole
        # were dropped by the renderer and left a skin-coloured hole on top of the head)
        V, F, Wt = [(cx, cy, cz + rz)], [], [1.0]
        nu, nv = 32, 12
        for j in range(1, nv + 1):
            for i in range(nu):
                ph = 2 * math.pi * i / nu
                y = math.sin(ph)  # +y = back of the head (characters face -y)
                th = (j / nv) * th_max(y)
                V.append((cx + rx * math.sin(th) * math.cos(ph), cy + ry * math.sin(th) * y, cz + rz * math.cos(th)))
                Wt.append(1.0)
        ring = lambda j, i: 1 + (j - 1) * nu + i % nu
        for i in range(nu):
            F.append((0, ring(1, i), ring(1, i + 1)))
        for j in range(1, nv):
            for i in range(nu):
                F.append((ring(j, i), ring(j, i + 1), ring(j + 1, i + 1), ring(j + 1, i)))
        if style == "long" and J is not None and spine is not None:
            # curtain over the back of the head and down to the shoulder blades
            z0, z1 = cz + 0.05, J["NeckTwist01"][2] - 0.13  # starts inside the cap: no gap below the crown
            nc, nr = 15, 9
            base = len(V)
            for r in range(nr):
                f = r / (nr - 1)
                z = z0 + (z1 - z0) * f
                grow = 1.06 + 0.16 * f  # hugs the head, then falls a little outward over the upper back
                for c in range(nc):
                    ph = math.radians(15 + 150 * c / (nc - 1))  # back half (sin > 0)
                    V.append((cx + rx * grow * math.cos(ph), cy + ry * grow * math.sin(ph) + 0.03 * f, z))
                    Wt.append(max(0.0, 1.0 - 1.6 * f))
            for r in range(nr - 1):
                for c in range(nc - 1):
                    a = base + r * nc + c
                    F.append((a, a + 1, a + nc + 1, a + nc))
        mesh = UsdGeom.Mesh.Define(stage, root.GetPath().AppendChild("HairCap"))
        mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, v)) for v in V]))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray([len(f) for f in F]))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([k for f in F for k in f]))
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr(True)
        b = UsdSkel.BindingAPI.Apply(mesh.GetPrim())
        b.CreateSkeletonRel().SetTargets([skel_prim.GetPath()])
        if spine is not None and style == "long":
            b.CreateJointIndicesPrimvar(False, 2).Set(Vt.IntArray([k for _ in V for k in (head_idx, spine)]))
            b.CreateJointWeightsPrimvar(False, 2).Set(Vt.FloatArray([x for w in Wt for x in (w, 1.0 - w)]))
        else:
            b.CreateJointIndicesPrimvar(True, 1).Set(Vt.IntArray([head_idx]))
            b.CreateJointWeightsPrimvar(True, 1).Set(Vt.FloatArray([1.0]))
        b.CreateGeomBindTransformAttr(Gf.Matrix4d(1))
        mat = sb.omnipbr(stage, f"{pid}_Hair_{style}", tuple(int(c) for c in rgb), rough={"hood": 0.85, "long": 0.75}.get(style, 0.55))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

    def _ring(self, stage, inner, skel_prim, jidx, c, radii, axis, tube, rgb, name):
        """torus round centre c (rest pose), ring axis = coordinate axis `axis` (2 = vertical, 0 = along the T-pose arm),
        radii of the ring in the two other axes, tube radius `tube`; rigidly skinned to joint jidx"""
        root = next((p for p in Usd.PrimRange(inner) if p.IsA(UsdSkel.Root)), None)
        if root is None:
            return
        a1, a2 = [k for k in range(3) if k != axis]
        nu, nv = 28, 8
        V, F = [], []
        for i in range(nu):
            ph = 2 * math.pi * i / nu
            d = np.zeros(3); d[a1], d[a2] = math.cos(ph), math.sin(ph)
            ctr = np.array(c, float) + np.array([radii[0] * d[a1] if k == a1 else (radii[1] * d[a2] if k == a2 else 0.0) for k in range(3)])
            for j in range(nv):
                th = 2 * math.pi * j / nv
                ax = np.zeros(3); ax[axis] = 1.0
                V.append(ctr + tube * (math.cos(th) * d + math.sin(th) * ax))
        for i in range(nu):
            for j in range(nv):
                F.append((i * nv + j, i * nv + (j + 1) % nv, ((i + 1) % nu) * nv + (j + 1) % nv, ((i + 1) % nu) * nv + j))
        mesh = UsdGeom.Mesh.Define(stage, root.GetPath().AppendChild(name.split("_", 1)[-1].capitalize()))
        mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, v)) for v in V]))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray([4] * len(F)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([k for f in F for k in f]))
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr(True)
        b = UsdSkel.BindingAPI.Apply(mesh.GetPrim())
        b.CreateSkeletonRel().SetTargets([skel_prim.GetPath()])
        b.CreateJointIndicesPrimvar(True, 1).Set(Vt.IntArray([jidx]))
        b.CreateJointWeightsPrimvar(True, 1).Set(Vt.FloatArray([1.0]))
        b.CreateGeomBindTransformAttr(Gf.Matrix4d(1))
        mat = sb.omnipbr(stage, f"{name}_mat", tuple(int(v) for v in rgb), rough=0.95)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

    def set_visible(self, on):
        im = UsdGeom.Imageable(self.holder)
        im.MakeVisible() if on else im.MakeInvisible()

    def pose(self, x, y, heading_deg, dist_m, speed, squat_w):
        self.op_t.Set(Gf.Vec3d(float(x), float(y), 0.0))
        self.op_r.Set(float(heading_deg) + 90.0)  # characters face -Y in their own frame
        R, T = self.walk
        F = len(R)
        u = (dist_m / (walk.STRIDE_M * self.scale)) % 1.0 * F
        k0, fr = int(u) % F, u - int(u)
        r = walk._slerp(R[k0], R[(k0 + 1) % F], fr)
        t = T[k0] * (1 - fr) + T[(k0 + 1) % F] * fr
        a = float(np.clip(speed / 0.6, 0.0, 1.0))
        r = walk._slerp(self.stand[0], r, a) if a < 1 else r
        t = self.stand[1] * (1 - a) + t * a
        if squat_w > 0:
            r = walk._slerp(r, self.squat[0], float(squat_w))
            t = t * (1 - squat_w) + self.squat[1] * squat_w
        key = (round(u, 2), round(a, 2), round(squat_w, 2))
        if key == self._last:
            return
        self._last = key
        self.anim.GetRotationsAttr().Set(Vt.QuatfArray([Gf.Quatf(*map(float, q)) for q in r]))
        self.anim.GetTranslationsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*map(float, v)) for v in t]))


class Crowd:
    """All tracked people of a scenario; pose(t_ns) places every person from its 20 Hz track."""

    def __init__(self, stage, tracks, people, log=print):
        UsdGeom.Xform.Define(stage, "/World/People")
        self.p = {}
        self.tr = {}
        for tk in tracks["people"]:
            pid = tk["id"]
            S = np.array([[s[0], s[1], s[2], s[3], s[4]] for s in tk["samples"]], float)
            pose = np.array([s[5] for s in tk["samples"]])
            sq = (pose == "squat").astype(float)
            # 0.6 s smooth transition into / out of the squat
            k = np.ones(13) / 13
            sq = np.convolve(np.pad(sq, 6, mode="edge"), k, mode="valid")
            seg = np.hypot(np.diff(S[:, 1]), np.diff(S[:, 2]))
            dist = np.concatenate([[0], np.cumsum(seg)])
            hd = np.unwrap(np.radians(S[:, 3]))
            spec = dict(people.get(pid, {}))
            if pid.startswith("L") and not spec:  # LiDAR-only person (extra_tracks.py): dark winter clothes
                spec = dict(base="male_adult_construction_03", puffer=0.025, girth=1.0,
                            colors={"upper": (38, 40, 44), "coat": (38, 40, 44), "lower": (35, 38, 42), "shoes": (90, 90, 90)})
            spec.setdefault("height_m", tk.get("height_m", 1.7))
            if tk.get("height_m"):
                spec["height_m"] = tk["height_m"]
            self.p[pid] = Person(stage, pid, spec, log)
            segs = tk.get("segments") or [[S[0, 0], S[-1, 0]]]  # presence segments: never interpolate across a gap
            self.tr[pid] = dict(t=S[:, 0], x=S[:, 1], y=S[:, 2], hd=hd, v=S[:, 4], dist=dist, sq=sq, segs=segs)

    def pose(self, t_ns, camera=False):
        for pid, P in self.p.items():
            tr = self.tr[pid]
            t = tr["t"]
            # LiDAR-only people (extra_tracks.py, ids L..) are seen by the LiDAR only: never in a camera frame, where a
            # misplaced camera track of the same person could otherwise show up twice
            if not any(g0 - 25e6 <= t_ns <= g1 + 25e6 for g0, g1 in tr["segs"]):
                P.set_visible(False)
                P.op_t.Set(Gf.Vec3d(0, 0, -50.0))
                continue
            # LiDAR-only people (L..) are rendered for the camera too: hiding them in camera frames (moved away, or only
            # made invisible) leaked into the RTX lidar, which then saw them in ~30 % of the scans. They are almost all
            # outside the camera view (beside / behind the rig, field edges).
            P.set_visible(True)
            f = lambda a: float(np.interp(t_ns, t, a))
            P.pose(f(tr["x"]), f(tr["y"]), math.degrees(f(tr["hd"])), f(tr["dist"]), f(tr["v"]), f(tr["sq"]))
