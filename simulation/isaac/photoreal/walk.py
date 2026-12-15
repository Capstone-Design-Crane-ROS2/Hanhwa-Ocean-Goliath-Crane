"""Walk cycle for the person characters (Reallusion rig), retargeted from Isaac's stand_walk_loop_in_place.

The Isaac animation uses the Biped rig, the characters a Reallusion rig, so joint rotations cannot be copied.
Instead every frame of the animation is evaluated (forward kinematics), the direction of each limb bone is
taken from it and the character's matching bone is turned to point the same way (scene_build._pose_rl).
Hip height is then corrected so the lowest foot joint stays where it is in the rest pose (no floating, no
sinking). At run time pose(object_id, distance, speed) picks the cycle frame from the distance walked and
blends to the standing pose when the person stops.
"""
import os

import numpy as np
from pxr import Gf, Usd, UsdSkel, Vt

import scene_build as sb

ANIM = os.path.join(sb.A, "anim_walk", "stand_walk_loop_in_place.skelanim.usd")
STRIDE_M = 2.889  # forward travel of one cycle in stand_walk_loop (root motion of the non in-place clip)
# (character joint, its child) <- (animation joint, its child); parents first
PAIRS = [("Spine01", "NeckTwist01", "Spine1", "Neck1"),
         ("L_Thigh", "L_Calf", "L_UpLeg", "L_LoLeg"), ("R_Thigh", "R_Calf", "R_UpLeg", "R_LoLeg"),
         ("L_Calf", "L_Foot", "L_LoLeg", "L_Ankle"), ("R_Calf", "R_Foot", "R_LoLeg", "R_Ankle"),
         ("L_Foot", "L_ToeBase", "L_Ankle", "L_Ball"), ("R_Foot", "R_ToeBase", "R_Ankle", "R_Ball"),
         ("L_Upperarm", "L_Forearm", "L_UpArm", "L_LoArm"), ("R_Upperarm", "R_Forearm", "R_UpArm", "R_LoArm"),
         ("L_Forearm", "L_Hand", "L_LoArm", "L_Wrist"), ("R_Forearm", "R_Hand", "R_LoArm", "R_Wrist")]
FEET = ("L_Foot", "R_Foot", "L_ToeBase", "R_ToeBase")


def _to_rl(v):
    """Isaac biped space (Y up, faces +Z, left +X) -> Reallusion skeleton space (Z up, faces -Y, left +X)."""
    return (float(v[0]), float(-v[2]), float(v[1]))


def _anim_positions(path=ANIM):
    """{joint name: [F, 3] world positions} for every frame of the clip (last sample = first, dropped)."""
    st = Usd.Stage.Open(path)
    a = UsdSkel.Animation(next(p for p in st.Traverse() if p.IsA(UsdSkel.Animation)))
    joints = [str(j) for j in a.GetJointsAttr().Get()]
    topo = UsdSkel.Topology(a.GetJointsAttr().Get())
    parents = list(topo.GetParentIndices())
    times = a.GetRotationsAttr().GetTimeSamples()[:-1]
    out = {j.split("/")[-1]: [] for j in joints}
    for t in times:
        T, R = a.GetTranslationsAttr().Get(t), a.GetRotationsAttr().Get(t)
        w = [None] * len(joints)
        for i in range(len(joints)):
            m = Gf.Matrix4d().SetRotate(Gf.Quatd(R[i]))
            m.SetTranslateOnly(Gf.Vec3d(T[i]))
            w[i] = m if parents[i] < 0 else m * w[parents[i]]
        for i, j in enumerate(joints):
            out[j.split("/")[-1]].append(np.array(w[i].ExtractTranslation()))
    return {k: np.array(v) for k, v in out.items()}


def _worlds(locals_, parents):
    w = [None] * len(locals_)
    for i in range(len(locals_)):
        w[i] = locals_[i] if parents[i] < 0 else locals_[i] * w[parents[i]]
    return w


_cycles = {}


def cycle_for(skel):
    """[F, J] rotations (quatf) and translations for one skeleton; cached per joint list."""
    joints = list(skel.GetJointsAttr().Get())
    key = tuple(str(j) for j in joints)
    if key in _cycles:
        return _cycles[key]
    names = [str(j).split("/")[-1] for j in joints]
    rest = [Gf.Matrix4d(m) for m in skel.GetRestTransformsAttr().Get()]
    parents = list(UsdSkel.Topology(skel.GetJointsAttr().Get()).GetParentIndices())
    P = _anim_positions()
    feet = [names.index(f) for f in FEET if f in names]
    hip = names.index("Hip") if "Hip" in names else 1
    rest_w = _worlds(rest, parents)
    ground = min(rest_w[i].ExtractTranslation()[2] for i in feet)
    rots, trans = [], []
    for f in range(len(P["Pelvis"])):
        spec = [(j, c, _to_rl(P[ac][f] - P[aj][f])) for j, c, aj, ac in PAIRS]
        loc = sb._pose_rl(skel, rest, names, spec)
        low = min(_worlds(loc, parents)[i].ExtractTranslation()[2] for i in feet)
        loc[hip] = Gf.Matrix4d(loc[hip])
        loc[hip].SetTranslateOnly(loc[hip].ExtractTranslation() + Gf.Vec3d(0, 0, ground - low))
        rots.append(np.array([[m.ExtractRotationQuat().GetReal(), *m.ExtractRotationQuat().GetImaginary()] for m in loc]))
        trans.append(np.array([list(m.ExtractTranslation()) for m in loc]))
    _cycles[key] = (np.array(rots), np.array(trans))  # wxyz, xyz
    return _cycles[key]


def _slerp(q0, q1, w):
    """Row-wise slerp of wxyz quaternions."""
    d = (q0 * q1).sum(1, keepdims=True)
    q1 = np.where(d < 0, -q1, q1)
    d = np.abs(d).clip(-1, 1)
    th = np.arccos(d)
    s = np.sin(th)
    small = s[:, 0] < 1e-5
    a = np.where(small[:, None], 1 - w, np.sin((1 - w) * th) / np.where(small[:, None], 1, s))
    b = np.where(small[:, None], w, np.sin(w * th) / np.where(small[:, None], 1, s))
    q = a * q0 + b * q1
    return q / np.linalg.norm(q, axis=1, keepdims=True)


WALKERS = {}  # object_id -> dict(anim, rots, trans, stand_r, stand_t)


def attach(stage, object_id, char_prim, pose_path):
    """Called after the standing pose was bound at pose_path: keeps it for blending and registers the walker."""
    skel_prim = next((p for p in Usd.PrimRange(char_prim) if p.IsA(UsdSkel.Skeleton)), None)
    pose = UsdSkel.Animation(stage.GetPrimAtPath(pose_path))
    if skel_prim is None or not pose:
        return False
    rots, trans = cycle_for(UsdSkel.Skeleton(skel_prim))
    sr = np.array([[q.GetReal(), *q.GetImaginary()] for q in pose.GetRotationsAttr().Get()])
    st = np.array([list(v) for v in pose.GetTranslationsAttr().Get()])
    if sr.shape != rots.shape[1:]:
        return False
    WALKERS[object_id] = dict(anim=pose, rots=rots, trans=trans, stand_r=sr, stand_t=st, last=None)
    return True


def pose(object_id, dist_m, speed_mps):
    w = WALKERS.get(object_id)
    if w is None:
        return
    F = len(w["rots"])
    u = (dist_m / STRIDE_M) % 1.0 * F
    k0, fr = int(u) % F, u - int(u)
    k1 = (k0 + 1) % F
    r = _slerp(w["rots"][k0], w["rots"][k1], fr)
    t = w["trans"][k0] * (1 - fr) + w["trans"][k1] * fr
    a = float(np.clip(speed_mps / 0.6, 0.0, 1.0))  # standing still -> idle pose
    key = (round(u, 3), round(a, 3))
    if key == w["last"]:
        return
    w["last"] = key
    if a < 1.0:
        r = _slerp(w["stand_r"], r, a)
        t = w["stand_t"] * (1 - a) + t * a
    w["anim"].GetRotationsAttr().Set(Vt.QuatfArray([Gf.Quatf(float(q[0]), float(q[1]), float(q[2]), float(q[3])) for q in r]))
    w["anim"].GetTranslationsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*map(float, v)) for v in t]))


def reset():
    WALKERS.clear()
