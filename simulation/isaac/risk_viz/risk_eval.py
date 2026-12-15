"""Apply the team's crane risk rules (report_step5 and the team's follow-up risk notes) to the Isaac scenes.

Boundary: vertical plane at the crane contact face (eval x = 0), normal +x (outward), no width limit.
d = min signed distance of the object's GT box corners to that plane.
Levels (development values, config/risk.yaml):
  WARNING (2): d <= 2 m  or TTC <= 3 s
  CAUTION (1): d <= 5 m  or TTC <= 6 s  or (velocity unknown and d <= UNK m)
  NORMAL  (0): otherwise
TTC = d / closing speed (crane static). Static GT objects have speed 0 -> no TTC.
Two states are reported per object: 'init' = before the tracker has a velocity (the UNK rule applies),
'steady' = velocity known. UNK = 8 m (current) and 6 m (candidate in the team's risk notes).
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import scene_lib as sl  # noqa: E402

WARN_D, CAUT_D, WARN_TTC, CAUT_TTC = 2.0, 5.0, 3.0, 6.0
NAMES = {0: "NORMAL", 1: "CAUTION", 2: "WARNING"}


def level(d, ttc, vel_known, unk):
    if d <= WARN_D or (ttc is not None and ttc <= WARN_TTC):
        return 2
    if d <= CAUT_D or (ttc is not None and ttc <= CAUT_TTC) or (not vel_known and d <= unk):
        return 1
    return 0


def object_state(o, scene, t_s=None):
    """d, closing speed and corners (eval frame) of one object at sim time t_s."""
    ef = scene["eval_frame"]
    C = np.array(o["box_corners_world"], float)
    E = np.column_stack([ef["dx"] * (C[:, 0] - ef["ox"]), ef["sy"] * (C[:, 1] - ef["oy"]), C[:, 2]])
    vx = 0.0
    if o.get("motion") and t_s is not None:
        dx, dy = sl.motion_offset(o, t_s, scene)
        E[:, 0] += dx * ef["dx"]
        E[:, 1] += dy * ef["sy"]
        dx2, _ = sl.motion_offset(o, t_s + 0.1, scene)
        vx = (dx2 - dx) * ef["dx"] / 0.1  # +x = moving away from the crane
    if scene.get("crane_motion") and t_s is not None:  # 2nd release S10: the crane face itself drives +x
        tr = sl.crane_travel(scene, t_s)
        E[:, 0] -= tr * ef["dx"]
        vx -= (sl.crane_travel(scene, t_s + 0.1) - tr) * ef["dx"] / 0.1
    d = float(E[:, 0].min())
    closing = max(0.0, -vx)
    ttc = d / closing if closing > 0.05 and d > 0 else None
    return d, closing, ttc, E


def evaluate(scene, t_s=None):
    rows = []
    for o in scene["objects"]:
        d, closing, ttc, E = object_state(o, scene, t_s)
        r = dict(id=o["object_id"], cls=o["object_class"], super=o["super_label"], d=round(d, 2),
                 closing=round(closing, 2), ttc=None if ttc is None else round(ttc, 2),
                 init8=level(d, ttc, False, 8.0), steady=level(d, ttc, True, 8.0), init6=level(d, ttc, False, 6.0),
                 corners_eval=E.round(3).tolist())
        rows.append(r)
    lv = lambda k: max((r[k] for r in rows), default=0)
    return dict(bag=scene["bag_name"], case=scene["case_name"], t_s=t_s, objects=rows,
                scene_init8=lv("init8"), scene_steady=lv("steady"), scene_init6=lv("init6"))


if __name__ == "__main__":
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "scenes", "*.json"))):
        if f.endswith("rig.json"):
            continue
        sc = sl.load_scene(f)
        out.append(evaluate(sc))
    json.dump(out, open(os.path.join(HERE, "risk_all.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for r in out:
        print(f"{r['bag'][:48]:48s} init8={NAMES[r['scene_init8']]:8s} steady={NAMES[r['scene_steady']]:8s} "
              f"init6={NAMES[r['scene_init6']]:8s} dmin={min(o['d'] for o in r['objects']):.1f}")


# ---------------------------------------------------------------- time line with the node's hysteresis
HZ = 10.0           # LiDAR rate the risk node runs at
RAISE_FRAMES = {2: 1, 1: 2}
CLEAR_HOLD_S, CLEAR_D, CLEAR_TTC = 2.0, 1.0, 1.0
VEL_UNKNOWN_FRAMES = 3  # tracker needs a few scans before it reports a velocity


def level_m(d, ttc, vel_known, unk, md=0.0, mt=0.0):
    if d <= WARN_D + md or (ttc is not None and ttc <= WARN_TTC + mt):
        return 2
    if d <= CAUT_D + md or (ttc is not None and ttc <= CAUT_TTC + mt) or (not vel_known and d <= unk + md):
        return 1
    return 0


def view_span(scene):
    p = scene["rig"]["protocol"]
    t0 = p.get("sim_t0_ns", 0) * 1e-9
    t_end = t0 + 4.0
    if p.get("mode") == "b2":  # 2nd release: cover the whole recording (S10's crane keeps driving after the darts)
        t_end = max(t_end, t0 + (p["stabilize_frames"] + scene["measurement_frames"]) / p["sim_hz"])
    for o in scene["objects"]:
        m = o.get("motion")
        if m:
            t_end = max(t_end, sl.motion_end_s(m) + 3.0)
    return t0, t_end


def timeline(scene, unk=8.0):
    """Per-object and scene level at HZ over the viewer loop. Returns dict(t=[...], objects=[{d, ttc, level}], scene=[...])."""
    t0, t_end = view_span(scene)
    T = np.arange(t0, t_end + 1e-9, 1.0 / HZ)
    objs = []
    for o in scene["objects"]:
        st, pend, hold = 0, 0, 0.0
        D, TT, LV = [], [], []
        for i, t in enumerate(T):
            d, closing, ttc, _ = object_state(o, scene, t)
            known = i >= VEL_UNKNOWN_FRAMES
            if not known:
                ttc = None
            raw = level_m(d, ttc, known, unk)
            if raw > st:
                pend = pend + 1 if raw >= st else 0
                if pend >= RAISE_FRAMES[raw]:
                    st, pend, hold = raw, 0, 0.0
            else:
                pend = 0
                relaxed = level_m(d, ttc, known, unk, CLEAR_D, CLEAR_TTC)
                if relaxed < st:
                    hold += 1.0 / HZ
                    if hold >= CLEAR_HOLD_S - 1e-9:
                        st, hold = relaxed, 0.0
                else:
                    hold = 0.0
            D.append(round(d, 2)); TT.append(None if ttc is None else round(ttc, 2)); LV.append(st)
        objs.append(dict(id=o["object_id"], cls=o["object_class"], d=D, ttc=TT, level=LV))
    sc = [max(ob["level"][i] for ob in objs) if objs else 0 for i in range(len(T))]
    return dict(t0=t0, hz=HZ, t=[round(float(t - t0), 2) for t in T], objects=objs, scene=sc)
