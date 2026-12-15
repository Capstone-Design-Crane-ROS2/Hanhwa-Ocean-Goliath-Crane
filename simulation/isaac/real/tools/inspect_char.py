import os, sys, json, traceback
from isaacsim import SimulationApp
kit = os.path.join(os.path.dirname(sys.executable), "Lib", "site-packages", "isaacsim", "apps", "isaac42_capstone.kit")
app = SimulationApp({"headless": True}, experience=kit)
for _ in range(5):
    app.update()
from pxr import Usd, UsdGeom, UsdSkel, Gf
import numpy as np
# paths: folders of this repository unless set in the environment (see README)
_ISAAC_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
A = os.path.join(_ISAAC_DIR, "a")
res = {}
for rel in sys.argv[1:]:
    try:
        st = Usd.Stage.Open(os.path.join(A, rel))
        R = res[rel] = {"meshes": {}, "joints": {}}
        for p in st.Traverse():
            if p.IsA(UsdSkel.Skeleton):
                sk = UsdSkel.Skeleton(p)
                j = [str(x).split("/")[-1] for x in sk.GetJointsAttr().Get()]
                topo = UsdSkel.Topology(sk.GetJointsAttr().Get())
                rest = [Gf.Matrix4d(m) for m in sk.GetRestTransformsAttr().Get()]
                par = list(topo.GetParentIndices())
                W = []
                for i, m in enumerate(rest):
                    W.append(m * W[par[i]] if par[i] >= 0 else m)
                for k in ("Hip", "Waist", "Spine02", "NeckTwist01", "Head", "L_Upperarm", "L_Forearm", "L_Hand", "R_Upperarm", "R_Forearm", "R_Hand", "L_Thigh", "L_Calf", "L_Foot", "R_Thigh"):
                    if k in j:
                        R["joints"][k] = [round(v, 3) for v in W[j.index(k)].ExtractTranslation()]
            if p.IsA(UsdGeom.Mesh):
                m = UsdGeom.Mesh(p); P = np.array(m.GetPointsAttr().Get())
                ji = UsdSkel.BindingAPI(p).GetJointIndicesPrimvar()
                R["meshes"][p.GetName()] = dict(n=len(P), lo=P.min(0).round(3).tolist(), hi=P.max(0).round(3).tolist(),
                                                es=ji.GetElementSize() if ji else None,
                                                gbt=str(UsdGeom.PrimvarsAPI(p).GetPrimvar("skel:geomBindTransform").Get()) if UsdGeom.PrimvarsAPI(p).HasPrimvar("skel:geomBindTransform") else None)
    except Exception:
        res[rel] = traceback.format_exc()
json.dump(res, open(os.path.join(_ISAAC_DIR, "out", "inspect_char.json"), "w"), indent=1)
print("WROTE")
app.close()
