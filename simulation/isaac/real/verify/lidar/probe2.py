import numpy as np
from vcommon import *
st=Static()
for sc in ["S01","S04","S08"]:
    s, o, i = scen_paths(sc)
    nd=[];nper=[]
    for k,(ts,b) in enumerate(iter_custom(o)):
        if k%20: continue
        d=bio.decode_custom(b); p=d["points"]
        xyz=np.stack([p["x"],p["y"],p["z"]],1).astype(float); ret=np.linalg.norm(xyz,axis=1)>0
        t=scan_time(d); pw=to_world(xyz[ret], t)
        cl=pipeline(pw, sensor_xy_world(t), st)
        pc=[c for c in cl if c["person"] and c["dyn"]]
        nper.append(len(pc)); nd.append(sum(c["person"] for c in cl))
        if k==0: print([(round(c["cx"],1),round(c["cy"],1),c["n"],round(c["zmax"],2)) for c in pc])
    print(sc, "person-like dyn per scan", nper, "all person-like", nd)
