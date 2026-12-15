import time, numpy as np
from vcommon import *
s, o, i = scen_paths("S01")
t0=time.time()
for k,(ts,b) in enumerate(iter_custom(o)):
    d=bio.decode_custom(b); p=d["points"]
    if k==0:
        xyz=np.stack([p["x"],p["y"],p["z"]],1).astype(float); ret=np.linalg.norm(xyz,axis=1)>0
        print(len(p), ret.mean(), p.dtype, d["stamp_ns"], d["timebase"], scan_time(d)-REC0)
        pw=to_world(xyz[ret], scan_time(d))
        cl=pipeline(pw, sensor_xy_world(scan_time(d)), None)
        for c in cl: print({k:(round(v,2) if isinstance(v,float) else v) for k,v in c.items() if k!='idx'})
print(k, time.time()-t0)
t0=time.time(); n=0
for ts,b in iter_custom(i): n+=1
print(n, time.time()-t0)
