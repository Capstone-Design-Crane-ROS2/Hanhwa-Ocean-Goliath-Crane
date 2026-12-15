import json, sys, collections, numpy as np
sys.path.insert(0,'.')
from analyze import track
R=json.load(open(f"res/{sys.argv[1]}.json")); S=R["scans"]
to=track(S,"o"); ti=track(S,"i")
sp=[];un=collections.defaultdict(list)
for s in S:
    mi={b for a,b,d in s["m"]}
    for b,c in enumerate(s["i"]):
        if c["chg"]>=0.5 and b not in mi: sp.append((s["t"],c["cx"],c["cy"],c["n"],c["r"],c["zmax"],c.get("near_any"),c.get("near_any_ext"),c.get("near_any_zmax"),c.get("near_any_n")))
    for a,c in enumerate(s["o"]):
        if c["resid"]>=0.5: un[c["tid"]].append((s["t"],c["cx"],c["cy"],c["n"],c["r"]))
print("spurious generated", len(sp))
na=np.array([x[6] if x[6] is not None else 99 for x in sp])
print(" nearest orig dyn cluster dist quantiles", np.percentile(na,[10,25,50,75,90]).round(2), "frac<1m", (na<1).mean().round(3))
for x in sp[::max(1,len(sp)//25)]: print("  ",x)
print("untouched orig tracks (n>=20)")
for tid,v in sorted(un.items(), key=lambda kv:-len(kv[1])):
    if len(v)<20: continue
    v=np.array(v); print("  tid",tid,"n",len(v),"t %.1f-%.1f"%(v[0,0],v[-1,0]),"xy0 %.1f %.1f xy1 %.1f %.1f"%(v[0,1],v[0,2],v[-1,1],v[-1,2]),"pts med",np.median(v[:,3]),"r",np.median(v[:,4]).round(1), "disp", to[tid]["disp"].__round__(2))
