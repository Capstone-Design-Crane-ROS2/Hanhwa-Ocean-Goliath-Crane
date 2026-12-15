import json, os, sys, numpy as np
sys.path.insert(0,'.')
from vcommon import REC0
sc=sys.argv[1]
R=json.load(open(f"res/{sc}.json")); S=R["scans"]
tr=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tracks", f"{sc}.json"),encoding="utf-8"))
def near_track(t, x, y):
    T=REC0+int(t*1e9); best=(9,None,None)
    for p in tr["people"]:
        Sm=p["samples"]
        if Sm[0][0]-5e7<=T<=Sm[-1][0]+5e7:
            ts=np.array([s[0] for s in Sm],float); j=int(np.argmin(abs(ts-T)))
            d=np.hypot(Sm[j][1]-x,Sm[j][2]-y)
            if d<best[0]: best=(d,p["id"],Sm[j][6])
    return best
ph=[];va=[]
for s in S:
    mi={b for a,b,d in s["ma"]}; mo={a for a,b,d in s["ma"]}
    for b,c in enumerate(s["ia"]):
        if b not in mi: ph.append((s["t"],c,near_track(s["t"],c["cx"],c["cy"])))
    for a,c in enumerate(s["oa"]):
        if a not in mo: va.append((s["t"],c,near_track(s["t"],c["cx"],c["cy"])))
n_ia=sum(len(s["ia"]) for s in S); n_oa=sum(len(s["oa"]) for s in S)
print(sc,"isaac generated any-shape",n_ia,"unmatched(phantom)",len(ph),"| orig replaced any",n_oa,"unmatched(vanished)",len(va))
import collections
for nm,L in (("phantom",ph),("vanished",va)):
    src=collections.Counter((x[2][1],x[2][2]) for x in L if x[2][0]<1.0)
    print(nm,"nearest track (<1m) id/src counts:",src.most_common(8), "no track<1m:",sum(x[2][0]>=1.0 for x in L))
    if nm=="phantom":
        oz=np.array([x[1]["o_zero"] for x in L]); of=np.array([x[1]["o_far"] for x in L])
        if len(L): print("  phantom pts: orig ray was zero-range %.2f, orig ray hit farther background %.2f; person-like %d; n med %d"%(oz.mean(),of.mean(),sum(x[1]["pl"] for x in L),np.median([x[1]["n"] for x in L])))
    for x in L[::max(1,len(L)//12)]: print("   t=%.1f"%x[0], {k:x[1][k] for k in ("n","cx","cy","r","zmin","zmax","pl")}, x[2])
