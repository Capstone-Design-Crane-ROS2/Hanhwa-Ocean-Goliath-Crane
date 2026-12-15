"""Bag-level facts: image encoding, stamp ranges per scenario, frame counts (read-only)."""
import json, os, re, sys
# paths: folders of this repository unless set in the environment (see README)
_ISAAC_DIR = os.environ.get("CAPSTONE_ISAAC", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "simulation", "isaac")))
_YOLO_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(_ISAAC_DIR, "real"))
sys.path.insert(0, _YOLO_DIR)
import build_real19 as br
import bagio_real as bio
out = {}
for sc, (od, idir, lj) in sorted(br.scen_dirs().items()):
    rec = {"orig": od, "isaac": idir}
    for tag, d in (("real", od), ("isaac", idir)):
        if not d: continue
        st, enc, n = [], set(), 0
        for _, topic, _, _, b in bio.iter_messages(d, [bio.T_IMAGE]):
            h = bio.decode_image_header(b)
            st.append(h["stamp_ns"]); enc.add(h["encoding"]); n += 1
        rec[tag] = dict(n=n, first=min(st), last=max(st), dur_s=(max(st)-min(st))/1e9, enc=sorted(enc), fps=(n-1)/max((max(st)-min(st))/1e9,1e-9), stamps_sorted=st == sorted(st))
        rec[tag + "_stamps"] = st
    out[sc] = rec
    print(sc, {k: v for k, v in rec.items() if not k.endswith("_stamps")}, flush=True)
json.dump(out, open(os.path.join(_YOLO_DIR, "results", "verify_v3", "bags.json"), "w"))
