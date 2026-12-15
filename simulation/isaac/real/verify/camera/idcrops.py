"""Per-person crop gallery: for each track id the largest unoccluded matched (orig, Isaac) pairs, side by side.

  python idcrops.py S04 [n_per_id]   -> sheets/S04_ids.jpg  (rows: id, crops orig|Isaac)
Ids come from projecting tracks_refined foot points onto the original boxes (analyze.ids_for).
"""
import sys, os
sys.dont_write_bytecode = True
import numpy as np
import cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vc  # noqa
import analyze as an  # noqa

S = sys.argv[1]; NPER = int(sys.argv[2]) if len(sys.argv) > 2 else 4
D = vc.load_dets(S); P = an.load_tracks(S)
cand = {}
for k in sorted(D):
    f = D[k]
    O = [d for d in f["o"] if d[4] >= 0.4]; I = [d for d in f["i"] if d[4] >= 0.4]
    ids = an.ids_for(O, P, f["stamp"])
    idm = {tuple(d[:4]): pid for d, pid in zip(O, ids)}
    for p, q, v in vc.match(O, I, 0.4):
        pid = idm.get(tuple(p[:4]))
        if pid is None or an.trunc(p) or an.trunc(q): continue
        if max([vc.iou(p, x) for x in O if x is not p] + [0]) > 0.05: continue
        cand.setdefault(pid, []).append((p[3] - p[1], k, f["t"], p, q))
pick = {}
for pid, L in cand.items():
    L.sort(key=lambda x: -x[0]); sel = []
    for c in L:  # spread over time: at least 3 s apart
        if all(abs(c[2] - s[2]) > 3 for s in sel): sel.append(c)
        if len(sel) >= NPER: break
    pick[pid] = sel
want = {}
for pid, L in pick.items():
    for c in L: want.setdefault(c[1], []).append((pid, c))
crops = {}
for k, st, t, o, i in vc.iter_pairs(S, every=True):
    if k not in want: continue
    for pid, c in want[k]:
        p, q = c[3], c[4]
        x1 = int(min(p[0], q[0])); y1 = int(min(p[1], q[1])); x2 = int(max(p[2], q[2])); y2 = int(max(p[3], q[3]))
        pad = int(0.1 * (y2 - y1)) + 4
        x1, y1, x2, y2 = max(0, x1 - pad), max(0, y1 - pad), min(1280, x2 + pad), min(720, y2 + pad)
        s = 300 / max(1, y2 - y1); w = max(1, int((x2 - x1) * s))
        co = cv2.resize(np.ascontiguousarray(o[y1:y2, x1:x2, ::-1]), (w, 300), interpolation=cv2.INTER_CUBIC)
        ci = cv2.resize(np.ascontiguousarray(i[y1:y2, x1:x2, ::-1]), (w, 300), interpolation=cv2.INTER_CUBIC)
        crops.setdefault(pid, []).append((t, np.concatenate([co, np.full((300, 3, 3), 255, np.uint8), ci], 1)))
rows = []
for pid in sorted(crops):
    L = sorted(crops[pid], key=lambda x: x[0])
    r = np.full((330, 1900, 3), 40, np.uint8); x = 70
    cv2.putText(r, pid, (6, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    for t, c in L:
        if x + c.shape[1] > 1900: break
        r[25:325, x:x + c.shape[1]] = c
        cv2.putText(r, f"{t:.1f}s", (x, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        x += c.shape[1] + 12
    rows.append(r)
if rows:
    cv2.imwrite(os.path.join(vc.SHD, f"{S}_ids.jpg"), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 90])
print(S, "ids", sorted(crops))
